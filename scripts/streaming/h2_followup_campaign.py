"""H2 fresh per-method search, with wrapper-clock accounting and paid recovery.

No prior observations are imported. The worker manifest supplies code and
external artifact identities only; each task executes its own native anchor.
"""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import shutil
import threading
import time

from g3_resume_search import read, save, sha, semantic, paid_cost
from h1_followup_campaign import attempt_wall, BudgetEnd, ReplayError, ResourceWait

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKER_CAMPAIGN = ROOT/'runs/streaming/g3_full_space_20261113_v2'


def verified_artifacts(source):
    artifacts=source['artifacts']
    required={'bnb_stream_bridge','prefetch_ptx','tileops_rms_ptx'}
    if not required<=set(artifacts):
        raise ValueError('worker artifact list missing: '+str(sorted(required-set(artifacts))))
    paths=[Path(value) for value in artifacts.values()]
    paths.extend(Path(artifacts['tileops_rms_ptx']).with_name(name)
                 for name in ('rms.ptx','rms_small.ptx'))
    verified={}
    for path in paths:
        if not path.is_absolute() or not path.is_file():
            raise ValueError('missing absolute worker artifact: '+str(path))
        expected=source['source_sha256'].get(str(path))
        if expected is None:raise ValueError('artifact absent from original freeze: '+str(path))
        actual=sha(path)
        if actual!=expected:raise ValueError('artifact differs from original freeze: '+str(path))
        verified[str(path)]=actual
    return verified


def prepare(out, method, seed, protocol, worker_campaign=DEFAULT_WORKER_CAMPAIGN):
    began=time.monotonic();out=out.resolve();worker_campaign=worker_campaign.resolve()
    source=read(worker_campaign/'frozen.json');worker=Path(source['worker'])
    artifact_hashes=verified_artifacts(source)
    spec=read(worker/'spec.json')
    out.mkdir(parents=True,exist_ok=False);controller=out/'controller';controller.mkdir()
    for path in Path(__file__).resolve().parent.glob('*.py'):shutil.copy2(path,controller/path.name)
    shutil.copy2(protocol,out/'protocol.md')
    runtime=ROOT/'runs/streaming/driver_595_71_05_20261114/runtime.json'
    context=dict(source_identity=sha(worker/'frozen.json'),sample_ids=spec['sample_ids'],
        contract_identity=sha(controller/'analyze_interaction_matrix.py'),
        task_identity=f'h2-fresh-{method}-seed-{seed}-'+sha(worker/'spec.json'))
    files=list(controller.glob('*.py'))+[out/'protocol.md',runtime,worker/'frozen.json',worker/'spec.json',worker_campaign/'frozen.json']
    save(out/'frozen.json',dict(method=method,seed=seed,queries=200,method_seconds=14*3600,
        max_restarts=5,worker=str(worker),worker_python=source['worker_python'],
        controller_python=source['controller_python'],artifacts=source['artifacts'],job_seconds=600,
        reserve_bytes=25*2**30,launch_free_bytes=27*2**30,runtime_manifest=str(runtime),
        context=context,source_sha256={**{str(p):sha(p) for p in files},**artifact_hashes},
        preparation_s=time.monotonic()-began,prepared_epoch=time.time(),prior_measurements_used=0))
    save(out/'state.json',dict(status='prepared',cost_s=read(out/'frozen.json')['preparation_s'],
        completed_ids=[],query_count=0,heartbeat_epoch=time.time(),workers=[]))


def item_for(row,pending):
    row=deepcopy(row);row.update(candidate=deepcopy(pending['candidate']),observation_id=pending['observation_id'])
    proposal=pending.get('proposal')
    if proposal:
        row.update(context=deepcopy(proposal['context']),event_sample_ids=row.get('event_ids'),
            raw_candidate=proposal['raw_candidate'],raw_key=proposal['raw_key'],canonical_key=proposal['canonical_key'])
    return dict(row=row,proposal=deepcopy(proposal),job=deepcopy(pending.get('job')),
        midpoint_epoch=(pending['started_epoch']+time.time())/2)


def recover_pending(out,paid,prior_wall):
    path=out/'pending.json'
    if not path.exists():return paid
    pending=read(path)
    if any(item['row']['observation_id']==pending['observation_id'] for item in paid):
        path.unlink();return paid
    receipt=Path(pending['oracle_root'])/pending['receipt_name']
    if receipt.exists() and read(receipt).get('status')!='running':
        row=read(receipt)
    else:
        row=dict(status='infrastructure_failure',qualified=False,loss=None,event_ids=None,
            cost_s=max(0.,prior_wall-pending['prior_wall_s']-pending['elapsed_before_query_s']),
            reason='interrupted owned execution retained as paid failure')
    item=item_for(row,pending)
    # Calendar downtime must not enter interpolation timestamps either.
    item['midpoint_epoch']=pending['started_epoch']+row['cost_s']/2
    paid.append(item);save(out/'paid.json',paid);path.unlink();return paid


def acquisition_observation(out,item,context,native_records,parent_records):
    """Validate the new output and execution receipt before recording a cell."""
    from h2_cold_start import observation_for
    from safeauto_mixed_census import ledger
    job=item['job'];path=out/'acquisition'/f'{job["name"]}.json'
    if path.exists():
        cached=read(path)
        if cached['oracle_receipt']!=item['row'] or cached['context']!=context:
            raise ReplayError('acquisition cache differs from paid receipt/context')
        return cached
    records=repeated=None
    if item['row']['status']=='ok':
        records,repeated=ledger(Path(item['row']['output']),context['sample_ids'])
    observation=observation_for(job,item['row'],context=context,midpoint_epoch=item['midpoint_epoch'],
        records=records,repeated=repeated,native_records=native_records,parent_records=parent_records)
    save(path,observation);return observation


def restore_acquisition(out,paid,f):
    from h2_cold_start import ColdStartAcquisition
    from safeauto_mixed_census import ledger
    machine=ColdStartAcquisition(seed=f['seed'],context=f['context'],query_budget=f['queries'],
        cost_budget_s=f['method_seconds'],preparation_cost_s=f['preparation_s'])
    native=parent=None
    for item in paid:
        if item.get('job') is None:break
        job=machine.advance()
        if job!=item['job']:raise ReplayError('fresh acquisition order differs from paid history')
        row=acquisition_observation(out,item,f['context'],native,parent)
        machine.accept(job,row)
        if job['role']=='native' and row['qualified']:
            native=ledger(Path(row['output']),f['context']['sample_ids'])[0]
        if job['role']=='parent' and row['qualified']:
            parent=ledger(Path(row['output']),f['context']['sample_ids'])[0]
    return machine,native,parent


def run(out):
    f=read(out/'frozen.json');auth=read(out/'authorization.json')
    if not auth.get('approved') or auth['freeze_sha256']!=sha(out/'frozen.json'):
        raise ValueError('authorization does not match frozen H2 task')
    current=os.environ.get('H_SUPERVISOR_ATTEMPT_DIR');attempts=os.environ.get('H_SUPERVISOR_TASK_ATTEMPTS')
    if not current or not attempts:raise ValueError('H2 requires supervised wrapper clocks')
    started=read(Path(current)/'worker.json')['started_monotonic']
    prior_wall=attempt_wall(attempts,current)
    paid=read(out/'paid.json') if (out/'paid.json').exists() else []
    paid=recover_pending(out,paid,prior_wall)
    done=threading.Event();thread=None;attempt_dir=None
    def cost():return f['preparation_s']+prior_wall+time.monotonic()-started
    def emit(status,**extra):
        done.set()
        if thread is not None:thread.join(timeout=6)
        raw=[x['row'] for x in paid];eligible=[r for r in raw if r.get('qualified')]
        total=cost();result=dict(status=status,cost_s=total,total_cost_s=total,query_count=len(raw),
            completed_ids=[r['observation_id'] for r in raw],heartbeat_epoch=time.time(),workers=[],
            selected=min(eligible,key=lambda r:r['loss']) if eligible else None,
            prior_measurements_used=0,seed=f['seed'],method=f['method'],**extra)
        save(out/'finished.json',result);return result
    def heartbeat():
        while not done.is_set():
            workers=[]
            active=attempt_dir/'active.json' if attempt_dir else None
            if active and active.exists():
                a=read(active);workers=[dict(pid=a['pid'],pgid=a['pgid'],
                    proc_start_ticks=a['worker_proc_start_ticks'],boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())]
            save(out/'state.json',dict(status='running',cost_s=cost(),completed_ids=[x['row']['observation_id'] for x in paid],
                query_count=len(paid),heartbeat_epoch=time.time(),workers=workers));done.wait(5)
    terminal=out/'finished.json'
    if terminal.exists() and read(terminal)['status'] in ('complete','blocked'):return
    thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
    try:
        for path,digest in f['source_sha256'].items():
            if sha(path)!=digest:raise ValueError('frozen H2 input changed: '+path)
        from driver_runtime import runtime_environment
        os.environ.update(runtime_environment(f['runtime_manifest']))
        from g3_search_campaign import verify_worker
        verify_worker(Path(f['worker']))
        if len(paid)>=f['queries'] or cost()>=f['method_seconds']:raise BudgetEnd()
        if shutil.disk_usage(out).free<f['launch_free_bytes']:raise ResourceWait('disk_growth_reserve')
        from g3_full_space_oracle import ProcessOracle
        from safeauto_mixed_census import ledger
        from g0_full_space import identity,native_start
        attempt_dir=out/'oracle'/f'attempt_{len(list((out/"oracle").glob("attempt_*")))+1:03d}'
        oracle=ProcessOracle(root=attempt_dir,spec=Path(f['worker'])/'spec.json',source_dir=Path(f['worker'])/'source',
            python=f['worker_python'],job_timeout_s=f['job_seconds'],reserve_bytes=f['reserve_bytes'],artifacts=f['artifacts'])
        if paid:
            anchor=paid[0]['row']
            if anchor['candidate']!=native_start() or not anchor.get('qualified'):
                emit('blocked',stop_reason='fresh_native_gate_failed');return
            oracle.reference,repeated=ledger(Path(anchor['output']),oracle.ids)
            if not all(repeated.values()):raise ValueError('fresh native anchor no longer self-replays')
        def call(candidate,remaining,proposal=None,job=None):
            allowance=min(remaining,f['method_seconds']-cost())
            if allowance<=0 or len(paid)>=f['queries']:raise BudgetEnd()
            if shutil.disk_usage(out).free<f['launch_free_bytes']:raise ResourceWait('disk_growth_reserve')
            pending=dict(candidate=deepcopy(candidate),proposal=deepcopy(proposal),job=deepcopy(job),
                started_epoch=time.time(),prior_wall_s=prior_wall,elapsed_before_query_s=time.monotonic()-started,
                observation_id=job['name'] if job else f'h2_{f["method"]}_{f["seed"]}_{len(paid)+1:04d}',
                oracle_root=str(attempt_dir),receipt_name=f'q{oracle.index+1:04d}_{identity(candidate)[:12]}.receipt.json')
            save(out/'pending.json',pending)
            row=oracle(candidate,allowance);row['campaign_cost_s']=cost()
            item=item_for(row,pending);paid.append(item);save(out/'paid.json',paid)
            (out/'pending.json').unlink(missing_ok=True);return item['row']
        def record(row):
            matches=[i for i,item in enumerate(paid) if item['row']['observation_id']==row['observation_id']]
            if len(matches)!=1:raise ReplayError('baseline callback lacks unique paid query')
            paid[matches[0]]['row']=deepcopy(row);save(out/'paid.json',paid)
        if f['method']=='overdrive':
            machine,native,parent=restore_acquisition(out,paid,f)
            while machine.status=='running':
                job=machine.advance(f['method_seconds']-cost())
                if job is None:break
                call(job['candidate'],f['method_seconds']-cost(),job=job)
                observation=acquisition_observation(out,paid[-1],f['context'],native,parent)
                machine.accept(job,observation)
                if job['role']=='native' and observation['qualified']:native=ledger(Path(observation['output']),oracle.ids)[0]
                if job['role']=='parent' and observation['qualified']:parent=ledger(Path(observation['output']),oracle.ids)[0]
                save(out/'acquisition/receipt.json',machine.receipt(total_cost_s=cost()))
            acquisition=machine.receipt(total_cost_s=cost());save(out/'acquisition/receipt.json',acquisition)
            if machine.status!='complete':
                emit('complete' if machine.stop_reason=='cost_budget' else 'blocked',stop_reason=machine.stop_reason);return
            from g0_quality_policy import QualityPolicy,adapt_g2
            kw=adapt_g2(acquisition['observations'],acquisition['parent_corrected_costs'],
                selected_parent_id='parent',native_anchor_id='native')
            policy=QualityPolicy(**kw,seed=f['seed'],query_budget=f['queries'],cost_budget_s=f['method_seconds'])
            for item in paid[len(acquisition['observations']):]:
                proposal=policy.propose()
                if semantic(proposal)!=semantic(item['proposal']):raise ReplayError('H2 policy replay mismatch')
                policy.observe(proposal,item['row'])
                if policy.stop_reason=='infrastructure_failure':policy.stop_reason=None
            while True:
                policy.preparation_cost_s=cost()-paid_cost(list(policy.observations.values()))-policy.rule_cpu_s
                proposal=policy.propose()
                if proposal is None:break
                row=call(proposal['candidate'],proposal['remaining_s'],proposal=proposal)
                policy.observe(proposal,row);save(out/'policy.json',policy.receipt())
                if policy.stop_reason=='infrastructure_failure':
                    emit('retryable',stop_reason='infrastructure_failure');return
            emit('complete',stop_reason=policy.stop_reason)
        elif f['method']=='smac':
            from h1_search_policies import run_smac_restarts
            result=run_smac_restarts(call,history=[x['row'] for x in paid],inherited_total_s=cost(),
                seed=f['seed'],queries=f['queries'],seconds=f['method_seconds'],max_restarts=f['max_restarts'],
                out=out/f'smac_{attempt_dir.name}',on_record=record)
            save(out/'baseline.json',result)
            emit('retryable' if result['stop_reason']=='infrastructure_failure' else 'complete',stop_reason=result['stop_reason'])
        else:
            from g0_full_space_baselines import run as baseline
            history=deepcopy([x['row'] for x in paid]);cursor=0
            def replay(candidate,remaining):
                nonlocal cursor
                if cursor<len(history):
                    row=history[cursor];cursor+=1
                    if row['candidate']!=candidate:raise ReplayError('H2 greedy replay mismatch')
                    if row['status']=='infrastructure_failure':row['status']='paid_infrastructure_failure'
                    return row
                return call(candidate,remaining)
            def record_new(row):
                if row['query']>len(history):record(row)
            result=baseline('coordinate_forward',replay,queries=f['queries'],seconds=f['method_seconds'],seed=f['seed'],on_record=record_new)
            if cursor!=len(history):raise ReplayError('H2 baseline stopped before paid prefix exhausted')
            save(out/'baseline.json',result)
            emit('retryable' if result['stop_reason']=='infrastructure_failure' else 'complete',stop_reason=result['stop_reason'])
    except BudgetEnd:
        emit('complete',stop_reason='query_budget' if len(paid)>=f['queries'] else 'cost_budget')
    except ResourceWait as error:emit('waiting_resources',stop_reason=str(error))
    except BaseException as error:
        emit('blocked',stop_reason='controller_error',error=f'{type(error).__name__}: {error}');raise
    finally:
        done.set();thread.join(timeout=6)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','run'));p.add_argument('--out',type=Path,required=True)
    p.add_argument('--method',choices=('overdrive','coordinate_forward','smac'));p.add_argument('--seed',type=int)
    p.add_argument('--protocol',type=Path);p.add_argument('--worker-campaign',type=Path,default=DEFAULT_WORKER_CAMPAIGN)
    a=p.parse_args()
    if a.action=='prepare':prepare(a.out,a.method,a.seed,a.protocol,a.worker_campaign)
    else:run(a.out.resolve())
