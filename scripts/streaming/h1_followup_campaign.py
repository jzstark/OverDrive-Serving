"""Frozen H1 tasks with paid-prefix replay and supervised crash recovery.

prepare is CPU-only. run uses the existing frozen whole-program oracle.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time

from g3_resume_search import read, save, sha, semantic, paid_cost

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT/'runs/streaming/g3_full_space_20261113_v2'


class BudgetEnd(BaseException): pass
class ReplayError(BaseException): pass


def prepare(out, mode, protocol):
    started=time.monotonic();out=out.resolve()
    original=read(ORIGINAL/'frozen.json')
    out.mkdir(parents=True,exist_ok=False)
    controller=out/'controller';controller.mkdir()
    for path in Path(__file__).resolve().parent.glob('*.py'): shutil.copy2(path,controller/path.name)
    shutil.copy2(protocol,out/'protocol.md')
    if mode=='no_sensitivity':
        from g3_search_campaign import acquisition
        g2=Path(original['g2']);rows,parent,total=acquisition(g2)
        prefix=dict(rows=rows,total_cost_s=total,g2=str(g2),parent=parent)
        sources=[g2/n for n in ('observations.json','selection.json','finished.json','parent_corrected_costs.json')]
        anchor=Path(original['worker'])/'native'
    else:
        source=ROOT/'runs/streaming/g3_reconciled_20261116/smac/finished.json'
        old=read(source);prefix=dict(rows=old['trace'],total_cost_s=old['total_cost_s'],source=str(source))
        sources=[source];anchor=Path(prefix['rows'][0]['output'])
    save(out/'prefix.json',prefix)
    runtime=ROOT/'runs/streaming/driver_595_71_05_20261114/runtime.json'
    sources += list(controller.glob('*.py'))+[out/'protocol.md',out/'prefix.json',runtime,ORIGINAL/'frozen.json']
    sources += list(anchor.glob('*.json'))
    save(out/'frozen.json',dict(mode=mode,seed=original['seed'],queries=200,method_seconds=14*3600,
        max_restarts=5,original=str(ORIGINAL),worker=original['worker'],
        worker_python=original['worker_python'],controller_python=original['controller_python'],
        artifacts=original['artifacts'],job_seconds=600,reserve_bytes=25*2**30,
        launch_free_bytes=27*2**30,runtime_manifest=str(runtime),anchor=str(anchor),
        source_sha256={str(p):sha(p) for p in sources},preparation_s=time.monotonic()-started,
        prepared_epoch=time.time()))
    save(out/'authorization.json',dict(approved=True,freeze_sha256=sha(out/'frozen.json'),
        authority='User 2026-11-16: continuously execute H1-H4 without further feedback'))
    save(out/'state.json',dict(status='prepared',cost_s=prefix['total_cost_s']+read(out/'frozen.json')['preparation_s'],
        completed_ids=[r['observation_id'] for r in prefix['rows']],query_count=len(prefix['rows']),
        heartbeat_epoch=time.time(),workers=[]))


def attempt_wall(attempts, current=None):
    """Use wrapper receipts, excluding downtime between controller processes."""
    total=0.
    if attempts:
        for p in Path(attempts).glob('*/exit.json'):
            if current and p.parent.resolve()==Path(current).resolve(): continue
            value=read(p)
            total+=value['wall_s']
    return total


def enrich(row, pending):
    row=deepcopy(row)
    row['candidate']=pending['candidate']
    row['observation_id']=pending['observation_id']
    proposal=pending.get('proposal')
    if proposal:
        row.update(context=proposal['context'],event_sample_ids=row.get('event_ids'),
            raw_candidate=proposal['raw_candidate'],raw_key=proposal['raw_key'],canonical_key=proposal['canonical_key'])
    return dict(row=row,proposal=proposal)


def recover_pending(out, paid, prior_wall):
    """Adopt an already-finished oracle receipt; never rerun a completed query."""
    path=out/'pending.json'
    if not path.exists(): return paid
    pending=read(path)
    if any(x['row']['observation_id']==pending['observation_id'] for x in paid):
        path.unlink();return paid
    receipt=Path(pending['oracle_root'])/pending['receipt_name']
    if receipt.exists() and read(receipt).get('status')!='running':
        row=read(receipt)
    else:
        # Supervisor has reaped the registered worker before restarting us.
        wall=max(0.,prior_wall-pending['prior_wall_s']-pending['elapsed_before_query_s'])
        row=dict(status='infrastructure_failure',qualified=False,loss=None,cost_s=wall,
            reason='owned controller or worker interrupted; retained paid attempt',event_ids=None)
    paid.append(enrich(row,pending));save(out/'paid.json',paid);path.unlink()
    return paid


def run(out):
    started=time.monotonic();f=read(out/'frozen.json');prefix=read(out/'prefix.json')
    done=threading.Event();thread=None
    auth=read(out/'authorization.json')
    if not auth.get('approved') or auth['freeze_sha256']!=sha(out/'frozen.json'):
        raise ValueError('authorization does not match frozen task')
    for path,digest in f['source_sha256'].items():
        if sha(path)!=digest: raise ValueError('frozen task changed: '+path)
    from driver_runtime import runtime_environment
    os.environ.update(runtime_environment(f['runtime_manifest']))
    from g3_search_campaign import verify_worker
    verify_worker(Path(f['worker']))
    current=os.environ.get('H_SUPERVISOR_ATTEMPT_DIR')
    attempts=os.environ.get('H_SUPERVISOR_TASK_ATTEMPTS')
    if not current or not attempts:
        raise ValueError('run requires supervised attempt clocks')
    prior_wall=attempt_wall(attempts,current)
    paid=read(out/'paid.json') if (out/'paid.json').exists() else []
    paid=recover_pending(out,paid,prior_wall)
    prefix_ids=[r['observation_id'] for r in prefix['rows']]
    def cost(): return prefix['total_cost_s']+f['preparation_s']+prior_wall+time.monotonic()-started
    def rows(): return prefix['rows']+[p['row'] for p in paid]
    def emit(status,**extra):
        done.set()
        if thread is not None:thread.join(timeout=6)
        total=cost()
        result=dict(status=status,cost_s=total,total_cost_s=total,query_count=len(rows()),
            completed_ids=prefix_ids+[p['row']['observation_id'] for p in paid],heartbeat_epoch=time.time(),
            inherited_cost_s=prefix['total_cost_s'],new_execution_s=f['preparation_s']+prior_wall+time.monotonic()-started,
            workers=[],**extra)
        if 'selected' not in result:
            eligible=[r for r in rows() if r.get('qualified')]
            result['selected']=min(eligible,key=lambda r:r['loss']) if eligible else None
        save(out/'finished.json',result);return result
    if (out/'finished.json').exists() and read(out/'finished.json')['status'] in ('complete','blocked'):
        return
    if len(rows())>=f['queries'] or cost()>=f['method_seconds']:
        emit('complete',stop_reason='query_budget' if len(rows())>=f['queries'] else 'cost_budget');return
    if shutil.disk_usage(out).free<f['launch_free_bytes']:
        emit('waiting_resources',stop_reason='disk_growth_reserve');return
    attempt_dir=out/'oracle'/f'attempt_{len(list((out/"oracle").glob("attempt_*")))+1:03d}'
    from g3_full_space_oracle import ProcessOracle
    from safeauto_mixed_census import ledger
    from g0_full_space import identity
    oracle=ProcessOracle(root=attempt_dir,spec=Path(f['worker'])/'spec.json',
        source_dir=Path(f['worker'])/'source',python=f['worker_python'],job_timeout_s=f['job_seconds'],
        reserve_bytes=f['reserve_bytes'],artifacts=f['artifacts'])
    oracle.reference,repeated=ledger(Path(f['anchor']),oracle.ids)
    if not all(repeated.values()): raise ValueError('paid native anchor no longer self-replays')
    def heartbeat():
        while not done.is_set():
            workers=[]
            active=attempt_dir/'active.json'
            if active.exists():
                a=read(active)
                workers=[dict(pid=a['pid'],pgid=a['pgid'],proc_start_ticks=a['worker_proc_start_ticks'],
                    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())]
            save(out/'state.json',dict(status='running',cost_s=cost(),completed_ids=prefix_ids+[x['row']['observation_id'] for x in paid],
                query_count=len(rows()),heartbeat_epoch=time.time(),workers=workers))
            done.wait(5)
    thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
    def call(candidate,remaining,proposal=None):
        allowance=min(remaining,f['method_seconds']-cost())
        if allowance<=0 or len(rows())>=f['queries']: raise BudgetEnd()
        # Pause outside the oracle so lack of resources does not consume a query.
        if shutil.disk_usage(out).free<f['launch_free_bytes']: raise ResourceWait('disk_growth_reserve')
        pending=dict(candidate=deepcopy(candidate),proposal=deepcopy(proposal),started_epoch=time.time(),
            prior_wall_s=prior_wall,elapsed_before_query_s=time.monotonic()-started,
            observation_id=f'h1_{f["mode"]}_{len(rows())+1:04d}',oracle_root=str(attempt_dir),
            receipt_name=f'q{oracle.index+1:04d}_{identity(candidate)[:12]}.receipt.json')
        save(out/'pending.json',pending)
        row=oracle(candidate,allowance);row['campaign_cost_s']=cost()
        item=enrich(row,pending);paid.append(item);save(out/'paid.json',paid)
        (out/'pending.json').unlink(missing_ok=True)
        return item['row']
    try:
        if f['mode']=='no_sensitivity':
            from h1_search_policies import NoSensitivityPolicy
            from g0_quality_policy import adapt_g2
            g2=Path(prefix['g2'])
            kw=adapt_g2(prefix['rows'],read(g2/'parent_corrected_costs.json'),selected_parent_id=prefix['parent'],native_anchor_id='native')
            policy=NoSensitivityPolicy(**kw,seed=f['seed'],query_budget=f['queries'],cost_budget_s=f['method_seconds'],
                preparation_cost_s=prefix['total_cost_s']-paid_cost(prefix['rows']))
            for item in paid:
                proposal=policy.propose()
                if semantic(proposal)!=semantic(item['proposal']): raise ReplayError('H1a proposal replay mismatch')
                policy.observe(proposal,item['row'])
                if policy.stop_reason=='infrastructure_failure':policy.stop_reason=None
            while True:
                policy.preparation_cost_s=cost()-paid_cost(list(policy.observations.values()))-policy.rule_cpu_s
                proposal=policy.propose()
                if proposal is None:break
                row=call(proposal['candidate'],proposal['remaining_s'],proposal)
                policy.observe(proposal,row);save(out/'policy.json',policy.receipt())
                if policy.stop_reason=='infrastructure_failure':
                    emit('retryable',stop_reason='infrastructure_failure');return
            emit('complete',stop_reason=policy.stop_reason,policy_receipt=str(out/'policy.json'))
        else:
            from h1_search_policies import run_smac_restarts
            history=deepcopy(rows())
            for row in history:
                if row['status']=='infrastructure_failure':row['status']='paid_infrastructure_failure'
            def record(row):
                if not paid or paid[-1]['row']['observation_id']!=row['observation_id']:
                    raise ReplayError('SMAC callback lacks paid query')
                paid[-1]['row']=row;save(out/'paid.json',paid)
            result=run_smac_restarts(call,history=history,inherited_total_s=cost(),seed=f['seed'],
                queries=f['queries'],seconds=f['method_seconds'],max_restarts=f['max_restarts'],out=out/f'smac_attempt_{attempt_dir.name}',on_record=record)
            save(out/'smac_result.json',result)
            reason=result['stop_reason']
            emit('retryable' if reason=='infrastructure_failure' else 'complete',stop_reason=reason)
    except BudgetEnd:
        emit('complete',stop_reason='query_budget' if len(rows())>=f['queries'] else 'cost_budget')
    except ResourceWait as error:
        emit('waiting_resources',stop_reason=str(error))
    except BaseException as error:
        emit('blocked',stop_reason='controller_error',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        done.set();thread.join(timeout=6)


class ResourceWait(BaseException): pass


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','run'))
    p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=('no_sensitivity','smac_restart'))
    p.add_argument('--protocol',type=Path)
    a=p.parse_args()
    if a.action=='prepare':prepare(a.out,a.mode,a.protocol)
    else:run(a.out.resolve())
