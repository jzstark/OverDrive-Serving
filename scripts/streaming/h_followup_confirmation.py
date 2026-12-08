"""Three fresh paired timing blocks for the unchanged final SafeAuto family.

Confirmation and the subsequent census share eight hours including preparation,
failed calls and resumed attempts. Reserved census inputs are never read here.
"""
import argparse
from copy import deepcopy
import os
import math
from pathlib import Path
import random
import shutil
import statistics
import threading
import time

from g0_full_space import identity, native_start
from g3_full_space_oracle import ProcessOracle
from g3_search_campaign import verify_worker
from g4_delivery_campaign import classify
from h1_followup_campaign import attempt_wall, recover_pending
from h2_followup_campaign import verified_artifacts
from h4_census_campaign import freeze_family
from g3_resume_search import read, save, sha
from safeauto_mixed_census import ledger

SHARED_SECONDS=8*3600
ORDER_SEED=2026111604


class BudgetEnd(Exception):pass
class InfrastructureStop(Exception):pass
class ResourceWait(Exception):pass


def family_identity(family):
    """Path-independent identity of the complete unique candidate set."""
    return identity(sorted([c['candidate'] for c in family['candidates']],key=identity))


def jobs(family,seed=ORDER_SEED):
    native=dict(key=identity(native_start()),candidate=native_start(),members=['native'])
    unique={c['key']:deepcopy(c) for c in family['candidates']}
    children=[unique[k] for k in sorted(unique) if k!=native['key']]
    result=[];rng=random.Random(seed)
    for block in range(3):
        order=deepcopy(children);rng.shuffle(order)
        for item in [deepcopy(native)]+order:
            item.update(block=block,observation_id=f'confirmation_b{block}_{item["key"]}')
            result.append(item)
    return result


def prepare(out,*,family,campaign,protocol,runtime_manifest=None):
    began=time.monotonic();out=out.resolve();selected,results=freeze_family(read(family))
    original=read(campaign/'frozen.json');worker=Path(original['worker'])
    spec=read(worker/'spec.json')
    if len(spec['sample_ids'])!=32 or len(set(spec['sample_ids']))!=32:
        raise ValueError('confirmation requires the original 32 development targets')
    artifacts=verified_artifacts(original)
    out.mkdir(parents=True,exist_ok=False);controller=out/'controller';controller.mkdir()
    for path in Path(__file__).parent.glob('*.py'):shutil.copy2(path,controller/path.name)
    for source,name in [(family,'family_declaration.json'),(protocol,'protocol.md')]:shutil.copy2(source,out/name)
    save(out/'candidate_family.json',selected);save(out/'jobs.json',jobs(selected))
    runtime=Path(runtime_manifest or original.get('runtime_manifest') or Path(__file__).resolve().parents[2]/'runs/streaming/driver_595_71_05_20261114/runtime.json')
    files=list(controller.glob('*.py'))+[out/name for name in ('family_declaration.json','protocol.md','candidate_family.json','jobs.json')]
    files += [campaign/'frozen.json',worker/'frozen.json',worker/'spec.json',runtime]
    save(out/'frozen.json',dict(worker=str(worker),worker_python=original['worker_python'],
        artifacts=original['artifacts'],runtime_manifest=str(runtime),shared_execution_seconds=SHARED_SECONDS,
        job_seconds=600,reserve_bytes=25*2**30,launch_free_bytes=27*2**30,order_seed=ORDER_SEED,
        family_identity=family_identity(selected),source_sha256={**{str(p):sha(p) for p in files},**artifacts,**results},
        prepare_s=time.monotonic()-began,prepared_epoch=time.time()))
    save(out/'state.json',dict(status='prepared',cost_s=read(out/'frozen.json')['prepare_s'],workers=[],
        completed_ids=[],query_count=0,heartbeat_epoch=time.time()))


def summarize(family,records):
    native_key=identity(native_start());result={}
    for item in family['candidates']:
        key=item['key'];rows=[r for r in records if r['key']==key]
        ratios=[]
        for row in rows:
            native=next(r for r in records if r['block']==row['block'] and r['key']==native_key)
            if row['row'].get('loss') is not None and native['row'].get('loss'):
                ratios.append(row['row']['loss']/native['row']['loss'])
        losses=[r['row']['loss'] for r in rows if r['row'].get('loss') is not None]
        result[key]=dict(members=item['members'],blocks=len(rows),gates=[r['gate'] for r in rows],
            execution_confirmed=len(rows)==3 and all(r['gate'] in ('qualified','quality_failed')
                and isinstance(r['row'].get('loss'),(int,float)) and math.isfinite(r['row']['loss']) and r['row']['loss']>0 for r in rows),
            original_32_zero_event_gate=len(rows)==3 and all(r['row'].get('qualified') is True for r in rows),
            qualified=[r['row'].get('qualified') for r in rows],
            event_counts=[len(r['row']['event_ids']) if isinstance(r['row'].get('event_ids'),list) else None for r in rows],
            latency_ms=losses,paired_ratios=ratios,median_ms=statistics.median(losses) if losses else None,
            median_ratio=statistics.median(ratios) if ratios else None)
    return result


def execute(out,family,ordered,ids,paid,cost,oracle_factory,persist,limit=SHARED_SECONDS):
    native_key=identity(native_start());records=[];oracle=None;block=None
    for item in ordered:
        if block!=item['block']:block=item['block'];oracle=oracle_factory(block)
        prior=[x['row'] for x in paid if x['row']['observation_id']==item['observation_id']]
        if len(prior)>1:raise ValueError('duplicate confirmation paid observation')
        native=item['key']==native_key
        if prior:
            row=prior[0]
            if row['candidate']!=item['candidate']:raise ValueError('paid candidate differs from frozen family')
            if native and classify(row,True)=='qualified':
                oracle.reference,replayed=ledger(Path(row['output']),ids)
                if set(replayed)!=set(ids) or not all(replayed.values()):raise InfrastructureStop('native ledger self-replay failed')
        else:
            remaining=limit-cost()
            if remaining<=0:raise BudgetEnd('shared confirmation+census budget exhausted')
            row=persist(item,remaining,oracle)
        gate=classify(row,native)
        if row['status']=='ok' and set(row.get('replay',{}))!=set(ids):raise InfrastructureStop('incomplete self-replay target set')
        records.append(dict(block=block,key=item['key'],gate=gate,row=row))
        save(out/'confirmation.json',dict(family_identity=family_identity(family),records=records,summary=summarize(family,records)))
        if (native and gate!='qualified') or gate=='infrastructure_failure':
            raise InfrastructureStop(f'block {block}/{item["key"]}: {gate}: {row.get("reason")}')
    return summarize(family,records)


def run(out):
    f=read(out/'frozen.json');auth=read(out/'authorization.json')
    if auth.get('approved') is not True or auth['freeze_sha256']!=sha(out/'frozen.json'):
        raise ValueError('matching confirmation authorization required')
    current=os.environ.get('H_SUPERVISOR_ATTEMPT_DIR');attempts=os.environ.get('H_SUPERVISOR_TASK_ATTEMPTS')
    if not current or not attempts:raise ValueError('confirmation requires wrapper attempt clocks')
    if (out/'finished.json').exists() and read(out/'finished.json')['status'] in ('complete','blocked'):return
    started=read(Path(current)/'worker.json')['started_monotonic'];prior=attempt_wall(attempts,current)
    from h_followup_delivery_prepare import preparation_extra
    prepare_tail=preparation_extra(f)
    paid=read(out/'paid.json') if (out/'paid.json').exists() else [];paid=recover_pending(out,paid,prior)
    def cost():return f['prepare_s']+prepare_tail+prior+time.monotonic()-started
    done=threading.Event();thread=None;active_root=None
    def checkpoint(status,**extra):
        return dict(status=status,cost_s=cost(),total_cost_s=cost(),query_count=len(paid),
            completed_ids=[x['row']['observation_id'] for x in paid],heartbeat_epoch=time.time(),**extra)
    def emit(status,reason=None,**extra):
        done.set()
        if thread:thread.join(timeout=6)
        total=cost();value=checkpoint(status,workers=[],reason=reason,confirmation_cost_s=total,
            shared_execution_seconds=f['shared_execution_seconds'],family_identity=f['family_identity'],
            remaining_shared_budget_s=max(0.,f['shared_execution_seconds']-total),**extra)
        value['cost_s']=value['total_cost_s']=total
        save(out/'finished.json',value);save(out/'state.json',value)
    def heartbeat():
        while not done.is_set():
            workers=[]
            if active_root and (active_root/'active.json').exists():
                a=read(active_root/'active.json');workers=[dict(pid=a['pid'],pgid=a['pgid'],
                    proc_start_ticks=a['worker_proc_start_ticks'],boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())]
            save(out/'state.json',checkpoint('running',workers=workers));done.wait(5)
    thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
    try:
        for path,expected in f['source_sha256'].items():
            if sha(path)!=expected:raise ValueError('confirmation identity changed: '+path)
        from driver_runtime import runtime_environment
        os.environ.update(runtime_environment(f['runtime_manifest']));verify_worker(Path(f['worker']))
        family=read(out/'candidate_family.json')
        if family_identity(family)!=f['family_identity']:raise ValueError('confirmation family changed')
        if cost()>=f['shared_execution_seconds']:raise BudgetEnd('shared confirmation+census budget exhausted')
        if shutil.disk_usage(out).free<f['launch_free_bytes']:raise ResourceWait('disk_growth_reserve')
        def oracle_factory(block):
            nonlocal active_root
            active_root=out/'oracle'/f'attempt_{Path(current).name}_block{block}'
            return ProcessOracle(root=active_root,spec=Path(f['worker'])/'spec.json',source_dir=Path(f['worker'])/'source',
                python=f['worker_python'],job_timeout_s=f['job_seconds'],reserve_bytes=f['reserve_bytes'],artifacts=f['artifacts'])
        def persist(item,remaining,oracle):
            if shutil.disk_usage(out).free<f['launch_free_bytes']:raise ResourceWait('disk_growth_reserve')
            pending=dict(candidate=deepcopy(item['candidate']),proposal=None,started_epoch=time.time(),prior_wall_s=prior,
                elapsed_before_query_s=time.monotonic()-started,observation_id=item['observation_id'],
                oracle_root=str(active_root),receipt_name=f'q{oracle.index+1:04d}_{item["key"][:12]}.receipt.json')
            save(out/'pending.json',pending);row=oracle(item['candidate'],remaining)
            row['observation_id']=item['observation_id'];row['campaign_cost_s']=cost()
            paid.append(dict(row=row,proposal=None));save(out/'paid.json',paid);(out/'pending.json').unlink(missing_ok=True)
            return row
        ids=read(Path(f['worker'])/'spec.json')['sample_ids']
        result=execute(out,family,read(out/'jobs.json'),ids,paid,cost,oracle_factory,persist,f['shared_execution_seconds'])
        emit('complete',summary=result)
    except ResourceWait as error:emit('waiting_resources',str(error))
    except (InfrastructureStop,BudgetEnd) as error:emit('blocked',str(error))
    except Exception as error:emit('blocked',f'{type(error).__name__}: {error}')
    finally:done.set();thread.join(timeout=6)


if __name__=='__main__':
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='action',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('--out',type=Path,required=True)
    for key in ('family','campaign','protocol'):prep.add_argument('--'+key,type=Path,required=True)
    prep.add_argument('--runtime-manifest',type=Path)
    sub.add_parser('run').add_argument('--out',type=Path,required=True)
    args=vars(parser.parse_args());action=args.pop('action');out=args.pop('out')
    if action=='prepare':prepare(out,**args)
    else:run(out)
