"""One frozen-family full census; no random draw or hypergeometric extrapolation.

prepare is CPU-only. run requires the existing recoverable H supervisor, which
owns attempt wall receipts and cleanup. Reserved outputs are first read in run.
"""
import argparse
from copy import deepcopy
from decimal import Decimal
import os
import math
from pathlib import Path
import shutil
import threading
import time

from g0_full_space import identity, native_start, validate
from g3_full_space_oracle import ProcessOracle
from g3_search_campaign import verify_worker
from g4_delivery_campaign import classify, recent_specs
from h1_followup_campaign import attempt_wall, recover_pending
from h4_safeauto_data import group, input_groups, read, sha
from safeauto_mixed_census import ledger
from toolbox_supervisor import save


class BudgetEnd(Exception): pass
class InfrastructureStop(Exception): pass


def census_result(row, ids):
    expected=set(ids)
    if len(ids)!=len(expected) or not ids: raise ValueError('unique nonempty census IDs required')
    gate=classify(row)
    if gate not in ('qualified','quality_failed'):
        return dict(status=gate,accepted={a:False for a in ('0.01','0.025','0.05')})
    if set(row['replay'])!=expected: raise ValueError('incomplete census replay IDs')
    events=row.get('event_ids')
    if not isinstance(events,list) or not set(events)<=expected or len(events)!=len(set(events)):
        raise ValueError('invalid census event IDs')
    limits={a:int(Decimal(a)*len(ids)) for a in ('0.01','0.025','0.05')}
    return dict(status='complete',population=len(ids),evaluated=len(ids),events=len(events),
        event_ids=sorted(events),event_rate=len(events)/len(ids),allowed_events=limits,
        accepted={a:len(events)<=limit for a,limit in limits.items()},
        scope='exact event rate on the complete frozen finite pool',loss=row['loss'])


def freeze_family(declaration):
    required=declaration['required_members'];members=declaration['members']
    names=[m['name'] for m in members]
    if not required or len(required)!=len(set(required)) or len(names)!=len(set(names)) or set(names)!=set(required):
        raise ValueError('all and only predeclared family members must be supplied')
    candidates={};sources={};excluded=[]
    for member in members:
        path=Path(member['result']).resolve();result=read(path);sources[str(path)]=sha(path)
        if result.get('status') not in ('complete','blocked'): raise ValueError('family member not terminal: '+member['name'])
        if member.get('include') is False:
            if not member.get('reason'): raise ValueError('excluded terminal member needs explicit reason')
            excluded.append(dict(name=member['name'],status=result['status'],reason=member['reason'],source=str(path),source_sha256=sha(path)))
            continue
        if result['status']!='complete': raise ValueError('blocked family member must be explicitly excluded')
        row=result.get('selected')
        if not row or not row.get('qualified') or not isinstance(row.get('candidate'),dict):
            raise ValueError('family member has no qualified frozen selection: '+member['name'])
        if validate(row['candidate']): raise ValueError('selection is not an executable SafeAuto declaration')
        key=identity(row['candidate'])
        item=candidates.setdefault(key,dict(key=key,candidate=row['candidate'],members=[],sources=[]))
        item['members'].append(member['name']);item['sources'].append(dict(path=str(path),sha256=sha(path),observation_id=row.get('observation_id')))
    return dict(required_members=required,candidates=list(candidates.values()),excluded=excluded),sources


def prepare(out, *, family, spec, pool, audit, campaign, protocol, prior_confirmation=None, runtime_manifest=None):
    started=time.monotonic();out=out.resolve()
    selected,results=freeze_family(read(family))
    prior_cost=0.
    if prior_confirmation is not None:
        from h_followup_confirmation import family_identity
        confirmed=read(prior_confirmation)
        if confirmed.get('status')!='complete' or confirmed.get('family_identity')!=family_identity(selected):
            raise ValueError('prior confirmation family is not complete or differs')
        prior_cost=confirmed['confirmation_cost_s']
        if not math.isfinite(prior_cost) or not 0<=prior_cost<8*3600:
            raise ValueError('invalid or exhausted shared confirmation budget')
        if not math.isclose(confirmed['remaining_shared_budget_s'],8*3600-prior_cost,abs_tol=1e-6):
            raise ValueError('confirmation remaining shared budget disagrees')
    entries=read(pool)['entries'];data=read(spec);checked=read(audit)
    if len(entries)!=107 or checked['original_pool_remaining_after_all_audited_input_use']!=107 or checked['unresolved']:
        raise ValueError('H4 requires the audited fresh107 pool')
    if entries != checked['reserved_entries']: raise ValueError('pool entries differ from input-use audit')
    if data['sample_ids']!=[r['id'] for r in entries] or len({r['group'] for r in entries})!=107:
        raise ValueError('spec differs from complete reserved pool')
    reserved={r['group'] for r in entries}
    for recent in recent_specs(campaign.parents[1],out):
        rows={str(r['id']):r for r in read(recent['conversation'])}
        if reserved & input_groups([rows[str(i)] for i in recent['sample_ids']]):
            raise ValueError('fresh pool consumed since input audit: '+recent['path'])
    for record in checked['retrieval']:
        if sha(record['path'])!=record['sha256']: raise ValueError('retrieval audit changed')
    original=read(campaign/'frozen.json')
    from h2_followup_campaign import verified_artifacts
    artifact_hashes=verified_artifacts(original)
    out.mkdir(parents=True,exist_ok=False);controller=out/'controller';controller.mkdir()
    for path in Path(__file__).parent.glob('*.py'):shutil.copy2(path,controller/path.name)
    for src,name in [(family,'family_declaration.json'),(spec,'spec.json'),(pool,'pool.json'),(audit,'input_audit.json'),(protocol,'protocol.md')]:
        shutil.copy2(src,out/name)
    save(out/'candidate_family.json',selected)
    files=list(controller.glob('*.py'))+[out/n for n in ('family_declaration.json','spec.json','pool.json','input_audit.json','protocol.md','candidate_family.json')]
    files += [campaign/'frozen.json',Path(original['worker'])/'frozen.json']
    runtime=Path(runtime_manifest or original.get('runtime_manifest') or Path(__file__).resolve().parents[2]/'runs/streaming/driver_595_71_05_20261114/runtime.json')
    files.append(runtime)
    if prior_confirmation is not None:files.append(prior_confirmation)
    files += [Path(p) for p in artifact_hashes]
    sources={str(p):sha(p) for p in files};sources.update(results)
    for video,info in data['video_files'].items():
        path=Path(data['upstream'])/video
        if path.stat().st_size!=info['bytes'] or sha(path)!=info['sha256']:raise ValueError('reserved video identity changed')
        sources[str(path)]=info['sha256']
    if sha(data['conversation'])!=data['conversation_sha256']:raise ValueError('conversation changed')
    sources[data['conversation']]=data['conversation_sha256']
    save(out/'frozen.json',dict(worker=original['worker'],worker_python=original['worker_python'],
        artifacts=original['artifacts'],runtime_manifest=str(runtime),execution_seconds=8*3600,
        prior_confirmation=str(prior_confirmation) if prior_confirmation else None,prior_confirmation_cost_s=prior_cost,
        job_seconds=3600,reserve_bytes=25*2**30,launch_free_bytes=27*2**30,
        source_sha256=sources,prepare_s=time.monotonic()-started,prepared_epoch=time.time()))
    save(out/'state.json',dict(status='prepared',workers=[],heartbeat_epoch=time.time()))


def execute(out, frozen, family, oracle, paid, cost, persist):
    """Completed measurements are reused; only infrastructure attempts can retry."""
    ids=read(out/'spec.json')['sample_ids'];results={}
    native_key=identity(native_start())
    queue=[dict(key=native_key,candidate=native_start(),members=['native'])]
    queue += [c for c in family['candidates'] if c['key']!=native_key]
    for item in queue:
        key=item['key'];native=key==native_key
        previous=[p['row'] for p in paid if identity(p['row']['candidate'])==key and p['row']['status']!='infrastructure_failure']
        if len(previous)>1:raise ValueError('duplicate completed census measurement')
        if previous:
            row=previous[0]
            if native:
                if classify(row,True)!='qualified':raise InfrastructureStop('paid native gate failed')
                oracle.reference,replay=ledger(Path(row['output']),ids)
                if not all(replay.values()):raise InfrastructureStop('paid native no longer self-replays')
        else:
            remaining=frozen['execution_seconds']-cost()
            if remaining<=0:raise BudgetEnd('census cumulative execution budget')
            row=persist(item,remaining)
        if classify(row,native)=='infrastructure_failure' or (native and classify(row,True)!='qualified'):
            raise InfrastructureStop(row.get('reason','native or infrastructure gate failed'))
        results[key]=census_result(row,ids)
        save(out/'census.json',dict(family=family,results=results))
    return results


def run(out):
    started=time.monotonic();f=read(out/'frozen.json')
    attempts=os.environ.get('H_SUPERVISOR_TASK_ATTEMPTS');current=os.environ.get('H_SUPERVISOR_ATTEMPT_DIR')
    if not attempts or not current:raise ValueError('run requires recoverable H supervisor attempt clocks')
    auth=read(out/'authorization.json')
    if auth.get('approved') is not True or auth.get('freeze_sha256')!=sha(out/'frozen.json'):
        raise ValueError('matching frozen census authorization required')
    if (out/'finished.json').exists() and read(out/'finished.json')['status'] in ('complete','blocked'):return
    prior=attempt_wall(attempts,current);paid=read(out/'paid.json') if (out/'paid.json').exists() else []
    paid=recover_pending(out,paid,prior)
    from h_followup_delivery_prepare import preparation_extra
    prepare_tail=preparation_extra(f)
    def cost():return f.get('prior_confirmation_cost_s',0.)+f['prepare_s']+prepare_tail+prior+time.monotonic()-started
    done=threading.Event();thread=None;oracle=None
    def emit(status,reason=None,**extra):
        done.set()
        if thread:thread.join(timeout=6)
        value=dict(status=status,reason=reason,total_cost_s=cost(),cost_s=cost(),query_count=len(paid),
            completed_ids=[p['row']['observation_id'] for p in paid],prepare_hook_extra_s=prepare_tail,workers=[],heartbeat_epoch=time.time(),**extra)
        save(out/'finished.json',value);save(out/'state.json',value)
    try:
        for path,digest in f['source_sha256'].items():
            if sha(path)!=digest:raise ValueError('census identity changed: '+path)
        from driver_runtime import runtime_environment
        os.environ.update(runtime_environment(f['runtime_manifest']));verify_worker(Path(f['worker']))
        if cost()>=f['execution_seconds']:raise BudgetEnd('census cumulative execution budget')
        if shutil.disk_usage(out).free<f['launch_free_bytes']:
            emit('waiting_resources','disk_growth_reserve');return
        root=out/'oracle'/('attempt_'+Path(current).name.removeprefix('attempt_'))
        oracle=ProcessOracle(root=root,spec=out/'spec.json',source_dir=Path(f['worker'])/'source',
            python=f['worker_python'],job_timeout_s=f['job_seconds'],reserve_bytes=f['reserve_bytes'],artifacts=f['artifacts'])
        def heartbeat():
            while not done.is_set():
                workers=[];active=root/'active.json'
                if active.exists():
                    a=read(active);workers=[dict(pid=a['pid'],pgid=a['pgid'],proc_start_ticks=a['worker_proc_start_ticks'],
                        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())]
                save(out/'state.json',dict(status='running',cost_s=cost(),workers=workers,heartbeat_epoch=time.time(),query_count=len(paid),completed_ids=[p['row']['observation_id'] for p in paid]))
                done.wait(5)
        thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
        def persist(item,remaining):
            pending=dict(candidate=deepcopy(item['candidate']),proposal=None,started_epoch=time.time(),
                prior_wall_s=prior,elapsed_before_query_s=time.monotonic()-started,
                observation_id=f'census_{len(paid)+1:04d}',oracle_root=str(root),
                receipt_name=f'q{oracle.index+1:04d}_{item["key"][:12]}.receipt.json')
            save(out/'pending.json',pending)
            row=oracle(item['candidate'],remaining);row['observation_id']=pending['observation_id']
            row['campaign_cost_s']=cost();paid.append(dict(row=row,proposal=None));save(out/'paid.json',paid)
            (out/'pending.json').unlink(missing_ok=True);return row
        results=execute(out,f,read(out/'candidate_family.json'),oracle,paid,cost,persist)
        emit('complete',results=results)
    except InfrastructureStop as error:emit('stopped',str(error))
    except BudgetEnd as error:emit('blocked',str(error))
    except Exception as error:emit('blocked',f'{type(error).__name__}: {error}')
    finally:done.set()


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='action',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('--out',type=Path,required=True)
    for key in ('family','spec','pool','audit','campaign','protocol'):prep.add_argument('--'+key,type=Path,required=True)
    prep.add_argument('--prior-confirmation',type=Path)
    prep.add_argument('--runtime-manifest',type=Path)
    run_parser=sub.add_parser('run');run_parser.add_argument('--out',type=Path,required=True)
    args=vars(parser.parse_args());action=args.pop('action');out=args.pop('out')
    if action=='prepare':prepare(out,**args)
    else:run(out)


if __name__=='__main__':main()
