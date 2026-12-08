"""Paid deterministic continuation of infrastructure-stopped G3 methods.

No original artifact is modified. `audit` and `prepare` are CPU-only.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

METHODS=('overdrive','coordinate_forward','random','smac')
MAX_ATTEMPTS=2
GLOBAL_SECONDS=60*3600


def read(path): return json.loads(Path(path).read_text())


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''): h.update(block)
    return h.hexdigest()


def semantic(value):
    """Only nondeterministic timer fields are excluded from replay equality."""
    if isinstance(value,dict): return {k:semantic(v) for k,v in value.items() if k not in ('remaining_s','cpu_s')}
    if isinstance(value,list): return [semantic(v) for v in value]
    return value


def paid_cost(rows):
    ids=[r['observation_id'] for r in rows]
    if len(ids)!=len(set(ids)): raise ValueError('duplicate paid observation IDs')
    values=[r['cost_s'] for r in rows]
    if any(not math.isfinite(v) or v<0 for v in values): raise ValueError('invalid paid observation cost')
    return sum(values)


def history(result,name):
    rows=result['paid_observations'] if name=='overdrive' else result['trace']
    cost=paid_cost(rows)
    total=result['total_cost_s']
    if not math.isfinite(total) or total+1e-6<cost: raise ValueError('old total cost omits paid observations')
    if result.get('query_count',len(rows))!=len(rows): raise ValueError('old query count differs from ledger')
    return rows,total


def resumable(result):
    return result.get('status')=='stopped' and result.get('stop_reason')=='infrastructure_failure'


def budget_terminal(prior,reason,extra_s=0.):
    result=deepcopy(prior)
    result.update(status='complete',stop_reason=reason,original_stop_reason=prior.get('stop_reason'),
        original_result=prior.get('result'),total_cost_s=prior['total_cost_s']+extra_s,
        continuation='no new query; original paid infrastructure failure and incumbent retained')
    return result


def replay_od(initializer, old, *, allowed_infrastructure_ids):
    """Initializer builds the *frozen* policy with its original G2 inputs."""
    start=time.monotonic();policy=initializer()
    by_id={r['observation_id']:r for r in old['paid_observations']}
    if len(by_id)!=len(old['paid_observations']): raise ValueError('duplicate saved OD IDs')
    replayed=[];cleared=[]
    for saved in old['proposals']:
        if policy.stop_reason:
            last_id=replayed[-1] if replayed else None
            if policy.stop_reason!='infrastructure_failure' or last_id not in allowed_infrastructure_ids:
                raise ValueError('unregistered intermediate stop during OD replay')
            policy.stop_reason=None;cleared.append(last_id)
        proposed=policy.propose()
        if proposed is None or semantic(proposed)!=semantic(saved):
            raise ValueError('OD proposal mismatch at '+saved['proposal_id'])
        oid=old['proposal_observation_ids'][saved['proposal_id']]
        if oid not in by_id: raise ValueError('proposal missing paid observation')
        policy.observe(proposed,by_id[oid]);replayed.append(oid)
    restored=policy.receipt()
    for key in ('constants','seed','query_count','budgets','stop_reason','incumbent','profiles',
                'paid_observations','proposal_observation_ids','query_count_by_role','cost_by_role'):
        if restored[key]!=old[key]: raise ValueError('OD restored state mismatch: '+key)
    for key in ('normalizations','alias_skips','proposals'):
        if semantic(restored[key])!=semantic(old[key]): raise ValueError('OD replay mismatch: '+key)
    if not replayed or replayed[-1] not in allowed_infrastructure_ids or policy.stop_reason!='infrastructure_failure':
        raise ValueError('final OD stop is not authorized for continuation')
    # Preserve old clocks/receipts; reconstructed queues and RNG remain in place.
    policy.proposals=deepcopy(old['proposals'])
    policy.normalizations=deepcopy(old['normalizations'])
    policy.alias_skips=deepcopy(old['alias_skips'])
    policy.rule_cpu_s=old['rule_cpu_s']
    policy.preparation_cost_s=old['preparation_cost_s']
    policy.stop_reason=None;cleared.append(replayed[-1])
    return policy,dict(replayed_proposals=len(replayed),cleared_infrastructure_ids=cleared,
        replay_cpu_s=time.monotonic()-start,restored_queries=len(policy.observations),
        preserved_observation_ids=list(by_id),state_validation='matched frozen receipt')


class WallBudgetExpired(BaseException):
    pass


class ReplayOracle:
    """Rebuild baseline state from its paid trace, then invoke the real oracle."""
    def __init__(self, old_rows, live, allowed_infrastructure_ids):
        self.old=deepcopy(old_rows);self.live=live;self.allowed=set(allowed_infrastructure_ids)
        self.cursor=0;self.replay_start=time.monotonic();self.replay_cpu_s=None

    def __call__(self,candidate,remaining):
        if self.cursor<len(self.old):
            row=self.old[self.cursor]
            if candidate!=row['candidate']: raise ReplayMismatch('baseline proposal mismatch at '+str(self.cursor+1))
            self.cursor+=1;view=deepcopy(row)
            if row['status']=='infrastructure_failure':
                if row['observation_id'] not in self.allowed: raise ReplayMismatch('unregistered baseline infrastructure stop')
                view['status']='paid_infrastructure_failure'
            return view
        if self.replay_cpu_s is None: self.replay_cpu_s=time.monotonic()-self.replay_start
        return self.live(candidate,remaining)


class ReplayMismatch(BaseException):
    """Bypass the baseline's ordinary oracle-exception conversion and block."""
    pass


def initializer(campaign, frozen):
    from g0_quality_policy import QualityPolicy,adapt_g2
    from g3_search_campaign import acquisition
    g2=Path(frozen['g2']);observations,selected,debt=acquisition(g2)
    kwargs=adapt_g2(observations,read(g2/'parent_corrected_costs.json'),selected_parent_id=selected,native_anchor_id='native')
    return lambda:QualityPolicy(**deepcopy(kwargs),seed=frozen['seed'],query_budget=frozen['queries'],
        cost_budget_s=frozen['method_seconds'],preparation_cost_s=debt-paid_cost(observations))


def initial_results(campaign,prior_recovery=None):
    """Bind the newest paid receipts without discarding an earlier charge."""
    campaign=Path(campaign).resolve()
    sources={name:campaign/name/'finished.json' for name in METHODS}
    shared=read(campaign/'finished.json').get('campaign_shared_s',0.) if (campaign/'finished.json').exists() else 0.
    provenance=[]
    if prior_recovery is not None:
        prior_recovery=Path(prior_recovery).resolve()
        frozen=read(prior_recovery/'frozen.json');finished=read(prior_recovery/'finished.json')
        if Path(frozen['campaign']).resolve()!=campaign: raise ValueError('prior recovery belongs to another campaign')
        if finished.get('status') not in ('complete','blocked'): raise ValueError('prior recovery is not terminal')
        by_name={row['method']:row for row in finished['methods']}
        if len(finished['methods'])!=len(METHODS) or set(by_name)!=set(METHODS):
            raise ValueError('prior recovery lacks unique final method receipts')
        for name,entry in by_name.items():
            path=Path(entry['result']).resolve();latest=read(path);original=read(sources[name])
            for key in ('status','stop_reason','total_cost_s','query_count'):
                if latest.get(key)!=entry.get(key): raise ValueError('prior summary differs from method receipt: '+name)
            old_rows,old_cost=history(original,name);rows,cost=history(latest,name)
            if rows[:len(old_rows)]!=old_rows or cost<old_cost:
                raise ValueError('prior recovery dropped or changed paid history: '+name)
            if original['status']=='complete' and latest!=original:
                raise ValueError('completed original method was changed: '+name)
            sources[name]=path
        shared=finished['shared_s']
        if not math.isfinite(shared) or shared<0: raise ValueError('invalid inherited shared cost')
        total=sum(read(path)['total_cost_s'] for path in sources.values())+shared
        if not math.isclose(total,finished['total_execution_s'],abs_tol=1e-6):
            raise ValueError('prior recovery total does not match its paid methods and shared cost')
        provenance=[prior_recovery/'frozen.json',prior_recovery/'finished.json']
    return sources,shared,provenance


def audit_od(campaign,out,prior_recovery=None):
    campaign=Path(campaign).resolve();sys.path.insert(0,str(campaign/'controller'))
    sources,_,_=initial_results(campaign,prior_recovery)
    frozen=read(campaign/'frozen.json');old=read(sources['overdrive'])
    rows,total=history(old,'overdrive')
    allowed={r['observation_id'] for r in rows if r['status']=='infrastructure_failure'}
    policy,receipt=replay_od(initializer(campaign,frozen),old,allowed_infrastructure_ids=allowed)
    # CPU audit does not call propose again or consume any GPU objective.
    receipt.update(old_total_cost_s=total,query_count=len(policy.observations),
        remaining_queries=frozen['queries']-len(policy.observations),
        remaining_seconds_before_replay=frozen['method_seconds']-total,
        source_result=str(sources['overdrive']),source_result_sha256=sha(sources['overdrive']),gpu_used=False)
    save(out,receipt)
    return receipt


def prepare(campaign,out,protocol,prior_recovery=None,runtime_manifest=None):
    start=time.monotonic();campaign=Path(campaign).resolve();out=Path(out).resolve()
    old=read(campaign/'frozen.json')
    if not (campaign/'finished.json').exists(): raise ValueError('original campaign is not finished')
    if read(campaign/'finished.json')['status']!='complete': raise ValueError('unsupported interrupted original supervisor')
    acquisition_identity=read(campaign/'acquisition_identity.json')
    for path,expected in dict(old['source_sha256'],**acquisition_identity).items():
        if sha(path)!=expected: raise ValueError('original frozen identity changed: '+path)
    sources,inherited_shared,provenance=initial_results(campaign,prior_recovery)
    if prior_recovery is not None:
        for path,expected in read(Path(prior_recovery)/'frozen.json')['source_sha256'].items():
            if sha(path)!=expected: raise ValueError('prior recovery frozen identity changed: '+path)
    if runtime_manifest is not None:
        from driver_runtime import verify_runtime
        runtime_manifest=Path(runtime_manifest).resolve()
        verify_runtime(runtime_manifest)
    out.mkdir(parents=True,exist_ok=False);controller=out/'controller'
    shutil.copytree(campaign/'controller',controller)
    current=Path(__file__).resolve().parent
    for name in ('g3_resume_search.py','g3_full_space_oracle.py','driver_runtime.py'):
        shutil.copy2(current/name,controller/name)
    shutil.copy2(protocol,out/'protocol.md')
    paths=list(controller.glob('*.py'))+[out/'protocol.md',campaign/'frozen.json',campaign/'finished.json',campaign/'acquisition_identity.json']
    paths += [campaign/name/'finished.json' for name in METHODS]
    paths += list(sources.values())+provenance
    if runtime_manifest is not None:
        paths += [runtime_manifest]+[Path(path) for path in read(runtime_manifest)['source_sha256']]
    # Each baseline keeps its own paid anchor, including the recorded outputs.
    for name in METHODS:
        if name=='overdrive': continue
        prior=read(sources[name])
        if prior.get('trace') and prior['trace'][0].get('output'):
            paths+=list(Path(prior['trace'][0]['output']).glob('*.json'))
    paths += [Path(path) for path in old['source_sha256']]
    paths += [Path(path) for path in acquisition_identity]
    save(out/'frozen.json',dict(campaign=str(campaign),seed=old['seed'],queries=old['queries'],
        method_seconds=old['method_seconds'],global_seconds=GLOBAL_SECONDS,max_attempts=MAX_ATTEMPTS,
        backoff_s=60.,job_seconds=old['job_seconds'],worker=old['worker'],controller_python=old['controller_python'],
        finalization_grace_s=5.,
        original_shared_s=inherited_shared,initial_results={name:str(path) for name,path in sources.items()},
        prior_recovery=str(Path(prior_recovery).resolve()) if prior_recovery is not None else None,
        runtime_manifest=str(runtime_manifest) if runtime_manifest is not None else None,
        continuation_registration='new authorized recovery attempts; original search budgets and seed unchanged',
        source_sha256={str(p):sha(p) for p in paths},prepared_epoch=time.time(),preparation_s=time.monotonic()-start))


def verify(out):
    frozen=read(out/'frozen.json');auth=read(out/'authorization.json')
    if auth.get('approved') is not True or auth.get('freeze_sha256')!=sha(out/'frozen.json'):
        raise ValueError('missing matching recovery authorization')
    for path,digest in frozen['source_sha256'].items():
        if sha(path)!=digest: raise ValueError('recovery identity changed: '+path)
    if frozen.get('runtime_manifest'):
        from driver_runtime import verify_runtime,runtime_environment
        verify_runtime(Path(frozen['runtime_manifest']))
        os.environ.update(runtime_environment(Path(frozen['runtime_manifest'])))
    from g3_search_campaign import verify as verify_original
    verify_original(Path(frozen['campaign']))
    return frozen


def selected(rows):
    qualified=[r for r in rows if r.get('qualified')]
    return min(qualified,key=lambda r:r['loss']) if qualified else None


def native_reference_path(name,old_rows,original):
    if name=='overdrive': return Path(original['worker'])/'native'
    from g0_full_space import native_start
    anchor=old_rows[0]
    if anchor['candidate']!=native_start() or not anchor.get('qualified') or not anchor.get('output'):
        raise ValueError('baseline lacks its own successful paid native anchor')
    return Path(anchor['output'])


def interrupted_result(folder,prior,name,number,wall_s,backoff_s):
    """Retain completed and in-flight charges even when state cannot be restored."""
    old_rows,old_total=history(prior,name)
    new=read(folder/'paid.json') if (folder/'paid.json').exists() else []
    pending=read(folder/'pending.json') if (folder/'pending.json').exists() else None
    if pending and pending['query']>len(old_rows)+len(new):
        row=dict(candidate=pending['candidate'],status='infrastructure_failure',qualified=False,loss=None,
            cost_s=max(0.,time.time()-pending['started_epoch']),event_sample_ids=None,
            observation_id=f'g3_resume_{name}_a{number}_{pending["query"]:04d}',
            reason='supervisor interrupted controller and its owned worker')
        if name=='overdrive' and (folder/'proposal.json').exists():
            proposal=read(folder/'proposal.json')
            row.update(context=proposal['context'],raw_candidate=proposal['raw_candidate'],
                       raw_key=proposal['raw_key'],canonical_key=proposal['canonical_key'])
        new.append(row)
    full=deepcopy(old_rows)+new
    result=dict(status='blocked',method=name,attempt=number,query_count=len(full),selected=selected(full),
        total_cost_s=max(old_total+backoff_s+wall_s,paid_cost(full)),backoff_s=backoff_s,
        resume_wall_s=wall_s,new_oracle_s=sum(r['cost_s'] for r in new),
        reason='controller interruption or wall deadline; complete search state needs audit')
    result['paid_observations' if name=='overdrive' else 'trace']=full
    save(folder/'interrupted_paid.json',new)
    return result


def attempt(out,name,number):
    began=time.monotonic();config=read(out/'frozen.json');campaign=Path(config['campaign'])
    folder=out/name/f'attempt_{number:02d}';request=read(folder/'request.json')
    old=read(request['prior_result']);old_rows,old_total=history(old,name)
    carried=old_total+request['backoff_s'];new_rows=[];policy=None;oracle=None
    replay_receipt=None;result=None
    def current_cost(): return carried+time.monotonic()-began
    try:
        verify(out)
        if not resumable(old): raise ValueError('only registered infrastructure stops can resume')
        if len(old_rows)>=config['queries'] or carried>=config['method_seconds']:
            raise WallBudgetExpired()
        from g3_full_space_oracle import ProcessOracle
        from safeauto_mixed_census import ledger
        original=read(campaign/'frozen.json')
        oracle=ProcessOracle(root=folder/'oracle',spec=Path(original['worker'])/'spec.json',
            source_dir=Path(original['worker'])/'source',python=original['worker_python'],
            job_timeout_s=original['job_seconds'],reserve_bytes=original['reserve_bytes'],artifacts=original['artifacts'])
        reference_path=native_reference_path(name,old_rows,original)
        oracle.reference,repeated=ledger(reference_path,oracle.ids)
        if not all(repeated.values()): raise ValueError('original paid native no longer self-replays')
        allowed={r['observation_id'] for r in old_rows if r['status']=='infrastructure_failure'}
        def live(candidate,remaining):
            allowance=min(config['method_seconds']-current_cost(),request['execution_allowance_s']-(time.monotonic()-began),remaining)
            if allowance<=0: raise WallBudgetExpired()
            if len(old_rows)+len(new_rows)>=config['queries']: raise WallBudgetExpired()
            index=len(old_rows)+len(new_rows)+1
            save(folder/'pending.json',dict(candidate=candidate,started_epoch=time.time(),query=index))
            row=oracle(candidate,allowance)
            row.update(observation_id=f'g3_resume_{name}_a{number}_{index:04d}',campaign_cost_s=current_cost())
            new_rows.append(row);save(folder/'paid.json',new_rows)
            (folder/'pending.json').unlink(missing_ok=True)
            return row
        if name=='overdrive':
            policy,replay_receipt=replay_od(initializer(campaign,original),old,allowed_infrastructure_ids=allowed)
            save(folder/'replay.json',replay_receipt)
            while True:
                # Preserve all previous clocks; add actual replay/continuation wall once.
                policy.preparation_cost_s=current_cost()-paid_cost(list(policy.observations.values()))-policy.rule_cpu_s
                proposal=policy.propose()
                if proposal is None: break
                save(folder/'proposal.json',proposal)
                row=live(proposal['candidate'],proposal['remaining_s'])
                row.update(context=proposal['context'],event_sample_ids=row.get('event_ids'),
                    raw_candidate=proposal['raw_candidate'],raw_key=proposal['raw_key'],canonical_key=proposal['canonical_key'])
                policy.observe(proposal,row);save(folder/'paid.json',new_rows)
                save(folder/'policy.json',policy.receipt())
            result=policy.receipt();result['selected']=result['incumbent']
        else:
            from g0_full_space_baselines import run as baseline
            replay=ReplayOracle(old_rows,live,allowed)
            try:
                result=baseline(name,replay,queries=config['queries'],seconds=config['method_seconds']-(old_total-paid_cost(old_rows)),
                    seed=original['seed'],out=folder/'smac')
            finally:
                replay_receipt=dict(replayed_observations=replay.cursor,expected_observations=len(old_rows),
                    replay_cpu_s=replay.replay_cpu_s if replay.replay_cpu_s is not None else time.monotonic()-replay.replay_start)
                save(folder/'replay.json',replay_receipt)
            if replay.cursor!=len(old_rows): raise ValueError('baseline stopped before replaying complete history')
            full=deepcopy(old_rows)+deepcopy(new_rows)
            result.update(trace=full,query_count=len(full),selected=selected(full))
        result.update(status='stopped' if result.get('stop_reason')=='infrastructure_failure' else 'complete')
    except WallBudgetExpired:
        rows=list(policy.observations.values()) if policy else deepcopy(old_rows)+deepcopy(new_rows)
        result=dict(status='complete',stop_reason='cost_or_query_budget',query_count=len(rows),selected=selected(rows))
        if name=='overdrive' and policy:
            result.update(policy.receipt());result.update(status='complete',stop_reason='cost_or_query_budget',selected=policy.incumbent)
        elif name=='overdrive':
            result=dict(deepcopy(old),status='complete',stop_reason='cost_or_query_budget',paid_observations=rows,selected=selected(rows))
        elif name!='overdrive': result['trace']=rows
    except (Exception,ReplayMismatch) as exc:
        rows=list(policy.observations.values()) if policy else deepcopy(old_rows)+deepcopy(new_rows)
        result=dict(status='blocked',reason=f'{type(exc).__name__}: {exc}',query_count=len(rows),selected=selected(rows))
        if name=='overdrive' and policy: result.update(policy.receipt())
        elif name=='overdrive': result.update(paid_observations=rows)
        elif name!='overdrive': result['trace']=rows
        result['status']='blocked'
    finally:
        if result is None: result=dict(status='blocked',reason='attempt interrupted without a result')
        result.update(method=name,attempt=number,prior_result=request['prior_result'],old_total_cost_s=old_total,
            total_cost_s=current_cost(),backoff_s=request['backoff_s'],resume_wall_s=time.monotonic()-began,
            new_oracle_s=sum(r['cost_s'] for r in new_rows),replay=replay_receipt,
            source_identity=read(campaign/'frozen.json')['worker'])
        save(folder/'finished.json',result)


def _run(out):
    began=time.monotonic();config=verify(out);campaign=Path(config['campaign'])
    sources=config.get('initial_results',{name:str(campaign/name/'finished.json') for name in METHODS})
    results={name:dict(read(path),result=str(path)) for name,path in sources.items()}
    active=None;charged_attempt_s=0.;backoff_total=0.;status='blocked';reason=None
    def shared_cost():
        return config['preparation_s']+config['original_shared_s']+max(0.,time.monotonic()-began-charged_attempt_s-backoff_total)
    try:
        for name in METHODS:
            for number in range(1,config['max_attempts']+1):
                prior=results[name]
                if not resumable(prior): break
                old_rows,old_total=history(prior,name)
                used=sum(row['total_cost_s'] for row in results.values())+shared_cost()
                if len(old_rows)>=config['queries'] or old_total>=config['method_seconds'] or used>=config['global_seconds']:
                    why='query_budget' if len(old_rows)>=config['queries'] else ('cost_budget' if old_total>=config['method_seconds'] else 'global_budget')
                    current=budget_terminal(prior,why);current['result']=str(out/name/'finished.json')
                    results[name]=current;save(out/name/'finished.json',current);break
                backoff=0.
                if number>1:
                    before=time.monotonic();delay=min(config['backoff_s'],config['method_seconds']-old_total,config['global_seconds']-used)
                    while time.monotonic()-before<delay:
                        save(out/'active.json',dict(method=name,stage='backoff',heartbeat_epoch=time.time()))
                        time.sleep(min(2.,max(0.,delay-(time.monotonic()-before))))
                    backoff=time.monotonic()-before
                    backoff_total+=backoff
                allowance=min(config['method_seconds']-old_total-backoff,config['global_seconds']-used-backoff)
                if allowance<=0:
                    current=budget_terminal(prior,'cost_or_global_budget',backoff);current['result']=str(out/name/'finished.json')
                    results[name]=current;save(out/name/'finished.json',current);break
                folder=out/name/f'attempt_{number:02d}';folder.mkdir(parents=True,exist_ok=False)
                save(folder/'request.json',dict(prior_result=prior['result'],backoff_s=backoff,execution_allowance_s=allowance))
                command=[config['controller_python'],str(out/'controller'/'g3_resume_search.py'),'method',
                    '--out',str(out),'--name',name,'--attempt',str(number)]
                started=time.monotonic()
                wall_limit=False
                with (folder/'controller.log').open('w') as log:
                    process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1'))
                    active=(folder,process,name,number,prior,started,backoff)
                    while process.poll() is None:
                        save(out/'active.json',dict(method=name,attempt=number,pid=process.pid,heartbeat_epoch=time.time(),
                            elapsed_s=time.monotonic()-started,allowance_s=allowance))
                        if time.monotonic()-started>=allowance:
                            wall_limit=True
                            finalize_controller(process,config.get('finalization_grace_s',5.))
                            break
                        time.sleep(min(2.,max(.01,allowance-(time.monotonic()-started))))
                cleanup_attempt(folder,process);active=None
                if not (folder/'finished.json').exists():
                    save(folder/'finished.json',interrupted_result(folder,prior,name,number,time.monotonic()-started,backoff))
                current=read(folder/'finished.json');current['result']=str(folder/'finished.json')
                if resumable(current) and (wall_limit or current['total_cost_s']>=config['method_seconds']
                        or current.get('query_count',0)>=config['queries']):
                    current=budget_terminal(current,'cost_or_query_budget')
                results[name]=current;save(out/name/'finished.json',current)
                save(out/'progress.json',list(results.values()))
                charged_attempt_s+=current.get('resume_wall_s',time.monotonic()-started)
        complete=all(r.get('status')=='complete' for r in results.values())
        status='complete' if complete else 'blocked'
        if not complete: reason='one or more methods remain stopped or could not be safely replayed'
    except Exception as exc: reason=f'{type(exc).__name__}: {exc}'
    finally:
        if active:
            folder,process,name,number,prior,started,backoff=active;cleanup_attempt(folder,process)
            if not (folder/'finished.json').exists():
                save(folder/'finished.json',interrupted_result(folder,prior,name,number,time.monotonic()-started,backoff))
            current=read(folder/'finished.json');current['result']=str(folder/'finished.json')
            results[name]=current;save(out/name/'finished.json',current)
            charged_attempt_s+=current.get('resume_wall_s',time.monotonic()-started)
        shared=shared_cost()
        final_methods=[]
        for name,row in results.items():
            entry=dict(method=name,**{k:v for k,v in row.items() if k!='method'})
            if (out/name/'finished.json').exists(): entry['result']=str(out/name/'finished.json')
            final_methods.append(entry)
        save(out/'finished.json',dict(status=status,reason=reason,methods=final_methods,
            total_execution_s=sum(r['total_cost_s'] for r in results.values())+shared,shared_s=shared,
            recovery_wall_s=time.monotonic()-began,finished_epoch=time.time()))
        (out/'active.json').unlink(missing_ok=True)


def run(out):
    try: _run(out)
    except Exception as exc:
        if not (out/'finished.json').exists():
            save(out/'finished.json',dict(status='blocked',reason=f'{type(exc).__name__}: {exc}',
                methods=[],finished_epoch=time.time()))


def finalize_controller(process,grace_s):
    """Allow only receipt finalization after the objective allowance expires."""
    try:
        process.wait(timeout=grace_s)
        return
    except subprocess.TimeoutExpired: pass
    try: os.killpg(process.pid,signal.SIGTERM)
    except ProcessLookupError: return


def cleanup_attempt(folder,process):
    from g3_search_campaign import cleanup_owned
    cleanup_owned(folder,process)


def interrupted(signum,frame): raise RuntimeError(f'recovery interrupted by signal {signum}')


if __name__=='__main__':
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run','method','audit'))
    parser.add_argument('--campaign',type=Path);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--prior-recovery',type=Path)
    parser.add_argument('--runtime-manifest',type=Path)
    parser.add_argument('--protocol',type=Path,default=Path('findings/streaming/g3_recovery_20261113/protocol.md'))
    parser.add_argument('--name',choices=METHODS);parser.add_argument('--attempt',type=int)
    args=parser.parse_args();out=args.out.resolve()
    if args.action=='prepare': prepare(args.campaign,out,args.protocol,args.prior_recovery,args.runtime_manifest)
    elif args.action=='audit': print(json.dumps(audit_od(args.campaign,out,args.prior_recovery)))
    elif args.action=='method': attempt(out,args.name,args.attempt)
    else: run(out)
