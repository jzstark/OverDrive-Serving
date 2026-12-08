"""Warm H4 strict search with paid disjoint screens and resumable pilot/search."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import shutil
import threading
import time

from g0_full_space import identity,native_start
from g0_quality_policy import adapt_g2
from g3_full_space_oracle import ProcessOracle
from g3_resume_search import semantic,paid_cost
from g3_search_campaign import acquisition,verify_worker
from h1_followup_campaign import attempt_wall,recover_pending
from h2_followup_campaign import verified_artifacts
from h4_safeauto_data import read,sha,input_groups
from h4_staged_quality import screen,write_segments
from h4_strict_policy import StrictPolicy
from safeauto_mixed_census import ledger
from toolbox_supervisor import save

ROOT=Path(__file__).resolve().parents[2]


class ResourceWait(Exception): pass


def prepare(out,alpha,protocol,data,campaign):
    started=time.monotonic();out=out.resolve();original=read(campaign/'frozen.json')
    artifacts=verified_artifacts(original);g2=Path(original['g2'])
    rows,parent,total=acquisition(g2)
    out.mkdir(parents=True,exist_ok=False);controller=out/'controller';controller.mkdir()
    for path in Path(__file__).parent.glob('*.py'):shutil.copy2(path,controller/path.name)
    shutil.copy2(protocol,out/'protocol.md')
    prefix=dict(rows=rows,parent=parent,total_cost_s=total,corrections=read(g2/'parent_corrected_costs.json'))
    save(out/'prefix.json',prefix)
    paths=write_segments(data/'h4_dev256_spec.json',out/'segments')
    reserved={r['group'] for r in read(data/'h4_input_audit.json')['reserved_entries']}
    full=read(data/'h4_dev256_spec.json');byid={str(r['id']):r for r in read(full['conversation'])}
    if reserved & input_groups([byid[i] for i in full['sample_ids']]):raise ValueError('development consumes reserved census target/RAG')
    context_ids=adapt_g2(rows,prefix['corrections'],selected_parent_id=parent,native_anchor_id='native')['reference']['context']['sample_ids']
    if read(paths[0])['sample_ids']!=context_ids:raise ValueError('first segment differs from paid G2 profile inputs')
    runtime=ROOT/'runs/streaming/driver_595_71_05_20261114/runtime.json'
    files=list(controller.glob('*.py'))+[out/'protocol.md',out/'prefix.json',runtime,campaign/'frozen.json',Path(original['worker'])/'frozen.json']
    files += [g2/name for name in ('observations.json','selection.json','finished.json','parent_corrected_costs.json')]
    files += [Path(p) for p in paths]+[data/'h4_dev256_spec.json',data/'h4_input_audit.json']
    sources={str(p):sha(p) for p in files};sources.update(artifacts)
    for p in paths:
        spec=read(p)
        if sha(spec['conversation'])!=spec['conversation_sha256']:raise ValueError('development conversation changed')
        sources[spec['conversation']]=spec['conversation_sha256']
        for video,info in spec['video_files'].items():
            actual=Path(spec['upstream'])/video
            if sha(actual)!=info['sha256']:raise ValueError('development video changed')
            sources[str(actual)]=info['sha256']
    save(out/'frozen.json',dict(alpha=alpha,seed=2026111604,queries=200,method_seconds=14*3600,
        pilot_seconds=3600,pilot_note='two alpha tracks have one hour each; combined pre-run cap two hours',
        worker=original['worker'],worker_python=original['worker_python'],artifacts=original['artifacts'],
        runtime_manifest=str(runtime),job_seconds=1800,reserve_bytes=25*2**30,launch_free_bytes=27*2**30,
        segments=paths,source_sha256=sources,preparation_s=time.monotonic()-started,prepared_epoch=time.time()))
    save(out/'state.json',dict(status='prepared',workers=[],heartbeat_epoch=time.time()))


def rebuild(prefix,frozen,decisions):
    args=adapt_g2(prefix['rows'],prefix['corrections'],selected_parent_id=prefix['parent'],native_anchor_id='native')
    policy=StrictPolicy(frozen['alpha'],**args,seed=frozen['seed'],query_budget=frozen['queries'],
        cost_budget_s=frozen['method_seconds'],preparation_cost_s=prefix['total_cost_s']-paid_cost(prefix['rows']))
    for item in decisions:
        proposal=policy.propose()
        if semantic(proposal)!=semantic(item['proposal']):raise ValueError('strict proposal replay mismatch')
        policy.observe(proposal,item['screen'],observation_id=item['observation_id'],cost_s=item['cost_s'])
    return policy


def phase_cost(prefix,frozen,phase,pilot,prior,current):
    return prefix['total_cost_s']+frozen['preparation_s']+(pilot if phase=='search' else 0.)+prior+current


def run(out,phase):
    started=time.monotonic();f=read(out/'frozen.json');prefix=read(out/'prefix.json')
    attempts=os.environ.get('H_SUPERVISOR_TASK_ATTEMPTS');current=os.environ.get('H_SUPERVISOR_ATTEMPT_DIR')
    if not attempts or not current:raise ValueError('strict run requires H supervisor clocks')
    auth=read(out/'authorization.json')
    if auth.get('approved') is not True or auth.get('freeze_sha256')!=sha(out/'frozen.json'):raise ValueError('strict authorization mismatch')
    terminal=out/('pilot_finished.json' if phase=='pilot' else 'finished.json')
    if terminal.exists() and read(terminal)['status'] in ('complete','blocked'):return
    prior=attempt_wall(attempts,current)
    pilot=0.
    if phase=='search' and (out/'pilot_finished.json').exists():
        pilot_result=read(out/'pilot_finished.json')
        if pilot_result.get('status')!='complete' or not pilot_result.get('selected',{}).get('qualified'):
            raise ValueError('successful expanded-native pilot required before search')
        pilot=attempt_wall(pilot_result['phase_attempts'])
        if pilot+1e-6<pilot_result['phase_execution_s']:raise ValueError('pilot wrapper clocks incomplete')
    if phase=='search' and not (out/'pilot_finished.json').exists():raise ValueError('pilot must finish before full search')
    paid=read(out/'paid.json') if (out/'paid.json').exists() else []
    pending=read(out/'pending.json') if (out/'pending.json').exists() else None
    paid=recover_pending(out,paid,prior)
    if pending:
        for item in paid:
            if item['row']['observation_id']==pending['observation_id']:
                item['row'].update(stage=pending['stage'],proposal_id=pending['proposal_id'])
        save(out/'paid.json',paid)
    decisions=read(out/'decisions.json') if (out/'decisions.json').exists() else []
    done=threading.Event();thread=None;oracles={};policy=None
    def cost():return phase_cost(prefix,f,phase,pilot,prior,time.monotonic()-started)
    def completed_ids():return [r['observation_id'] for r in prefix['rows']]+[p['row']['observation_id'] for p in paid]
    def query_count():return len(completed_ids())
    def remaining():
        result=f['method_seconds']-cost()
        if phase=='pilot':result=min(result,f['pilot_seconds']-prior-(time.monotonic()-started))
        return max(0.,result) if query_count()<f['queries'] else 0.
    def emit(status,reason):
        done.set()
        if thread:thread.join(timeout=6)
        result=dict(status=status,stop_reason=reason,phase=phase,total_cost_s=cost(),cost_s=cost(),
            phase_execution_s=prior+time.monotonic()-started,phase_attempts=attempts,inherited_pilot_wall_s=pilot,query_count=query_count(),completed_ids=completed_ids(),workers=[],heartbeat_epoch=time.time(),
            selected=policy.incumbent if policy else None,inherited_cost_s=prefix['total_cost_s'])
        save(terminal,result);save(out/f'{phase}_state.json',result);save(out/'state.json',result)
    try:
        for path,digest in f['source_sha256'].items():
            if sha(path)!=digest:raise ValueError('strict frozen identity changed: '+path)
        from driver_runtime import runtime_environment
        os.environ.update(runtime_environment(f['runtime_manifest']));verify_worker(Path(f['worker']))
        specs=[read(path) for path in f['segments']]
        policy=rebuild(prefix,f,decisions)
        def heartbeat():
            while not done.is_set():
                workers=[]
                for oracle in oracles.values():
                    path=oracle.root/'active.json'
                    if path.exists():
                        a=read(path);workers.append(dict(pid=a['pid'],pgid=a['pgid'],proc_start_ticks=a['worker_proc_start_ticks'],
                            boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip()))
                state=dict(status='running',cost_s=cost(),query_count=query_count(),completed_ids=completed_ids(),workers=workers,heartbeat_epoch=time.time())
                save(out/f'{phase}_state.json',state);save(out/'state.json',state)
                done.wait(5)
        thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
        while remaining()>0:
            proposal=policy.propose()
            if proposal is None:emit('complete',policy.engine.stop_reason);return
            saved=out/'current_proposal.json'
            if saved.exists() and semantic(read(saved))!=semantic(proposal):raise ValueError('pending proposal replay mismatch')
            save(saved,proposal)
            def call(stage,candidate,allowance):
                if shutil.disk_usage(out).free<f['launch_free_bytes']:raise ResourceWait('disk_growth_reserve')
                if stage not in oracles:
                    name=f'attempt_{phase}_{Path(current).name}_stage{stage}'
                    oracle=ProcessOracle(root=out/'oracle'/name,spec=Path(f['segments'][stage]),source_dir=Path(f['worker'])/'source',
                        python=f['worker_python'],job_timeout_s=f['job_seconds'],reserve_bytes=f['reserve_bytes'],artifacts=f['artifacts'])
                    natives=[p['row'] for p in paid if p['row'].get('stage')==stage and p['row']['candidate']==native_start() and p['row']['status']=='ok']
                    if natives:
                        oracle.reference,replay=ledger(Path(natives[0]['output']),oracle.ids)
                        if not all(replay.values()):raise ValueError('paid stage native no longer replays')
                    oracles[stage]=oracle
                oracle=oracles[stage]
                pending=dict(candidate=deepcopy(candidate),proposal=None,stage=stage,proposal_id=proposal['proposal_id'],
                    started_epoch=time.time(),prior_wall_s=prior,elapsed_before_query_s=time.monotonic()-started,
                    observation_id=f'h4_{query_count()+1:04d}',oracle_root=str(oracle.root),
                    receipt_name=f'q{oracle.index+1:04d}_{identity(candidate)[:12]}.receipt.json')
                save(out/'pending.json',pending)
                row=oracle(candidate,min(allowance,remaining()));row.update(observation_id=pending['observation_id'],stage=stage,
                    proposal_id=proposal['proposal_id'],campaign_cost_s=cost())
                paid.append(dict(row=row,proposal=None));save(out/'paid.json',paid);(out/'pending.json').unlink(missing_ok=True)
                return row
            previous=[dict(stage=p['row']['stage'],row=p['row']) for p in paid
                      if p['row'].get('proposal_id')==proposal['proposal_id'] and p['row']['status']!='infrastructure_failure']
            result=screen(proposal['candidate'],f['alpha'],specs,call,remaining,prior=previous)
            if result['status']=='infrastructure_failure':emit('retryable','infrastructure_failure');return
            if result['status']=='incomplete':
                emit('blocked' if phase=='pilot' and policy.incumbent is None else 'complete','pilot_budget' if phase=='pilot' else 'budget_exhausted');return
            if proposal['origin']=='native_anchor' and not result['qualified']:
                emit('blocked','expanded_native_gate_failed');return
            total=sum(p['row']['cost_s'] for p in paid if p['row'].get('proposal_id')==proposal['proposal_id'])
            item=dict(proposal=proposal,screen=result,observation_id='screen_'+proposal['proposal_id'],cost_s=total)
            policy.observe(proposal,result,observation_id=item['observation_id'],cost_s=total)
            decisions.append(item);save(out/'decisions.json',decisions);save(out/'policy.json',policy.receipt());saved.unlink()
            if phase=='pilot' and proposal['origin']=='native_anchor':
                emit('complete','native_256_pilot_complete');return
        emit('blocked' if phase=='pilot' and policy.incumbent is None else 'complete','pilot_budget' if phase=='pilot' else 'budget_exhausted')
    except ResourceWait as error:emit('waiting_resources',str(error))
    except Exception as error:emit('blocked',f'{type(error).__name__}: {error}');raise
    finally:
        done.set()
        if thread:thread.join(timeout=6)


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='action',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('--out',type=Path,required=True)
    prep.add_argument('--alpha',choices=('0.01','0.025'),required=True)
    for name in ('protocol','data','campaign'):prep.add_argument('--'+name,type=Path,required=True)
    execute=sub.add_parser('run');execute.add_argument('--out',type=Path,required=True);execute.add_argument('--phase',choices=('pilot','search'),required=True)
    args=vars(parser.parse_args());action=args.pop('action');out=args.pop('out')
    if action=='prepare':prepare(out,**args)
    else:run(out,**args)


if __name__=='__main__':main()
