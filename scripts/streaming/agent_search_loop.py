"""Budgeted search structures over complete programs; the reference never moves."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import statistics
import time

from agent_pilot_loop import SCHEMA,compare,model_call,save,source_query
from agent_pilot_sandbox import run
from planner_v0_core import Candidate
from planner_v1_core import select


ACTION_SCHEMA=copy.deepcopy(SCHEMA)
ACTION_SCHEMA['properties']['action']['enum'].append('tool')


def tool_program(base, binding, parameters):
    unknown=set(parameters)-set(binding['defaults'])
    if unknown:raise ValueError('unknown tool parameters: '+str(sorted(unknown)))
    params=dict(binding['defaults'],**parameters)
    # Binding code is adapter supplied and identical in all experiment arms.
    body='\n'.join('    '+line for line in binding['install'].splitlines())
    name='_od_parent_setup_'+hashlib.sha256(base.encode()).hexdigest()[:12]
    return base+'\n\n'+name+' = setup\ndef setup(context):\n    '+name+'(context)\n    params = '+repr(params)+'\n'+body+'\n'


def compact_context(task_text, active, profile, history, remaining):
    # No repeated full transcript: keep recent retrieval and one proposal/result.
    sources=[x for x in history if x['role']=='source'][-2:]
    proposals=[x for x in history if x['role']=='proposal'][-1:]
    feedback=[x for x in history if x['role']=='feedback'][-2:]
    return json.dumps(dict(task=task_text,active_program=active,phase_costs=profile,
                          retrieval=sources,proposal=proposals,feedback=feedback,budget=remaining))


def evaluate(task, source, program, directory, remaining):
    directory.mkdir()
    cfg=copy.deepcopy(task['evaluation']);argv=cfg.pop('command');timeout=cfg.pop('timeout')
    cfg['mounts']=[[str(source),'/work',False],[str(program),'/work/program.py',False]]+cfg['mounts']+[[str(directory),'/out',True]]
    execution=run(argv,log=directory/'worker.log',timeout=min(timeout,max(1,remaining)),**cfg)
    save(directory/'execution.json',execution)
    if execution['returncode']:
        return None,execution,dict(exact=False,reason=(directory/'worker.log').read_text()[-4000:])
    data=json.loads((directory/'records.json').read_text())
    return data,execution,None


def select_paid(reference, results):
    native_rows=[r for r in reference['records'] if r['repeat']>=0]
    native=statistics.mean(r['wall_ms'] for r in native_rows)
    rounds=[statistics.mean(r['wall_ms'] for r in native_rows if r['repeat']==i) for i in (0,1)]
    measured=[dict(candidate='native',mean_ms=native,rounds=rounds)]+[
        r for r in results if r.get('exact') and r['declared_contract']=='exact']
    by_key={r['candidate']:r for r in measured}
    candidates=[Candidate(r['candidate'],(i,),r['candidate'],i==0) for i,r in enumerate(measured)]
    choice=select(candidates,'native',2*len(candidates),
        lambda key,repeat:dict(value=by_key[key]['rounds'][repeat],cost_s=0,repeat=repeat,cached_measurement=True),
        lambda c,s:None,epsilon=.02*native,seed=1103)
    return choice,by_key[choice['selected']]


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--strategy',choices=['ordinary','restarts','stacked'],required=True)
    p.add_argument('--model',default='gpt-6-astra');a=p.parse_args()
    task=json.loads(a.task.read_text());out=a.out.resolve();out.mkdir()
    source=Path(task['source']).resolve();reference=json.loads(Path(task['reference']).read_text())
    native=(source/'program.py').read_text()
    manifest={str(f.relative_to(source)):hashlib.sha256(f.read_bytes()).hexdigest()
              for f in source.rglob('*') if f.is_file()}
    limits=task['search_limits'];bindings=task.get('tool_actions',{})
    branches=2 if a.strategy=='restarts' else 1
    assert limits['calls']%branches==0 and limits['queries']%branches==0
    save(out/'launch.json',dict(strategy=a.strategy,controller_version=3,task=task,sources=manifest,
        model=a.model,reasoning_effort='high',limits=limits,
        token_limit_kind='observed usage, post-call stop; not an API-enforced aggregate cap'))
    prompt='''Optimize this complete inference program. Return one JSON action.
read/search: use paths for up to two files (path:start:end, <=120 lines) or literals.
submit: code is a COMPLETE program.py with setup(context) and run(context,request).
tool: paths=[tool_id], code is a JSON object of parameters; controller applies the
adapter binding to active_program, then evaluates the COMPLETE resulting program.
finish: end this branch. parent is an earlier global candidate id, or -1.
Both tools and arbitrary source rewrites are allowed. Preserve deployment outputs,
input processing, state and RNG for exact candidates. Numeric candidates may be
measured, but cannot become a qualified delivery without separate certification.
The original deployment reference remains fixed for every comparison. Do not read
hidden evaluation files or invoke built-in tools. Use controller actions only.
Profile measurements are separate from warmed request timing. Each evaluation and
profile is charged to the common budget. Reserve the last calls for submission.
'''
    # A full source listing would repeat hundreds of paths in every model call.
    roots={}
    for name in manifest:
        part=name.split('/')[0];roots[part]=roots.get(part,0)+1
    prompt+='\nSource roots (file counts):\n'+json.dumps(roots)
    prompt+='\nUse literal search to find implementation paths, then bounded reads.'
    prompt+='\nAvailable tool bindings:\n'+json.dumps(bindings)
    if task.get('experiment_note'):prompt+='\n'+task['experiment_note']
    if a.strategy=='stacked':
        prompt+='\nFaster candidates passing their development checks become exploration parents; optimize the new bottleneck next. Numeric parents remain pending quality qualification. Failed proposals leave active_program unchanged.'
    started=time.monotonic();results=[];tokens=calls=queries=0;promotions=[]
    native_ms=statistics.mean(r['wall_ms'] for r in reference['records'] if r['repeat']>=0)
    for branch in range(branches):
        active=native;active_id=-1;active_contract='exact';active_ms=native_ms;profile=task['phase_costs'];history=[]
        branch_queries=0;branch_tokens=0
        for turn in range(limits['calls']//branches):
            remaining=limits['wall_s']-(time.monotonic()-started)
            if remaining<=0 or tokens>=limits['tokens'] or branch_tokens>=limits['tokens']//branches:break
            if branch_queries>=limits['queries']//branches:break
            left=limits['calls']//branches-turn
            submit_only=left<=2 or branch_tokens>=.7*(limits['tokens']//branches)
            budget=dict(calls_left=left,queries_left=limits['queries']//branches-branch_queries,
                observed_tokens_left=min(limits['tokens']-tokens,limits['tokens']//branches-branch_tokens),
                wall_s_left=remaining,token_cap='post-call soft',active_candidate=active_id,
                allowed_actions=['submit','tool','finish'] if submit_only else ['read','search','submit','tool','finish'])
            request=compact_context(prompt,active,profile,history,budget)
            directory=out/('call_%02d'%calls)
            action,cost=model_call(request,directory,source,a.model,min(remaining,600),schema=ACTION_SCHEMA)
            calls+=1;tokens+=cost['tokens'];branch_tokens+=cost['tokens']
            save(out/'progress.json',dict(calls=calls,tokens=tokens,queries=queries,results=results,promotions=promotions))
            if action['action']=='finish':break
            if action['action'] in ('read','search'):
                value={'error':'submission reserve: submit, tool or finish'} if submit_only else source_query(source,manifest,action)
                history.append(dict(role='source',content=value));continue
            if action['action'] not in ('submit','tool'):raise ValueError('invalid action')
            target=out/('candidate_%d'%queries);target.mkdir()
            declared=action['contract'];code=action['code']
            if action['action']=='tool':
                try:
                    if len(action['paths'])!=1:raise ValueError('one tool ID required')
                    binding=bindings[action['paths'][0]];parameters=json.loads(code)
                    if not isinstance(parameters,dict):raise ValueError('tool parameters must be an object')
                    code=tool_program(active,binding,parameters)
                    declared='numeric' if 'numeric' in (binding['contract'],active_contract) else 'exact'
                except (ValueError,KeyError) as error:
                    target.rmdir()
                    history.append(dict(role='feedback',content=dict(error=str(error))));continue
            (target/'program.py').write_text(code);save(target/'declaration.json',dict(action=action,
                active_parent=active_id,branch=branch,declared_contract=declared))
            cid=queries;queries+=1;branch_queries+=1
            try:
                compile(code,'program.py','exec')
                if time.monotonic()-started>=limits['wall_s']:raise SyntaxError('wall budget exhausted before evaluation')
                data,execution,error=evaluate(task,source,target/'program.py',target/'evaluation',
                                              limits['wall_s']-(time.monotonic()-started))
                feedback=error or compare(reference,data)
                if data is not None:
                    feedback['phase_costs']=data.get('phase_costs',{})
                    protected=dict(reference,contract_fields=task['protected_fields'])
                    feedback['protected_exact']=compare(protected,data)['exact']
            except SyntaxError as error:
                feedback=dict(exact=False,reason=str(error));execution=dict(wall_s=0,returncode=None)
            save(target/'feedback.json',feedback)
            row=dict(candidate=str(target),candidate_id=cid,branch=branch,declared_contract=declared,
                cumulative_tokens=tokens,cumulative_wall_s=time.monotonic()-started,
                evaluation_wall_s=execution['wall_s'],**feedback)
            results.append(row)
            admissible=(feedback.get('exact') if declared=='exact' else feedback.get('protected_exact',False))
            if (a.strategy=='stacked' and admissible
                    and feedback['mean_ms']<active_ms*.98):
                active=code;active_id=cid;active_contract=declared;active_ms=feedback['mean_ms'];profile=feedback.get('phase_costs') or profile
                promotions.append(dict(candidate_id=cid,mean_ms=active_ms,phase_costs=profile,
                    qualification='development_exact' if declared=='exact' else 'numeric_pending_quality'))
            public=copy.deepcopy(feedback)
            if public.get('first_difference'):
                diff=public['first_difference']
                # Keep a bounded structural counterexample, not a whole trajectory ledger.
                for key in ('expected','actual'):diff[key]=str(diff[key])[:1200]
            history.append(dict(role='proposal',content=dict(id=cid,code=code)))
            history.append(dict(role='feedback',content=public))
            save(out/'progress.json',dict(calls=calls,tokens=tokens,queries=queries,results=results,promotions=promotions))
    choice,selected=select_paid(reference,results);save(out/'selection.json',choice)
    save(out/'complete.json',dict(strategy=a.strategy,tokens=tokens,calls=calls,queries=queries,
        wall_s=time.monotonic()-started,results=results,promotions=promotions,selected=selected,
        token_overrun=max(0,tokens-limits['tokens']),formal_evaluation=False))


if __name__=='__main__':main()
