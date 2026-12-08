"""Bounded source -> candidate -> external evaluation loop, shared across tasks.

Codex is the model transport. It returns controller actions; it never receives
reference outputs or evaluator write access. No workload-name dispatch here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

from agent_pilot_sandbox import run
from planner_v0_core import Candidate
from planner_v1_core import select


SCHEMA = dict(type='object', additionalProperties=False, required=['action','paths','code','reason','contract','parent'],
    properties=dict(action=dict(type='string',enum=['read','search','submit','finish']),
                    paths=dict(type='array',items=dict(type='string')),
                    code=dict(type='string'),reason=dict(type='string'),
                    contract=dict(type='string',enum=['exact','numeric']),
                    parent=dict(type='integer',minimum=-1)))


def source_query(source, manifest, action):
    """Bounded, line-numbered reads and literal search in the allowed source only."""
    text_suffixes={'.py','.md','.txt','.json','.jsonl','.yaml','.yml','.toml',
                   '.ini','.cfg','.sh','.h','.hpp','.c','.cpp','.cu','.js','.css','.html'}
    readable={name for name in manifest if Path(name).suffix.lower() in text_suffixes}
    if len(action['paths']) > 2:
        return {'error': 'at most two queries per turn'}
    result = {}
    for query in action['paths']:
        if action['action'] == 'search':
            if not query or len(query) > 160:
                result[query] = 'search must be a nonempty literal of at most 160 characters'
                continue
            matches = []
            for name in sorted(readable):
                for number, line in enumerate((source/name).read_text(errors='replace').splitlines(), 1):
                    if query in line:
                        matches.append('%s:%d: %s' % (name, number, line[:240]))
                        if len(matches) == 30:break
                if len(matches) == 30:break
            result[query] = matches
        else:
            parts = query.rsplit(':', 2)
            name, start, end = query, 1, 120
            if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
                name, start, end = parts[0], int(parts[1]), int(parts[2])
            if name not in manifest:
                result[query] = 'not in allowed source manifest'
                continue
            if name not in readable:
                result[query] = 'not a permitted text source file'
                continue
            if not 1 <= start <= end or end-start >= 120:
                result[query] = 'use path:start:end, at most 120 lines, one-based'
                continue
            lines = (source/name).read_text(errors='replace').splitlines()
            numbered = '\n'.join('%d: %s' % (i+1, lines[i]) for i in range(start-1, min(end,len(lines))))
            result[query] = dict(total_lines=len(lines), text=numbered[:8000],
                                 truncated=len(numbered)>8000)
    return result


def bounded_history(history, limit=48000):
    """Drop oldest retrieval bodies, never the task or latest candidate/feedback."""
    compact = [dict(item) for item in history]
    for item in compact[1:-2]:
        if len(json.dumps(compact)) <= limit:break
        if item['role'] == 'source':
            item['content'] = 'Older retrieval omitted; use search/read to retrieve again.'
        elif item['role'] == 'agent' and isinstance(item['content'],dict):
            item['content'] = dict(item['content'],code='[older candidate source omitted]')
    return compact


def save(path, value):
    Path(path).write_text(json.dumps(value,indent=2)+'\n')


def compare(reference, candidate):
    fields=reference['contract_fields']
    if not fields or any(not isinstance(k,str) for k in fields):
        raise ValueError('adapter must declare observable contract fields')
    expected={(r['repeat'],r['sample_id']):r for r in reference['records'] if r['repeat']>=0}
    actual={(r['repeat'],r['sample_id']):r for r in candidate['records'] if r['repeat']>=0}
    if (len(actual)!=len(expected) or actual.keys()!=expected.keys()
            or len(actual)!=sum(r['repeat']>=0 for r in candidate['records'])):
        return dict(exact=False,reason='request set mismatch',mean_ms=None)
    first=None
    for key,a in actual.items():
        for field in fields:
            if field not in a:
                return dict(exact=False,reason='missing observable: '+field,mean_ms=None)
            if a[field]!=expected[key][field] and first is None:
                first=dict(request=list(key),field=field,expected=expected[key][field],actual=a[field])
    return dict(exact=first is None,first_difference=first,
                mean_ms=statistics.mean(r['wall_ms'] for r in actual.values()),
                rounds=[statistics.mean(r['wall_ms'] for (rep,_),r in actual.items() if rep==i)
                        for i in sorted({key[0] for key in actual})],
                baseline_ms=statistics.mean(r['wall_ms'] for r in expected.values()))


def model_call(prompt, out, source, model, timeout, schema=None):
    out.mkdir()
    (out/'state').mkdir()
    (out/'state/auth.json').touch()
    save(out/'schema.json',SCHEMA if schema is None else schema)
    (out/'prompt.txt').write_text(prompt)
    node=Path.home()/'.nvm/versions/node/v22.12.0'
    mounts=[(node,str(node),False),(Path.home()/'.codex/auth.json','/state/auth.json',False),
            (out/'schema.json','/schema.json',False),(out/'prompt.txt','/prompt.txt',False),
            (source,'/work',False)]
    # State contains no previous conversations, user instructions, or skills.
    mounts.insert(1,(out/'state','/state',True))
    argv=['/bin/sh','-c','exec "$@" < /prompt.txt','model',str(node/'bin/codex'),'exec',
        '--ignore-user-config','--ignore-rules','--ephemeral','--skip-git-repo-check',
        '--sandbox','read-only','--model',model,'-c','model_reasoning_effort="high"',
        '-c','web_search="disabled"','--disable','shell_tool','--disable','apps',
        '--disable','skill_search','--disable','view_image','--output-schema','/schema.json','--json','-']
    result=run(argv,log=out/'events.jsonl',timeout=timeout,mounts=mounts,cwd='/work',network=True,
        env=dict(PATH=str(node/'bin')+':/usr/bin:/bin',HOME='/tmp',CODEX_HOME='/state',TERM='dumb'))
    events=[]
    for line in (out/'events.jsonl').read_text().splitlines():
        try:events.append(json.loads(line))
        except json.JSONDecodeError:pass
    messages=[e['item']['text'] for e in events if e.get('type')=='item.completed'
              and e.get('item',{}).get('type')=='agent_message']
    usage=[e.get('usage',{}) for e in events if e.get('type')=='turn.completed']
    result.update(usage=usage,tokens=sum(u.get('input_tokens',0)+u.get('output_tokens',0) for u in usage))
    save(out/'execution.json',result)
    if result['returncode'] or not messages or not usage:
        raise RuntimeError('model transport failed; retain events and stop')
    return json.loads(messages[-1]),result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--task',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=['ordinary','overdrive'],required=True)
    p.add_argument('--feedback',choices=['plain','structured'],
                   help='Explicit override for matched feedback-only ablation')
    p.add_argument('--model',default='gpt-6-astra')
    a=p.parse_args();task=json.loads(a.task.read_text());out=a.out.resolve();out.mkdir()
    feedback_style=a.feedback or ('plain' if a.mode=='ordinary' else 'structured')
    source=Path(task['source']).resolve();reference=json.loads(Path(task['reference']).read_text())
    source_hashes={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in source.rglob('*') if p.is_file()}
    save(out/'launch.json',dict(mode=a.mode,model=a.model,reasoning_effort='high',task=task,sources=source_hashes,
        controller_version=2,feedback_style=feedback_style,
        limits=dict(wall_s=3600,gpu_queries=4,total_tokens=100000,token_limit_kind='post-call soft',
                    max_model_calls=12,read_reserve_tokens=30000,read_reserve_turns=2)))
    context='''You optimize an inference program through a bounded external controller.
Return ONE JSON action per turn. read: up to 2 relative source paths, optionally
path:start:end (one-based, at most 120 lines and 8000 characters per page).
search: put up to 2 literal strings in paths; returns at most 30 numbered matches.
submit: return the COMPLETE replacement program.py in code. finish: stop.
Keep setup(context) and run(context, request) interfaces. Preserve all questions,
weights, generation settings, outputs, RNG and persistent state for exact candidates.
Numerical candidates may be timed but receive no quality qualification here.
You may use standard optimizations, reuse, backend tools or new program rewrites.
No network, host data, prior project findings or evaluator access is provided.
Use only supplied files and feedback. Do not invoke built-in tools; the controller
performs reads and evaluations. Explain the change and prerequisites in reason.
Budget: 4 evaluated candidates, 60 minutes, 100k aggregate input+output tokens.
Usage is reported after calls, so the token limit is soft; any overrun is recorded.
Both groups receive the same remaining budget. Last 2 calls or last 30k tokens
are reserved for submit/finish; retrieval is disabled then. Submit a useful bounded
candidate before exhausting the budget. You need not explore every expensive stage.
Set parent=-1 for a new candidate, or its prior integer candidate ID for repair.
At most 2 repairs of the same candidate. You may finish early if no useful change.
'''
    if a.mode=='overdrive':
        context+='''OverDrive controller: use the complete service profile, including CPU,
to prioritize removable work, not just the stage with the highest absolute cost.
For each change name its repeated level (run/request/token), dependencies, RNG/state
effects, and work removed. Use the structured first-difference feedback to revise
only affected assumptions. Keep exact and numeric candidates separate.
'''
        context+='Measured phase order: '+json.dumps(task['phase_costs'])+'\n'
    else:
        context+='Native profiling log: '+json.dumps(task['phase_costs'])+'\n'
    if a.feedback is not None:
        context=context.replace('Use the structured first-difference feedback','Use the external evaluator feedback')
    history=[dict(role='task',content=context+'\nSource files:\n'+'\n'.join(sorted(source_hashes))+
        '\nDeployment program.py:\n'+(source/'program.py').read_text())]
    if task.get('initial_feedback'):
        history.append(dict(role='task',content='The supplied program.py is a failed candidate. '
            'Repair it against the unchanged deployment reference described by the contract. '
            'You may retain improvements only when external evaluation validates them.'))
        feedback=json.loads(Path(task['initial_feedback']).read_text())
        if feedback_style=='plain' and feedback.get('first_difference') is not None:
            feedback=dict(feedback,first_difference='output/state comparison failed; candidate not exact')
        history.append(dict(role='tool',content=feedback))
    started=time.monotonic();tokens=queries=0;results=[];roots=[]
    for turn in range(12):
        remaining=3600-(time.monotonic()-started)
        if remaining<=0 or tokens>=100000 or queries>=4:break
        request=bounded_history(history)
        submit_only=turn>=10 or tokens>=70000
        request.append(dict(role='controller',content=dict(remaining_gpu_queries=4-queries,
            remaining_tokens=100000-tokens,remaining_calls=12-turn,remaining_wall_s=remaining,
            allowed_actions=['submit','finish'] if submit_only else ['search','read','submit','finish'])))
        action,cost=model_call(json.dumps(request),out/('turn_%02d'%turn),source,a.model,min(remaining,600))
        tokens+=cost['tokens'];save(out/'progress.json',dict(turn=turn,tokens=tokens,queries=queries,results=results))
        history.append(dict(role='agent',content=action))
        if action['action']=='finish':break
        if action['action'] in ('read','search'):
            contents=({'error':'submission reserve: submit or finish; no further retrieval'} if submit_only
                      else source_query(source,source_hashes,action))
            history.append(dict(role='source',content=contents));continue
        if action['action']!='submit':raise ValueError('unknown action')
        parent=action['parent']
        if parent < -1 or parent>=queries:raise ValueError('invalid repair parent')
        root=queries if parent==-1 else roots[parent]
        if roots.count(root)>=3:
            history.append(dict(role='tool',content='repair limit reached; finish or submit a new candidate'))
            continue
        roots.append(root)
        directory=out/('candidate_%d'%queries);directory.mkdir()
        (directory/'program.py').write_text(action['code']);save(directory/'declaration.json',action)
        queries+=1
        try:
            compile(action['code'],'program.py','exec')
            cfg=dict(task['evaluation']);argv=cfg.pop('command');timeout=cfg.pop('timeout')
            evaluation=directory/'evaluation';evaluation.mkdir()
            cfg['mounts']=[[str(source),'/work',False],[str(directory/'program.py'),'/work/program.py',False]]+cfg['mounts']+[[str(evaluation),'/out',True]]
            result=run(argv,log=evaluation/'worker.log',timeout=min(timeout,max(1,3600-(time.monotonic()-started))),**cfg)
            save(evaluation/'execution.json',result)
            if result['returncode']:
                feedback=dict(exact=False,reason=(evaluation/'worker.log').read_text()[-6000:])
            else:
                feedback=compare(reference,json.loads((evaluation/'records.json').read_text()))
        except SyntaxError as error:
            feedback=dict(exact=False,reason=str(error))
        save(directory/'feedback.json',feedback)
        results.append(dict(candidate=str(directory),declared_contract=action['contract'],**feedback))
        if feedback_style=='plain' and feedback.get('first_difference') is not None:
            feedback=dict(feedback,first_difference='output/state comparison failed; candidate not exact')
        history.append(dict(role='tool',content=feedback))
        save(out/'progress.json',dict(turn=turn,tokens=tokens,queries=queries,results=results))
    eligible=[r for r in results if r.get('exact') and r['declared_contract']=='exact']
    # Reuse the shared selector on the already-paid observations. No new GPU query.
    native=statistics.mean(r['wall_ms'] for r in reference['records'] if r['repeat']>=0)
    native_rounds=[statistics.mean(r['wall_ms'] for r in reference['records'] if r['repeat']==i) for i in (0,1)]
    measured=[dict(candidate='native',mean_ms=native,rounds=native_rounds)]+eligible
    by_key={r['candidate']:r for r in measured}
    candidates=[Candidate(r['candidate'],(i,),r['candidate'],i==0) for i,r in enumerate(measured)]
    choice=select(candidates,'native',2*len(candidates),
        lambda key,repeat:dict(value=by_key[key]['rounds'][repeat],cost_s=0,repeat=repeat,cached_measurement=True),
        lambda c,s:None,epsilon=.02*native,seed=1101)
    save(out/'selection.json',choice)
    selected=by_key[choice['selected']]
    save(out/'complete.json',dict(tokens=tokens,queries=queries,wall_s=time.monotonic()-started,
                                results=results,selected=selected,formal_evaluation=False))


if __name__=='__main__':main()
