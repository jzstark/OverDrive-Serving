"""Instantiate shared tools, query actual workers, select and confirm."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

from toolbox_registry import Tool, instantiate, selector_candidates
from planner_v1_core import select
from search_space_batch import ROOT, snapshot, save


def compare_rows(a, b):
    keys = ('tokens', 'pixels', 'rng_before', 'rng_after')
    return all(a[k] == b[k] for k in keys)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--prefix-kv', action='store_true')
    parser.add_argument('--request-video', action='store_true')
    args = parser.parse_args()
    assert not (args.prefix_kv and args.request_video)
    args.out = args.out.resolve(); args.spec = args.spec.resolve()
    args.out.mkdir(exist_ok=False, parents=True)
    source = snapshot(args.out/'source')
    tools = [Tool('preprocess_reuse','invariant_reuse',('on',),('pure_preprocess_prefix',)),
             Tool('feature_reuse','invariant_reuse',('on',),('eval_encoder_pure',),('preprocess_reuse',)),
             Tool('whole_processor_reuse','invariant_reuse',('on',),('processor_rng_free',))]
    facts = dict(pure_preprocess_prefix=True, eval_encoder_pure=True, processor_rng_free=False)
    if args.prefix_kv:
        tools=[tools[0],Tool('prefix_kv','prefix_reuse',('on',),('causal_eval_decoder',),
                            ('preprocess_reuse',),contract_target='numeric')]
        facts['causal_eval_decoder']=True
    if args.request_video:
        tools=[Tool('feature_reuse','invariant_reuse',('on',),('eval_encoder_pure',)),
               Tool('prefix_kv','prefix_reuse',('on',),('causal_eval_decoder',),contract_target='numeric')]
        facts.update(causal_eval_decoder=True, request_video_shared=True)
    rows, rejected = instantiate(tools, facts)
    save(args.out/'registry.json', dict(candidates=rows, rejected=rejected, facts=facts,
        fact_source='source inspection plus worker audit; manual adapter declarations, not Agent discovery'))
    by_key = {r['key']:r for r in rows}
    executed, history = {}, []
    spec = json.loads(args.spec.read_text())
    selected_ids = set(spec['sample_ids'][:3])
    python = '/home/stark/Tools/anaconda3/envs/safeauto/bin/python'
    def execute(key, suffix):
        out = args.out/suffix
        command = [python, str(source/'scripts/streaming/safeauto_toolbox_worker.py'),
            '--spec',str(args.spec),'--out',str(out),'--options',json.dumps(by_key[key]['options'])]
        if args.request_video:
            command.append('--request-video')
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
            TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
            LD_LIBRARY_PATH='/home/stark/Tools/anaconda3/lib')
        save(args.out/(suffix+'_command.json'), command)
        start = time.monotonic()
        with (args.out/(suffix+'.log')).open('w') as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=log, timeout=1200)
        history.append(dict(key=key, suffix=suffix, returncode=result.returncode, wall_s=time.monotonic()-start))
        save(args.out/'executions.json', history)
        if result.returncode:
            raise RuntimeError('worker failed: '+suffix)
        data = json.loads((out/'records.json').read_text())
        measures = [r for r in data if r['phase']=='measure']
        first = {r['sample_id']:r for r in measures if r['repeat']==0}
        assert all(compare_rows(first[r['sample_id']], r) for r in measures), 'repeat mismatch'
        if key != 'native' and 'native' in executed:
            ref = {(r['repeat'],r['sample_id']):r for r in executed['native']['rows']}
            exact=sum(compare_rows(ref[r['repeat'],r['sample_id']],r) for r in measures)
            history[-1]['native_exact_requests']=exact
            save(args.out/'executions.json',history)
            if by_key[key]['contract_target']=='exact':
                assert exact==len(measures), 'native mismatch'
        value = dict(rows=measures, rounds=[statistics.mean(r['wall_ms'] for r in measures
                if r['repeat']==i and r['sample_id'] in selected_ids) for i in (0,1)],
            wall_s=history[-1]['wall_s'], path=str(out))
        print('EXECUTED', key, suffix, value['rounds'], flush=True)
        return value
    def query(key, repeat):
        new = key not in executed
        if new:
            executed[key] = execute(key, 'query_'+str(len(executed)))
        return dict(value=executed[key]['rounds'][repeat], cost_s=executed[key]['wall_s'] if new else 0,
                    repeat=repeat, cached_measurement=not new)
    # Selection uses only the first three dev clips. Fourth clip never ranks candidates.
    selection = select(selector_candidates(rows), 'native', 2*len(rows), query, lambda c,s:None,
                       epsilon=100, seed=3010)
    save(args.out/'selection.json', selection)
    confirmation = execute(selection['selected'], 'selected_confirmation')
    native_confirmation = execute('native', 'native_confirmation')
    exact=sum(compare_rows(a,b) for a,b in zip(confirmation['rows'], native_confirmation['rows']))
    if by_key[selection['selected']]['contract_target']=='exact':
        assert exact==len(confirmation['rows'])
    save(args.out/'complete.json', dict(selected=selection['selected'],
        confirmation_rounds=confirmation['rounds'], native_confirmation_rounds=native_confirmation['rounds'],
        confirmation_speedup=statistics.mean(native_confirmation['rounds'])/statistics.mean(confirmation['rounds']),
        comparison_outputs=len(confirmation['rows']), holdout_sample=spec['sample_ids'][3],
        confirmation_exact_requests=exact,
        video_preparation_scope='request' if args.request_video else 'turn_legacy',
        total_wall_s=sum(r['wall_s'] for r in history),
        scope='three-turn VLM fixed-RAG subprogram; per-candidate exactness recorded; not full MLN/API service'))


if __name__=='__main__':
    main()
