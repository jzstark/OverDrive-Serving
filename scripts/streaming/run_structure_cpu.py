"""CPU-only P0 report and hidden-table P1 benchmark; never imports model workers."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
import time

from frame_program import analyze,instantiate,influence
from structure_search import search,decomposition
from interaction_replay import catalog,score,smac_search
from interaction_search import search as joint
from planner_v0_core import search as greedy

ROOT=Path(__file__).resolve().parents[2]
DESCRIPTIONS=ROOT/'scripts/streaming/program_descriptions'
METHODS=['structure','no_structure','no_correction','joint_no_repeat','coordinate_forward','coordinate_reverse','random','fixed','smac']


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


class HiddenOracle:
    def __init__(self,table,block):
        self._rows={r['candidate']:r for r in table['rows'] if r['block']==block}
        self.base=self._rows[table['catalog']['reference']]['loss']
        self.trace=[];self._seen=set()
    def __call__(self,key,repeat):
        if repeat or key in self._seen:raise ValueError('no independent training repeats in this table')
        row=self._rows[key]
        if row['loss'] is None:raise ValueError('missing measurement must not be imputed')
        result=dict(loss=row['loss'],qualified=bool(row['bounded']),cost_s=row['cost_s'],block=row['block'],status=row['status'])
        self.trace.append(dict(key=key,repeat=0,**result));self._seen.add(key)
        return result


def policy(table,groups,block,method,seed,budget,out):
    oracle=HiddenOracle(table,block);cs=catalog(table);ref=table['catalog']['reference'];extra={}
    start=time.monotonic()
    if method in ('structure','no_structure','no_correction'):
        effective=[list(range(len(cs[0].values)))] if method=='no_structure' else groups
        extra=search(cs,ref,budget,oracle,effective,seed,correct=method!='no_correction')
    elif method=='joint_no_repeat':
        extra=joint(cs,ref,budget,oracle,seed=seed,adaptive_repeat=False)
    elif method=='smac':extra=smac_search(table,oracle,budget,seed,out)
    elif method=='fixed':
        oracle(ref,0);target=tuple(v[-1] for v in table['catalog']['axes'].values())
        c=min(cs,key=lambda c:sum(a!=b for a,b in zip(c.values,target)))
        if c.key!=ref and budget>1:oracle(c.key,0)
    else:
        def q(k):
            r=oracle(k,0);return r['loss'] if r['qualified'] else float('inf')
        greedy(cs,ref,[[i] for i in range(len(cs[0].values))],budget,q,method,seed)
    curve=score(table,oracle.trace,'bounded',block)
    if any(p['held_block_used_for_repeats'] for p in curve):raise AssertionError('scoring leakage')
    # Invalid delivery has no finite development score; keep JSON strict.
    for p in curve:
        if p['selected'] is None:p['selected_development_score']=None
    return dict(method=method,seed=seed,block=block,trace=oracle.trace,curve=curve,
                events=extra.get('events',[]),initial_groups=extra.get('initial_groups',groups),
                final_groups=extra.get('final_groups',groups),controller_s=time.monotonic()-start)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',type=int,default=10);p.add_argument('--methods',default=','.join(METHODS));a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    sources={};programs={};scope_report={}
    for path in sorted(DESCRIPTIONS.glob('*.json')):
        program=json.loads(path.read_text());programs[program['name']]=program
        sources[str(path.relative_to(ROOT))]=sha(path)
        for s in program['stages']:
            source=ROOT/s['source'];sources[s['source']]=sha(source)
        scope_report[program['name']]=dict(analysis=analyze(program),catalog=instantiate(program),influence=influence(program))
    save(a.out/'scope_derivations.json',scope_report)
    tables={}
    for name in ('safeauto','minddrive','impromptu'):
        path=ROOT/f'runs/streaming/interaction_20261103/{name}_table.json'
        tables[name]=json.loads(path.read_text());sources[str(path.relative_to(ROOT))]=sha(path)
        assert instantiate(programs[name])['candidates']==tables[name]['catalog']['candidates']
    for name in ('frame_program.py','structure_search.py','run_structure_cpu.py','interaction_replay.py','interaction_search.py','planner_v0_core.py'):
        path=Path(__file__).with_name(name);sources[str(path.relative_to(ROOT))]=sha(path)
    protocol=ROOT/'findings/streaming/structure_search_protocol_20261109.md';sources[str(protocol.relative_to(ROOT))]=sha(protocol)
    freeze=dict(source_sha256=sources,methods=a.methods.split(','),seeds=a.seeds,budget=20,
                groups={n:decomposition(programs[n]) for n in tables},gpu_calls=0,agent_calls=0,
                held_block_policy='never queried; repeats disabled equally for all methods')
    save(a.out/'freeze.json',freeze)
    results=[];started=time.monotonic()
    for name,table in tables.items():
        groups=freeze['groups'][name]['groups']
        for block in (0,1):
            for seed in range(a.seeds):
                for method in a.methods.split(','):
                    if time.monotonic()-started>1200:raise RuntimeError('CPU budget exhausted')
                    result=dict(problem=name,**policy(table,groups,block,method,seed,20,a.out/f'smac_{name}_{block}_{seed}'))
                    results.append(result)
                    save(a.out/'progress.json',dict(completed=len(results),last=[name,block,seed,method]))
        with gzip.open(a.out/'traces.json.gz','wt') as f:json.dump(results,f,allow_nan=False)
        print('COMPLETED',name,len(results),flush=True)
    summary=[]
    for name in tables:
        for method in a.methods.split(','):
            rows=[r for r in results if r['problem']==name and r['method']==method]
            hit=[];last=[]
            for r in rows:
                near=next((p for p in r['curve'] if p['held_regret'] is not None and p['held_regret']<=.02),None)
                hit.append(near['cost_s'] if near else float('inf'))
                last.append(r['curve'][-1]['held_regret'])
            med=median(hit)
            summary.append(dict(problem=name,method=method,runs=len(rows),successes=sum(x<float('inf') for x in hit),
                median_cost_to_2pct_s=med if med<float('inf') else None,
                median_final_regret=median(x for x in last if x is not None) if any(x is not None for x in last) else None,
                invalid_final=sum(x is None for x in last),median_queries=median(len(r['trace']) for r in rows),
                merge_events=sum(e['kind']=='merge_and_reopen' for r in rows for e in r['events'])))
    save(a.out/'summary.json',dict(rows=summary,cpu_wall_s=time.monotonic()-started,gpu_calls=0,
                                 replay_count=len(results),source_sha256=sources))
    print(json.dumps(dict(replays=len(results),cpu_wall_s=time.monotonic()-started)))

if __name__=='__main__':main()
