"""Historical service coupling and cross-period reuse; CPU only."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean,median
import time
import numpy as np
from frame_program import influence
from structure_search import decomposition
from structure_service_model import coverage,phase_stream,latest_stream
from run_structure_cpu import ROOT,policy,sha,save

RULES=['ordinary','fixed','every4','planned','ingest_first']
CADENCES=dict(zip(RULES,[1,2,4,16,None]))


def key_md(r):return f"t{r['camera_threads']}_w{r['workers']}_c{int(r['compile'])}_{r['policy']}"


def table(rows,axes,ref):
    from itertools import product
    candidates=[]
    for r in rows:
        if r['block']==0:candidates.append(dict(key=r['candidate'],values=r['values'],options=dict(zip(axes,r['values']))))
    legal={tuple(c['values']) for c in candidates}
    rejected=[dict(options=dict(zip(axes,v))) for v in product(*axes.values()) if v not in legal]
    return dict(catalog=dict(axes=axes,candidates=candidates,reference=ref,rejected=rejected),rows=rows)


def service_score(t,result):
    held={r['candidate']:r['loss'] for r in t['rows'] if r['block']==1-result['block']}
    best=min(held.values())
    for p in result['curve']:
        p['held_regret_pp']=held[p['selected']]-best
        p.pop('held_regret',None)
    return result


def md_cost(r):
    c=r['costs'];image=c['selected_image_ms']['mean'];state=c['selected_state_ms']['mean']
    return dict(P=c['all_image_ms']['mean'],S=c['all_state_ms']['mean'],
                W=c['work_ms']['mean']-image-state)


def phase_cost(d,fallback_a):
    plain=[r['service_ns']/1e6 for r in d['rows'] if not r['generated']]
    generated=[r['service_ns']/1e6 for r in d['rows'] if r['generated']]
    a=mean(plain) if plain else fallback_a
    return dict(P=mean(r['prepare_ns']/1e6 for r in d['rows']),A=a,
                G=max(0,mean(generated)-a) if generated else 0.)


def transfer(keys,source_costs,source_cov,target_train,target_held,simulate,budget,max_queries):
    """The target oracle returns only the requested row and stage measurements."""
    predicted={k:simulate(k,c,budget) for k,c in source_costs.items()}
    initial=dict(predicted);seen={};ratios={};trace=[];best_held=max(r['coverage'] for r in target_held.values())
    for step in range(min(max_queries,len(keys))):
        key=max((k for k in keys if k not in seen),key=lambda k:predicted[k])
        row=target_train(key);seen[key]=row
        for stage,value in row['costs'].items():
            old=source_costs[key][stage]
            if old>0:ratios.setdefault(stage,[]).append(value/old)
        selected=max(seen,key=lambda k:seen[k]['coverage'])
        trace.append(dict(query=key,selected=selected,predicted_before=predicted[key],actual=row['coverage'],
                          held_regret_pp=100*(best_held-target_held[selected]['coverage']),
                          target_queries=len(seen),source_queries=len(keys)))
        for k in keys:
            if k not in seen:
                costs={s:v*median(ratios.get(s,[1])) for s,v in source_costs[k].items()}
                predicted[k]=simulate(k,costs,budget)
    direct=max(keys,key=lambda k:source_cov[k])
    return dict(initial_predictions=initial,trace=trace,direct=dict(selected=direct,target_queries=1,
                source_queries=len(keys),held_regret_pp=100*(best_held-target_held[direct]['coverage'])))


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,default=10);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);started=time.monotonic();sources={}
    def read(path,expected=None):
        path=ROOT/path;digest=sha(path)
        if expected:assert digest==expected,str(path)
        sources[str(path.relative_to(ROOT))]=digest
        return json.loads(path.read_text())
    md=read('findings/streaming/minddrive_period_matrix_20261027.json')
    for r in md['records']:
        raw=read(r['trace'],r['trace_sha256']);epoch=raw['epoch_ns']/1e6
        pubs=[((v['source_ns']/1e6)-epoch,(v['delivery']/1e6)-epoch) for v in raw['rows']]
        for b in (400,500):assert abs(coverage(pubs,10000,b,2000)-r['steady'][str(b)]['coverage'])<1e-8
    audit=read('findings/streaming/continuous_service_audit_20261105.json')
    phase={}
    for restart in range(3):
        for hz,stride in ((5,2),(10,1)):
            for rule in RULES:
                path=f'runs/streaming/continuous_service_20261105/paired/stream{restart}/{stride}_{rule}.json'
                d=read(path,audit['sources'][path]);phase[restart,hz,rule]=d
                pubs=[(r['source_ns']/1e6,r['publish_ns']/1e6) for r in d['rows'] if r['generated']]
                for b in (400,500,1000,2000):
                    assert abs(coverage(pubs,d['summary']['observation_ms'],b,1000)-d['summary']['budgets'][str(b)]['after_1s'])<1e-10
    tasks={}
    for period in (50,100):
        for budget in (400,500):
            rows=[]
            for r in md['records']:
                if r['period_ms']!=period:continue
                rows.append(dict(candidate=key_md(r),block=r['process'],values=[r['camera_threads'],r['workers'],int(r['compile']),r['policy']],
                                 loss=100*(1-r['steady'][str(budget)]['coverage']),bounded=True,status='ok',cost_s=1.))
            axes=dict(camera=[6,3],workers=[1,2],compile=[0,1],policy=['arrival','ready'])
            tasks[f'minddrive_T{period}_B{budget}']=(table(rows,axes,'t6_w1_c0_arrival'),[[0,1,3],[2]])
    for hz,budgets in ((5,[400,500]),(10,[1000])):
        for budget in budgets:
            for start in range(3):
                rows=[]
                for block,restart in enumerate((start,(start+1)%3)):
                    for rule in RULES:
                        d=phase[restart,hz,rule]
                        rows.append(dict(candidate=rule,values=[rule],block=block,loss=100*(1-d['summary']['budgets'][str(budget)]['after_1s']),bounded=True,status='ok',cost_s=1.))
                tasks[f'alpamayo_H{hz}_B{budget}_start{start}']=(table(rows,dict(rule=RULES),'ordinary'),[[0]])
    methods=['structure','no_correction','joint_no_repeat','coordinate_forward','coordinate_reverse','random','fixed','smac']
    source_files=['run_structure_service_cpu.py','structure_service_model.py','structure_search.py','run_structure_cpu.py','minddrive_period_runtime.py']
    for f in source_files:
        path=Path(__file__).with_name(f);sources[str(path.relative_to(ROOT))]=sha(path)
    protocol=ROOT/'findings/streaming/structure_search_protocol_20261109.md';sources[str(protocol.relative_to(ROOT))]=sha(protocol)
    save(a.out/'freeze.json',dict(source_sha256=sources,methods=methods,seeds=a.seeds,
         tasks=list(tasks),cost_unit='flow query; no per-query build cost available',gpu_calls=0))
    results=[]
    for name,(t,groups) in tasks.items():
        blocks=(0,1) if name.startswith('minddrive') else (0,)
        for block in blocks:
            for seed in range(a.seeds):
                for method in methods:
                    if time.monotonic()-started>1200:raise RuntimeError('CPU budget exhausted')
                    r=policy(t,groups,block,method,seed,min(20,len(t['catalog']['candidates'])),a.out/f'smac_{name}_{block}_{seed}')
                    results.append(dict(problem=name,**service_score(t,r)))
                    save(a.out/'progress.json',dict(completed=len(results),last=[name,block,seed,method]))
        print('DONE',name,len(results),flush=True)
    with gzip.open(a.out/'traces.json.gz','wt') as f:json.dump(results,f,allow_nan=False)
    transfers=[]
    for start in range(3):
        source={rule:phase[start,5,rule] for rule in RULES};train={rule:phase[start,10,rule] for rule in RULES};held={rule:phase[(start+1)%3,10,rule] for rule in RULES}
        fallback=lambda rows:mean(r['service_ns']/1e6 for d in rows.values() for r in d['rows'] if not r['generated'])
        src_cost={k:phase_cost(d,fallback(source)) for k,d in source.items()}
        for budget in (400,500,1000,2000):
            # Target frame count is stream metadata, not an observed service time.
            count=train['ordinary']['summary']['inputs']
            def sim(k,c,b):
                rows=phase_stream(100,count,c['P'],c['A'],c['G'],CADENCES[k])
                return coverage([(r['source_ms'],r['publish_ms']) for r in rows if r['generated']],count*100,b,1000)
            def query(k):
                d=train[k];plain=[r['service_ns']/1e6 for r in d['rows'] if not r['generated']]
                c=phase_cost(d,mean(plain) if plain else src_cost[k]['A'])
                # A is unidentified from an all-generated trace; update only its measured total via G.
                if not plain:c.pop('A')
                return dict(coverage=d['summary']['budgets'][str(budget)]['after_1s'],costs=c)
            output=transfer(RULES,src_cost,{k:d['summary']['budgets'][str(budget)]['after_1s'] for k,d in source.items()},query,
                     {k:dict(coverage=d['summary']['budgets'][str(budget)]['after_1s']) for k,d in held.items()},sim,budget,5)
            transfers.append(dict(model='alpamayo',start=start,budget=budget,**output))
    for start in (0,1):
        source={key_md(r):r for r in md['records'] if r['period_ms']==100 and r['process']==start}
        train={key_md(r):r for r in md['records'] if r['period_ms']==50 and r['process']==start}
        held={key_md(r):r for r in md['records'] if r['period_ms']==50 and r['process']==1-start}
        for budget in (400,500):
            def sim(k,c,b):
                r=source[k];rows=latest_stream(50,200,c['P'],c['W'],c['S'],r['workers'],r['policy'])
                return coverage([(x['source_ms'],x['publish_ms']) for x in rows],10000,b,2000)
            def query(k):return dict(coverage=train[k]['steady'][str(budget)]['coverage'],costs=md_cost(train[k]))
            output=transfer(list(source),{k:md_cost(r) for k,r in source.items()},
                {k:r['steady'][str(budget)]['coverage'] for k,r in source.items()},query,
                {k:dict(coverage=r['steady'][str(budget)]['coverage']) for k,r in held.items()},sim,budget,10)
            transfers.append(dict(model='minddrive',start=start,budget=budget,**output))
    summary=[]
    for name in tasks:
        for method in methods:
            rows=[r for r in results if r['problem']==name and r['method']==method]
            hits=[next((p['step'] for p in r['curve'] if p['held_regret_pp']<=2),float('inf')) for r in rows]
            m=median(hits)
            summary.append(dict(problem=name,method=method,runs=len(rows),successes=sum(x<float('inf') for x in hits),
                median_queries_to_2pp=m if m<float('inf') else None,
                median_final_regret_pp=median(r['curve'][-1]['held_regret_pp'] for r in rows),
                merges=sum(e['kind']=='merge_and_reopen' for r in rows for e in r['events'])))
    save(a.out/'summary.json',dict(rows=summary,transfer=transfers,source_sha256=sources,
        replay_count=len(results),cpu_wall_s=time.monotonic()-started,gpu_calls=0,coverage_crosschecks=200,
        note='Historical timing eligibility, not new quality certification; flow-query units only. Source costs are paid separately.'))
    print(json.dumps(dict(replays=len(results),transfers=len(transfers),cpu_wall_s=time.monotonic()-started)))

if __name__=='__main__':main()
