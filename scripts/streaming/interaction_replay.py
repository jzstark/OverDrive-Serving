"""Paid-table replay: policies see only queried rows; held block scores afterward."""
import argparse
import json
from pathlib import Path
import time
from statistics import mean
import numpy as np
from planner_v0_core import Candidate,search as greedy
from interaction_search import search,conservative


def read(path):return json.loads(path.read_text())


class Oracle:
    def __init__(self, table, gate, block):
        self.rows={(r['candidate'],r['block']):r for r in table['rows']}
        self.gate=gate;self.block=block;self.trace=[]
        self.reference=table['catalog']['reference']
        self.base=self.rows[self.reference,block]['loss']
        if self.base is None:raise ValueError('reference unavailable')

    def __call__(self,key,repeat):
        row=self.rows.get((key,(self.block+repeat)%2))
        if row is None:raise ValueError('missing matrix observation')
        observation=dict(loss=row['loss'] or self.base*2,qualified=bool(row[self.gate]),
                         cost_s=row['cost_s'],block=row['block'],status=row['status'])
        self.trace.append(dict(key=key,repeat=repeat,**observation))
        return observation


def catalog(table):
    return [Candidate(r['key'],tuple(r['values']),'unclassified',False) for r in table['catalog']['candidates']]


def smac_search(table,oracle,budget,seed,out):
    from ConfigSpace import ConfigurationSpace,Categorical,ForbiddenAndConjunction,ForbiddenEqualsClause
    from smac import HyperparameterOptimizationFacade,Scenario
    from smac.runhistory.dataclasses import TrialInfo,TrialValue
    axes=table['catalog']['axes'];cs=ConfigurationSpace(seed=seed)
    cs.add([Categorical(name,values,default=values[0]) for name,values in axes.items()])
    for row in table['catalog']['rejected']:
        cs.add(ForbiddenAndConjunction(*[ForbiddenEqualsClause(cs[k],v) for k,v in row['options'].items()]))
    lookup={tuple(r['values']):r['key'] for r in table['catalog']['candidates']}
    scenario=Scenario(cs,deterministic=True,n_trials=budget,seed=seed,output_directory=out)
    facade=HyperparameterOptimizationFacade(scenario,lambda config,seed:0.,
        initial_design=HyperparameterOptimizationFacade.get_initial_design(scenario,n_configs=3,max_ratio=1.),
        intensifier=HyperparameterOptimizationFacade.get_intensifier(scenario,max_config_calls=1),
        overwrite=True,logging_level=40)
    # Pay and expose the same native anchor, including in SMAC's run history.
    default=cs.get_default_configuration();ref=oracle(table['catalog']['reference'],0)
    facade.tell(TrialInfo(default,seed=seed),TrialValue(ref['loss']/oracle.base,time=ref['cost_s']))
    seen={table['catalog']['reference']};attempts=0
    while len(oracle.trace)<budget and len(seen)<len(lookup):
        attempts+=1
        if attempts>budget*10:break
        try:
            trial=facade.ask()
        except StopIteration:
            # SMAC may exhaust its trial iterator before the external distinct-
            # query budget (e.g. after duplicate proposals). Keep its own stop;
            # do not pad the baseline with a different proposal algorithm.
            return dict(attempts=attempts,stop_reason='smac_trial_iterator_exhausted')
        key=lookup[tuple(trial.config[k] for k in axes)]
        if key in seen:
            old=next(r for r in oracle.trace if r['key']==key)
            facade.tell(trial,TrialValue(old['loss']/oracle.base if old['qualified'] else 2.,time=0.));continue
        row=oracle(key,0);seen.add(key)
        facade.tell(trial,TrialValue(row['loss']/oracle.base if row['qualified'] else 2.,time=row['cost_s']))
    return dict(attempts=attempts)


def score(table,trace,gate,block):
    rows={(r['candidate'],r['block']):r for r in table['rows']}
    result=[];seen={};cost=0
    other=1-block
    qualified=[r for r in table['rows'] if r['block']==other and r[gate] and r['loss'] is not None]
    optimum=min((r['loss'] for r in qualified),default=None)
    for step,row in enumerate(trace,1):
        seen.setdefault(row['key'],[]).append(row);cost+=row['cost_s']
        eligible=[k for k,rs in seen.items() if all(r['qualified'] for r in rs)]
        selected=min(eligible,key=lambda k:conservative(seen[k])) if eligible else None
        hold=rows.get((selected,other),{})
        valid=hold.get(gate,False) and hold.get('loss') is not None
        result.append(dict(step=step,cost_s=cost,selected=selected,
            held_ms=hold.get('loss') if valid else None,
            held_regret=(hold['loss']/optimum-1) if valid and optimum else None,
            selected_development_score=conservative(seen[selected]) if selected else None,
            held_block_used_for_repeats=any(r['block']==other for r in trace[:step])))
    return result


def run_policy(table,gate,block,method,seed,budget,out):
    oracle=Oracle(table,gate,block);cs=catalog(table);ref=table['catalog']['reference'];start=time.monotonic()
    extra={}
    if method in ('joint','no_interaction','single_branch','no_repeat'):
        search(cs,ref,budget,oracle,seed=seed,pairwise=method!='no_interaction',
               beam_width=1 if method=='single_branch' else 3,adaptive_repeat=method!='no_repeat')
    elif method=='smac':extra=smac_search(table,oracle,budget,seed,out)
    elif method=='fixed':
        oracle(ref,0)
        target=tuple(v[-1] for v in table['catalog']['axes'].values())
        chosen=min(cs,key=lambda c:sum(a!=b for a,b in zip(c.values,target)))
        if chosen.key!=ref:oracle(chosen.key,0)
    else:
        def query(key):
            row=oracle(key,0);return row['loss'] if row['qualified'] else float('inf')
        greedy(cs,ref,[[i] for i in range(len(cs[0].values))],budget,query,method,seed)
    return dict(method=method,seed=seed,block=block,gate=gate,trace=oracle.trace,
                curve=score(table,oracle.trace,gate,block),controller_s=time.monotonic()-start,**extra)


def main():
    p=argparse.ArgumentParser();p.add_argument('--table',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',type=int,default=8);p.add_argument('--budget',type=int,default=20)
    p.add_argument('--methods',default='fixed,forward,reverse,coordinate_forward,coordinate_reverse,random,pair_cover,joint,no_interaction,single_branch,no_repeat,smac')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);table=read(a.table)
    gate='bounded'
    results=[]
    for block in (0,1):
        for seed in range(a.seeds):
            for method in a.methods.split(','):
                name=f'{method}_b{block}_s{seed}';path=a.out/(name+'.json')
                if path.exists():result=read(path)
                else:
                    result=run_policy(table,gate,block,method,seed,a.budget,a.out/('smac_'+name))
                    path.write_text(json.dumps(result,indent=2))
                results.append(result)
                (a.out/'progress.json').write_text(json.dumps(dict(completed=len(results),last=name)))
    (a.out/'results.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(dict(completed=len(results),output=str(a.out/'results.json'))))


if __name__=='__main__':main()
