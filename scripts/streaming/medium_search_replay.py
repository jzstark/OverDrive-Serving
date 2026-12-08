"""E3 policies query one paid block; held-out scores are computed only afterward."""
import argparse
import json
from pathlib import Path
import time

from medium_search_oracle import TrainingOracle, BudgetExhausted
from medium_search_supervisor import verify_controller
from planner_v0_core import Candidate, search as greedy
from structure_search import decomposition
from structure_search_v2 import search as structure
from interaction_replay import smac_search
from toolbox_supervisor import save

METHODS = ('structure', 'coordinate_forward', 'coordinate_reverse', 'random', 'smac',
           'no_factor', 'no_correction', 'no_cost', 'expert_recipe')


def read(path): return json.loads(Path(path).read_text())


def catalog(manifest):
    source = manifest['alternatives'][manifest['selected']]
    axes = {f['key']:f['choices'] for f in source['program']['factors']}
    return dict(candidates=source['candidates'], axes=axes, rejected=[],
                reference=source['candidates'][0]['key'], groups=decomposition(source['program'])['groups'])


class PolicyOracle:
    def __init__(self, rows, block, reference, budget, cost_limit_s, guard):
        self.oracle = TrainingOracle(rows, block=block, query_limit=budget, cost_limit_s=cost_limit_s)
        self.trace = self.oracle.trace
        self.reference, self.base, self.selected = reference, None, None
        self.observed, self.guard = {}, guard

    def __call__(self, key, repeat=0):
        result = self.oracle(key, repeat)
        if self.base is None:
            if key!=self.reference or not result['qualified'] or result['loss'] is None:
                raise ValueError('first query must be qualified native reference')
            self.base = result['loss']
        if result['loss'] is None: result['loss'] = 2*self.base
        self.observed[key] = result
        eligible = [k for k,r in self.observed.items() if r['qualified']]
        best = min(eligible, key=lambda k:self.observed[k]['loss']) if eligible else None
        if self.selected is None: self.selected = best
        elif best is not None:
            current, candidate = self.observed[self.selected]['loss'], self.observed[best]['loss']
            if current-candidate>(.02*current if self.guard else 0): self.selected = best
        self.trace[-1].update(loss=result['loss'], selected=self.selected)
        return result


def run_policy(cat, training_rows, block, method, seed, budget, cost_limit_s, out):
    cs = [Candidate(r['key'],tuple(r['values']),'shared',False) for r in cat['candidates']]
    use_structure = method in ('structure','no_factor','no_correction','no_cost')
    oracle = PolicyOracle(training_rows, block, cat['reference'], budget, cost_limit_s, use_structure)
    started = time.monotonic();extra={}
    try:
        if use_structure:
            groups = [list(range(len(cs[0].values)))] if method=='no_factor' else cat['groups']
            extra = structure(cs,cat['reference'],budget,oracle,groups,seed=seed,
                              correct=method!='no_correction',cost_aware=method!='no_cost',
                              guard=True,absolute_tolerance=None,repeat_limit=1)
            if extra['selected']!=oracle.selected: raise ValueError('guarded selection reconstruction disagrees')
        elif method=='expert_recipe':
            oracle(cat['reference'])
            target='1_6_1_1_24_32'
            if target not in {c.key for c in cs}:raise ValueError('registered expert recipe absent')
            if target!=cat['reference']:oracle(target)
        elif method=='smac':
            extra = smac_search(dict(catalog=cat),oracle,budget,seed,out)
        else:
            def query(key):
                r = oracle(key)
                return r['loss'] if r['qualified'] else float('inf')
            extra = greedy(cs,cat['reference'],[[i] for i in range(len(cs[0].values))],budget,query,method,seed)
    except BudgetExhausted as error:
        extra = dict(stop_reason=str(error))
    return dict(method=method,block=block,seed=seed,selected=oracle.selected,
                trace=oracle.trace,controller_s=time.monotonic()-started,
                details={k:v for k,v in extra.items() if k!='trace'})


def score(result, held_rows):
    if any(r['block']==result['block'] for r in held_rows): raise ValueError('scoring rows must be held out')
    by_key = {r['candidate']:r for r in held_rows}
    valid = [r for r in held_rows if r['qualified'] and r['loss'] is not None]
    optimum = min(r['loss'] for r in valid)
    cost=0.; curve=[]; selected=None
    for index, r in enumerate(result['trace'],1):
        cost+=r['cost_s']; selected=r.get('selected',selected)
        held=by_key.get(selected,{})
        qualified=held.get('qualified',False) and held.get('loss') is not None
        curve.append(dict(step=index,cost_s=cost,selected=selected,
                          held_regret=held['loss']/optimum-1 if qualified else None,
                          qualified=qualified,censored=r['status']=='budget_censored'))
    hits=[r for r in curve if r['qualified'] and r['held_regret']<=.02 and not r['censored']]
    return dict(curve=curve,first_within_2pct=hits[0] if hits else None,held_optimum=optimum)


def table(root):
    finished=read(root/'supervisor/finished.json')
    if not finished.get('table_complete') or finished.get('stopped'):
        raise ValueError('supervisor did not complete a valid table')
    progress=read(root/'supervisor/progress.json')
    if any(r['status'] not in ('ok','failed') or (r['status']=='failed' and not r.get('failure')) for r in progress):
        raise ValueError('infrastructure-invalid row cannot become a candidate failure')
    rows=[dict(candidate=r['candidate'],block=r['block'],loss=r.get('loss'),
               qualified=r.get('qualified',False),cost_s=r['wall_s'],status=r['status'])
          for r in progress if r['phase']=='table']
    if len(rows)!=256 or len({(r['candidate'],r['block']) for r in rows})!=256 or {r['block'] for r in rows}!={0,1}:
        raise ValueError('full two-block table required before scoring')
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    verify_controller(a.root.resolve())
    cat=catalog(read(a.root/'source/findings/streaming/search_space_e0_20261112/space_manifest.json'))
    rows=table(a.root)
    if any({r['candidate'] for r in rows if r['block']==b}!={r['key'] for r in cat['candidates']} for b in (0,1)):
        raise ValueError('table/catalog candidate mismatch')
    save(a.out/'table.json',dict(catalog=cat,rows=rows))
    results=[]
    for block in (0,1):
        training=[r for r in rows if r['block']==block]
        held=[r for r in rows if r['block']!=block]
        for seed in range(10):
            for method in METHODS:
                name=f'{method}_b{block}_s{seed}'
                result=run_policy(cat,training,block,method,seed,64,7200,a.out/('smac_'+name))
                result.update(score(result,held));save(a.out/(name+'.json'),result);results.append(result)
                save(a.out/'progress.json',dict(completed=len(results),last=name))
                print(name,result['first_within_2pct'],flush=True)
    save(a.out/'results.json',results)


if __name__=='__main__':main()
