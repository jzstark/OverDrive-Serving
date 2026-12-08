"""Lazy-domain adapter to existing structural ranking and paid baseline cores."""
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import random
import time

from g0_full_space_baselines import Budget,StopSearch,score,smac_target
from g3_resume_search import ReplayMismatch
from h3_impromptu_domain import (MAX_LOOKUP,MAX_SPEC,VLLM_KEYS,engine_start,identity,
                                 native_failure,native_start,normalize)
from structure_search import decomposition,predict,rectangles
from structure_search_v2 import estimated_costs


@dataclass(frozen=True)
class Point:
    key: str
    values: tuple


class ImpromptuDomain:
    """Program-specific representation/neighbor adapter, not performance data."""
    def __init__(self,program):
        self.program=deepcopy(program)
        self.factors=('family',)+VLLM_KEYS

    def point(self,candidate):
        parameters=candidate['parameters']
        return Point(identity(candidate),(candidate['family'],)+tuple(parameters.get(k,'inactive') for k in VLLM_KEYS))

    def raw(self,rng):
        if rng.randrange(2)==0:return native_start()
        return dict(family='vllm',parameters=dict(precision=rng.choice(('bf16','fp8')),
            template=bool(rng.randrange(2)),mode=rng.choice(('native','ngram')),
            spec_tokens=rng.randint(1,MAX_SPEC),lookup_min=rng.randint(1,MAX_LOOKUP),
            lookup_max=rng.randint(1,MAX_LOOKUP)))

    def neighbors(self,candidate):
        if candidate['family']=='hf_native':
            yield engine_start();return
        yield native_start()
        p=candidate['parameters']
        for key,values in [('precision',('bf16','fp8')),('template',(False,True)),('mode',('native','ngram'))]:
            for value in values:
                if value!=p[key]:
                    c=deepcopy(candidate);c['parameters'][key]=value;yield c
        for key,upper in [('spec_tokens',MAX_SPEC),('lookup_min',MAX_LOOKUP),('lookup_max',MAX_LOOKUP)]:
            value=p[key]
            # This is a proposal stencil, not an exclusion of other integers.
            for proposal in dict.fromkeys((value-1,value+1,value//2,value*2,1,upper)):
                if 1<=proposal<=upper and proposal!=value:
                    c=deepcopy(candidate);c['parameters'][key]=proposal;yield c

    def canonical(self,candidate):return normalize(candidate)


def expanded_program(original):
    """Expand old adapter footprints to the actual six CLI factors + family."""
    old={f['key']:f for f in original['factors']}
    factors=[dict(key='family',stages=[s['id'] for s in original['stages']])]
    for key,source in [('precision','precision'),('template','template'),('mode','spec'),
                       ('spec_tokens','spec'),('lookup_min','window'),('lookup_max','window')]:
        factors.append(dict(key=key,stages=list(old[source]['stages']),
                            source_factor=source,source_description='program_descriptions/impromptu.json'))
    return dict(stages=deepcopy(original['stages']),factors=factors,constraints=[],
        native_conditions=['0 < lookup_min <= lookup_max'],
        normalization=['native speculative arguments inactive'],
        provenance='same declared stage footprints expanded to real worker CLI; no performance table')


class LazyStructure:
    """Existing v2 value/cost ranking on a regenerated, reachable proposal pool.

    Uses the original decomposition, measured rectangles, ridge predictor and
    measurement-cost estimator. Candidate generation is an adapter capability.
    No unmeasured cost or quality is inserted into observed history.
    """
    def __init__(self,adapter,seed):
        self.adapter=adapter;self.rng=random.Random(seed);self.groups=decomposition(adapter.program)['groups']
        self.initial_groups=deepcopy(self.groups);self.events=[];self.aliases=[];self.processed=set()

    def propose(self,trace):
        known={identity(row['candidate']):row['candidate'] for row in trace}
        seen=set(known)
        observed={identity(row['candidate']):dict(loss=row['loss'],cost_s=row['cost_s'],qualified=row['qualified'])
                  for row in trace if row['loss'] is not None}
        eligible=[r for r in trace if r['qualified']]
        incumbent=min(eligible,key=lambda r:r['loss']) if eligible else trace[0]
        anchor=incumbent['candidate'];scale=trace[0]['loss']
        if scale is None:raise ValueError('structural search requires measured native anchor')
        # Pay for the other declared engine's starting point before its local model.
        if not any(r['candidate']['family']=='vllm' for r in trace):
            return engine_start(),dict(reason='unmeasured_family_anchor',groups=deepcopy(self.groups))
        pool={};local=set();guards=0
        def add(raw,is_local=False):
            nonlocal guards
            try:normalized=self.adapter.canonical(raw)
            except ValueError:
                guards+=1;return
            candidate=normalized['candidate'];key=identity(candidate)
            if normalized['rules']:self.aliases.append(dict(raw_key=identity(raw),canonical_key=key,rules=normalized['rules']))
            if key in seen:return
            pool.setdefault(key,candidate)
            if is_local:local.add(key)
        nearby=list(self.adapter.neighbors(anchor))
        for candidate in nearby:add(candidate,True)
        # Compose two different coordinate changes; these are always remeasured.
        pairs=list(combinations(nearby,2));self.rng.shuffle(pairs)
        for a,b in pairs[:64]:
            if a['family']!=anchor['family'] or b['family']!=anchor['family']:continue
            changed_a={k:v for k,v in a['parameters'].items() if v!=anchor['parameters'][k]}
            changed_b={k:v for k,v in b['parameters'].items() if v!=anchor['parameters'][k]}
            if set(changed_a)&set(changed_b):continue
            joint=deepcopy(anchor);joint['parameters'].update(changed_a);joint['parameters'].update(changed_b)
            add(joint,True)
        raw_keys=[]
        for _ in range(512):
            before=set(pool);add(self.adapter.raw(self.rng))
            raw_keys.extend(k for k in pool if k not in before)
            if len(raw_keys)>=64:break
        if not pool:return None,dict(reason='proposal_pool_empty',native_guard_skips=guards)
        if len(trace)%4==0 and raw_keys:
            key=raw_keys[0]
            return pool[key],dict(reason='full_raw_exploration',pool_size=len(pool),native_guard_skips=guards,
                                  groups=deepcopy(self.groups))
        all_candidates=dict(known,**pool)
        points=[self.adapter.point(c) for key,c in all_candidates.items() if key in observed or key in pool]
        tolerance=.02*incumbent['loss']
        for rect in rectangles(points,observed,self.groups):
            marker=tuple(rect['keys'])
            if marker in self.processed:continue
            band=max(.03*scale,2*tolerance)
            relevant=any(observed[k]['qualified'] and observed[k]['loss']<=incumbent['loss']+tolerance for k in rect['keys'])
            if rect['effect']>band and relevant:
                axes=set(rect['axes']);before=deepcopy(self.groups)
                merged=sorted(set().union(*(set(g) for g in self.groups if set(g)&axes)))
                self.groups=[g for g in self.groups if not set(g)&axes]+[merged]
                self.processed.add(marker);self.events.append(dict(kind='merge_and_reopen',before=before,after=deepcopy(self.groups),**rect))
        predictions=predict(points,observed,self.groups,scale)
        costs=estimated_costs(points,observed,self.initial_groups)
        selectable=[k for k in pool if k in local] if local and len(trace)%3 else list(pool)
        improvements={k:max(0.,incumbent['loss']-scale*(predictions[k][0]-.1*predictions[k][1])) for k in selectable}
        gain=any(improvements.values());tie=list(selectable);self.rng.shuffle(tie);order={k:i for i,k in enumerate(tie)}
        def priority(key):
            value=improvements[key] if gain else .1*scale*predictions[key][1]
            return (-value/costs[key],order[key])
        key=min(selectable,key=priority)
        return pool[key],dict(reason='value_per_cost' if gain else 'uncertainty_per_cost',
            prediction_ms=scale*predictions[key][0],predicted_query_cost_s=costs[key],
            pool_size=len(pool),local_pool_size=len(local),native_guard_skips=guards,groups=deepcopy(self.groups),
            alias_count=len(self.aliases),quality_gate='full candidate measurement only')


def configuration_space(seed):
    from ConfigSpace import ConfigurationSpace,Categorical,Integer,EqualsCondition
    cs=ConfigurationSpace(seed=seed)
    cs.add(Categorical('family',['hf_native','vllm'],default='hf_native'))
    fields=[Categorical('precision',['bf16','fp8'],default='bf16'),Categorical('template',[False,True],default=False),
        Categorical('mode',['native','ngram'],default='native'),Integer('spec_tokens',(1,MAX_SPEC),default=16),
        Integer('lookup_min',(1,MAX_LOOKUP),default=2),Integer('lookup_max',(1,MAX_LOOKUP),default=4)]
    for field in fields:
        cs.add(field);cs.add(EqualsCondition(cs[field.name],cs['family'],'vllm'))
    return cs


def run_search(method,oracle,*,program,seed,queries=200,seconds=12*3600.,out,on_record=None,on_decision=None):
    """Run on an injected paid/replaying oracle; no campaign result is read."""
    if method not in ('overdrive','coordinate_forward','smac_restart'):raise ValueError(method)
    adapter=ImpromptuDomain(program);decisions=[];segments=[];start=time.monotonic()
    budget=Budget(oracle,queries,seconds,on_record);strategy=None
    try:
        anchor=budget.call(native_start())
        if not anchor['qualified']:
            budget.reason='native_anchor_failed';raise StopSearch()
        if method=='overdrive':
            strategy=LazyStructure(adapter,seed)
            while budget.available():
                candidate,why=strategy.propose(budget.trace)
                if candidate is None:budget.reason='proposal_pool_empty';break
                decisions.append(dict(query=len(budget.trace)+1,candidate=candidate,**why))
                if on_decision:on_decision(deepcopy(decisions[-1]))
                budget.call(candidate)
        elif method=='coordinate_forward':
            incumbent=budget.call(engine_start())
            while budget.available():
                improved=False
                for candidate in adapter.neighbors(incumbent['candidate']):
                    row=budget.call(candidate)
                    if row['candidate']['family']==incumbent['candidate']['family'] and score(row)<score(incumbent):
                        incumbent=row;improved=True
                    if not budget.available():break
                if not improved:
                    if budget.available():budget.reason='coordinate_fixed_point'
                    break
        else:
            from smac import HyperparameterOptimizationFacade,Scenario
            from smac.runhistory.dataclasses import TrialInfo,TrialValue
            for segment in range(6):
                if not budget.available():break
                trial_seed=seed+segment;cs=configuration_space(trial_seed)
                directory=Path(out)/f'seed_{trial_seed}'
                if directory.exists() and any(directory.iterdir()):raise ValueError('SMAC replay requires fresh state directory')
                scenario=Scenario(cs,deterministic=True,n_trials=queries,seed=trial_seed,output_directory=directory)
                facade=HyperparameterOptimizationFacade(scenario,lambda config,seed:0.,
                    initial_design=HyperparameterOptimizationFacade.get_initial_design(scenario,n_configs=3,max_ratio=1.),
                    intensifier=HyperparameterOptimizationFacade.get_intensifier(scenario,max_config_calls=1),overwrite=False,logging_level=40)
                facade.tell(TrialInfo(cs.get_default_configuration(),seed=trial_seed),
                            TrialValue(cost=smac_target(anchor,anchor['loss']),time=anchor['cost_s']))
                before=len(budget.trace);attempts=0;reason='finished'
                while budget.available():
                    attempts+=1
                    if attempts>100*queries:reason='smac_duplicate_proposal_limit';break
                    try:trial=facade.ask()
                    except StopIteration:reason='smac_trial_iterator_exhausted';break
                    family=trial.config['family'];candidate=dict(family=family,parameters={} if family=='hf_native' else
                        {key:trial.config[key] for key in VLLM_KEYS})
                    if family=='vllm':
                        candidate['parameters']['template']=bool(candidate['parameters']['template'])
                        for key in ('spec_tokens','lookup_min','lookup_max'):
                            candidate['parameters'][key]=int(candidate['parameters'][key])
                    cached=identity(candidate) in budget.cache
                    row=budget.call(candidate)
                    facade.tell(trial,TrialValue(cost=smac_target(row,anchor['loss']),time=0. if cached else row['cost_s']))
                segments.append(dict(seed=trial_seed,queries_before=before,queries_after=len(budget.trace),
                                     attempts=attempts,reason=reason))
                if not budget.available():break
                if segment==5:budget.reason='restart_limit'
    except StopSearch:pass
    eligible=[r for r in budget.trace if r['qualified']]
    return dict(method=method,trace=budget.trace,query_count=len(budget.trace),stop_reason=budget.reason,
        selected=min(eligible,key=lambda r:r['loss']) if eligible else None,paid_oracle_s=budget.cost_s,
        controller_wall_s=max(0.,time.monotonic()-start-budget.oracle_wall_s),decisions=decisions,segments=segments,
        initial_groups=strategy.initial_groups if strategy else None,
        final_groups=strategy.groups if strategy else None,events=strategy.events if strategy else [],
        aliases=strategy.aliases if strategy else [],
        core='structure_search decomposition/rectangles/predict + structure_search_v2 estimated_costs and value/cost ranking')
