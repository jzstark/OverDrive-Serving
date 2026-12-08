"""CPU-only baseline controllers over the common tagged raw declaration.

The caller supplies a paid oracle(candidate, remaining_s) returning status,
qualified, loss and cost_s. No OverDrive aliases, profiles or table are imported.
"""
from copy import deepcopy
import math
from pathlib import Path
import random
import time

from g0_full_space import COMMON_KEYS, domains, identity, native_start


class StopSearch(Exception):
    pass


class Budget:
    def __init__(self, oracle, queries, seconds, on_record=None):
        if queries < 1 or seconds <= 0: raise ValueError('positive query and time limits required')
        self.oracle, self.queries, self.seconds = oracle, queries, seconds
        self.on_record = on_record
        self.trace, self.cache = [], {}
        self.cost_s = self.oracle_wall_s = 0.
        self.reason = 'finished'

    def available(self):
        if len(self.trace) >= self.queries:
            self.reason = 'query_budget'; return False
        if self.cost_s >= self.seconds:
            self.reason = 'cost_budget'; return False
        return True

    def call(self, candidate):
        key = identity(candidate)
        if key in self.cache: return self.cache[key]
        if not self.available(): raise StopSearch()
        start = time.monotonic()
        try:
            row = dict(self.oracle(deepcopy(candidate), self.seconds-self.cost_s))
        except Exception as exc:
            row = dict(status='infrastructure_failure', qualified=False, loss=None,
                       cost_s=time.monotonic()-start, error=f'{type(exc).__name__}: {exc}')
        self.oracle_wall_s += time.monotonic()-start
        if not math.isfinite(row['cost_s']) or row['cost_s'] < 0:
            raise ValueError('oracle cost must be finite and nonnegative')
        if row['qualified'] and (row['loss'] is None or not math.isfinite(row['loss']) or row['loss'] < 0):
            raise ValueError('qualified oracle loss must be finite and nonnegative')
        row.update(key=key, candidate=deepcopy(candidate), query=len(self.trace)+1)
        self.cost_s += row['cost_s']; row['cumulative_cost_s']=self.cost_s
        self.trace.append(row); self.cache[key]=row
        if self.on_record: self.on_record(deepcopy(row))
        if row['status'] == 'infrastructure_failure':
            self.reason='infrastructure_failure'; raise StopSearch()
        return row


def score(row):
    return row['loss'] if row['qualified'] else float('inf')


def smac_target(row, anchor_loss):
    # The same paid native query supplies a unit; no historical winner is read.
    if not row['qualified']: return 1.
    scale=anchor_loss if anchor_loss is not None and anchor_loss>0 else 1.
    return row['loss']/(scale+row['loss'])


def family_start(family, layers=32):
    return dict(family=family, parameters={k:vs[0] for k,vs in domains(layers)[family].items()})


def sample_raw(rng, layers=32):
    # Stratified prior: equal family mass, then independent uniform raw choices.
    family = rng.choice(('legacy','layerwise'))
    return dict(family=family, parameters={k:rng.choice(vs) for k,vs in domains(layers)[family].items()})


def coordinate_candidates(incumbent, layers=32, reverse=False):
    fields=list(domains(layers)[incumbent['family']].items())
    for key, options in reversed(fields) if reverse else fields:
        for value in options:
            if value == incumbent['parameters'][key]: continue
            candidate=deepcopy(incumbent);candidate['parameters'][key]=value
            yield candidate


def coordinate(budget, anchor, layers, reverse):
    """Revisitable coordinate descent; interleave the two conditional families."""
    incumbent = dict(legacy=anchor, layerwise=budget.call(family_start('layerwise',layers)))
    while budget.available():
        streams={f:iter(coordinate_candidates(r['candidate'],layers,reverse)) for f,r in incumbent.items()}
        best=dict(incumbent)
        while streams and budget.available():
            for family in list(streams):
                try: candidate=next(streams[family])
                except StopIteration:
                    del streams[family];continue
                row=budget.call(candidate)
                if score(row)<score(best[family]): best[family]=row
                if not budget.available(): break
        improved=any(score(best[f])<score(incumbent[f]) for f in incumbent)
        incumbent=best
        if not improved:
            budget.reason='coordinate_fixed_point'; break


def configuration_space(seed, layers=32):
    from ConfigSpace import ConfigurationSpace, Categorical, EqualsCondition
    cs=ConfigurationSpace(seed=seed)
    cs.add(Categorical('family',['legacy','layerwise'],default='legacy'))
    families=domains(layers)
    for key in COMMON_KEYS:
        cs.add(Categorical(key,list(range(len(families['legacy'][key]))),default=0))
    for family, fields in families.items():
        for key, options in fields.items():
            if key in COMMON_KEYS: continue
            name=family+'__'+key
            cs.add(Categorical(name,list(range(len(options))),default=0))
            cs.add(EqualsCondition(cs[name],cs['family'],family))
    return cs


def decode_config(config, layers=32):
    family=config['family'];fields=domains(layers)[family]
    return dict(family=family,parameters={key:options[int(config[key if key in COMMON_KEYS else family+'__'+key])]
                                         for key,options in fields.items()})


def smac(budget, anchor, seed, layers, out):
    from smac import HyperparameterOptimizationFacade, Scenario
    from smac.runhistory.dataclasses import TrialInfo, TrialValue
    cs=configuration_space(seed,layers)
    scenario=Scenario(cs, deterministic=True,n_trials=budget.queries,seed=seed,output_directory=Path(out))
    facade=HyperparameterOptimizationFacade(scenario,lambda config,seed:0.,
        initial_design=HyperparameterOptimizationFacade.get_initial_design(scenario,n_configs=3,max_ratio=1.),
        intensifier=HyperparameterOptimizationFacade.get_intensifier(scenario,max_config_calls=1),
        overwrite=False,logging_level=40)
    def value(row, cost):
        loss=smac_target(row,anchor['loss'] if anchor['qualified'] else None)
        return TrialValue(cost=loss,time=cost)
    facade.tell(TrialInfo(cs.get_default_configuration(),seed=seed),value(anchor,anchor['cost_s']))
    attempts=0
    while budget.available():
        attempts+=1
        if attempts>100*budget.queries:
            budget.reason='smac_duplicate_proposal_limit';break
        try: trial=facade.ask()
        except StopIteration:
            budget.reason='smac_trial_iterator_exhausted';break
        candidate=decode_config(trial.config,layers)
        cached=identity(candidate) in budget.cache
        row=budget.call(candidate)
        facade.tell(trial,value(row,0. if cached else row['cost_s']))


def run(method, oracle, *, queries, seconds, seed, out=None, layers=32, on_record=None):
    """Run a proposal policy; oracle owns native validation and actual execution.

    Budget is checked before each call; remaining_s lets the execution layer cap
    its job. An indivisible oracle call may cross the limit and is fully charged.
    Infrastructure failure stops immediately, retaining the paid failure receipt.
    """
    if method not in ('random','coordinate_forward','coordinate_reverse','smac'):
        raise ValueError(method)
    if method=='smac':
        if out is None: raise ValueError('SMAC output directory required')
        if Path(out).exists() and any(Path(out).iterdir()):
            raise ValueError('cold-start SMAC requires a new or empty output directory')
    budget=Budget(oracle,queries,seconds,on_record);start=time.monotonic()
    try:
        anchor=budget.call(native_start(layers))
        if method=='random':
            rng=random.Random(seed)
            while budget.available(): budget.call(sample_raw(rng,layers))
        elif method.startswith('coordinate'):
            coordinate(budget,anchor,layers,method.endswith('reverse'))
        else:
            smac(budget,anchor,seed,layers,out)
    except StopSearch:
        pass
    qualified=[r for r in budget.trace if r['qualified']]
    best=min(qualified,key=score) if qualified else None
    return dict(method=method,seed=seed,trace=budget.trace,stop_reason=budget.reason,
        selected=best['key'] if best else None,paid_oracle_s=budget.cost_s,
        controller_wall_s=max(0.,time.monotonic()-start-budget.oracle_wall_s),
        query_count=len(budget.trace),layers=layers,
        priors=dict(random='uniform family, then uniform choices within family',
                    coordinate='interleave two family coordinate neighborhoods; revisit on improvement',
                    smac='native categorical family with conditional precision variables'),
        information_used='common raw declaration, native start, and own paid oracle observations')
