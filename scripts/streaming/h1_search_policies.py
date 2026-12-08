"""H1 mechanism ablation and bounded, self-history-only SMAC restarts.

These policies import no experiment result paths. The runner supplies paid
observations and the oracle, and owns durable snapshots and GPU execution.
"""
from copy import deepcopy
from itertools import combinations
import math
from pathlib import Path
import random
import time

from g0_full_space import identity, native_start
from g0_full_space_baselines import Budget, StopSearch, smac
from g0_quality_policy import CONSTANTS, QualityPolicy, beam_assignments
from g3_resume_search import ReplayMismatch, paid_cost


class NoSensitivityPolicy(QualityPolicy):
    """Keep paid quality gates; hide event sets only from proposal guidance."""
    def add_profile(self, reference, records):
        prior_scopes = set(self.profiles)
        before = len(self.queues['beam'])
        scope = super().add_profile(reference, records)
        if scope in prior_scopes:
            return scope
        # Parent registration validates and preserves every original observation.
        # Only its proposal queue is replaced, using the same beam/cost rules.
        while len(self.queues['beam']) > before:
            self.queues['beam'].pop()
        profile = deepcopy(self.profiles[scope])
        profile['reference']['event_sample_ids'] = []
        for row in profile['cells'].values():
            row['event_sample_ids'] = []
        nodes, sizes = beam_assignments(profile, self.layer_keys, self.fields['layerwise'])
        self.profiles[scope]['beam_sizes'] = sizes
        for node in nodes:
            candidate = deepcopy(reference['candidate'])
            candidate['parameters'].update(zip(self.layer_keys, node['choices']))
            self.queues['beam'].append(dict(candidate=candidate, origin='beam', scope_key=scope,
                evidence_ids=[reference['observation_id']]+node['evidence'],
                predicted_loss=reference['loss']+node['delta'],
                sensitivity_guidance='disabled', prediction_role='cost ranking only; joint measurement required'))
        return scope

    def repairs(self, proposal, record):
        scope = proposal.get('scope_key')
        if scope not in self.profiles or record['candidate']['family'] != 'layerwise':
            return
        parent = self.profiles[scope]['reference']
        if record['context'] != parent['context']:
            return
        values = record['candidate']['parameters']
        changed = [i for i, key in enumerate(self.layer_keys)
                   if values[key] != parent['candidate']['parameters'][key]]
        # A candidate-local RNG keeps repairs reproducible without changing the
        # inherited raw-exploration RNG, and never examines event IDs or counts.
        rng = random.Random(identity(dict(seed=self.seed, candidate=record['candidate'], scope=scope)))
        rng.shuffle(changed)
        top = changed[:CONSTANTS['repair_top_layers']]
        for count in (1, 2):
            for indices in combinations(top, count):
                candidate = deepcopy(record['candidate'])
                for layer in indices:
                    key = self.layer_keys[layer]
                    candidate['parameters'][key] = parent['candidate']['parameters'][key]
                self.queues['repair'].append(dict(candidate=candidate, origin='repair', scope_key=scope,
                    repair_layers=list(indices), evidence_ids=[record['observation_id'], parent['observation_id']],
                    sensitivity_guidance='disabled; deterministic random changed-layer repair',
                    profile_transfer=any(values[k] != parent['candidate']['parameters'][k] for k in self.common)))

    def receipt(self):
        result = super().receipt()
        result['ablation'] = dict(name='no_sensitivity_guidance', cost_profiles=True,
            event_guided_beam=False, event_guided_repair=False,
            paid_observations_and_qualification='unchanged', repair='candidate-local seeded shuffle')
        return result


class H1WallBudgetExpired(BaseException):
    """Escape Budget's ordinary oracle-error conversion without a fake query."""


def run_smac_restarts(oracle, *, history=(), inherited_total_s=0., seed, queries=200,
                      seconds=14*3600., max_restarts=5, out, layers=32, on_record=None):
    """Replay own paid history, then continue up to five default-SMAC restarts.

    Each new seed uses the unchanged baseline SMAC construction and native
    anchor. Other old observations enter that seed only when its own proposals
    hit the shared exact-candidate cache. No external profiles or winners enter.
    on_record is called once per NEW paid query, never for replay/cache hits.
    Returned trace preserves historical rows byte-for-byte at the object level.
    For recovery, pass the entire returned/persisted trace and cumulative cost.
    """
    if not isinstance(max_restarts, int) or not 0 <= max_restarts <= 5:
        raise ValueError('at most five new-seed restarts')
    history = deepcopy(list(history))
    if not math.isfinite(inherited_total_s) or inherited_total_s < paid_cost(history):
        raise ValueError('inherited cost omits paid history')
    if len(history) > queries:
        raise ValueError('history exceeds cumulative query budget')
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError('replay needs a new SMAC state directory')
    began = time.monotonic()
    new = []; cursor = 0; live_wall_s = 0.; segment = 0; cache_hits = 0; segments = []

    def total_s():
        return inherited_total_s + sum(row['cost_s'] for row in new) + max(0., time.monotonic()-began-live_wall_s)

    def paid(candidate, remaining):
        nonlocal cursor, live_wall_s
        if cursor < len(history):
            old = history[cursor]
            if candidate != old['candidate'] or old.get('h1_segment', segment) != segment:
                raise ReplayMismatch('H1 SMAC history mismatch at '+str(cursor+1))
            cursor += 1
            view = deepcopy(old)
            if view['status'] == 'infrastructure_failure':
                view['status'] = 'paid_infrastructure_failure'
            return view
        allowance = min(remaining, seconds-total_s())
        if allowance <= 0:
            raise H1WallBudgetExpired()
        start = time.monotonic()
        try:
            row = dict(oracle(candidate, allowance))
        finally:
            live_wall_s += time.monotonic()-start
        row['h1_segment'] = segment
        row['h1_seed'] = seed+segment
        return row

    def record(row):
        # Budget.call invokes this for each replay row as well as live calls.
        if len(budget.trace) <= len(history):
            return
        row['h1_cumulative_cost_s'] = total_s()+row['cost_s']
        new.append(deepcopy(row))
        if on_record:
            on_record(deepcopy(row))

    class RestartBudget(Budget):
        def available(self):
            if cursor == len(history) and total_s() >= seconds:
                self.reason = 'cost_budget'
                return False
            return super().available()

        def call(self, candidate):
            nonlocal cache_hits
            if identity(candidate) in self.cache:
                cache_hits += 1
            return super().call(candidate)

    budget = RestartBudget(paid, queries, seconds, record)
    try:
        anchor = budget.call(native_start(layers))
        while budget.available():
            before = len(budget.trace); start = time.monotonic(); hits_before = cache_hits
            budget.reason = 'finished'
            try:
                smac(budget, anchor, seed+segment, layers, out/f'seed_{seed+segment}')
            finally:
                segments.append(dict(index=segment, seed=seed+segment, stop_reason=budget.reason,
                    query_count_before=before, query_count_after=len(budget.trace),
                    cache_hits=cache_hits-hits_before, wall_s=time.monotonic()-start))
            if budget.reason not in ('smac_trial_iterator_exhausted', 'smac_duplicate_proposal_limit'):
                break
            if cursor < len(history) and segment == max_restarts:
                raise ReplayMismatch('SMAC exhausted before replaying full history')
            if segment == max_restarts:
                budget.reason = 'restart_limit'
                break
            segment += 1
    except H1WallBudgetExpired:
        budget.reason = 'cost_budget'
    except StopSearch:
        pass
    if cursor != len(history):
        raise ReplayMismatch('SMAC stopped before replaying complete paid history')
    trace = history+new
    ids = [row['observation_id'] for row in trace]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate paid observation IDs')
    eligible = [row for row in trace if row['qualified']]
    return dict(method='smac_restarts', seed=seed, status='stopped' if budget.reason=='infrastructure_failure' else 'complete',
        stop_reason=budget.reason, trace=trace, query_count=len(trace),
        selected=deepcopy(min(eligible, key=lambda row:row['loss'])) if eligible else None,
        total_cost_s=total_s(), inherited_total_s=inherited_total_s,
        new_oracle_s=sum(row['cost_s'] for row in new),
        controller_wall_s=max(0., time.monotonic()-began-live_wall_s),
        replayed_observations=cursor, segments=segments, cache_hits=cache_hits,
        max_restarts=max_restarts, seed_sequence=list(range(seed, seed+max_restarts+1)),
        cpu_attempt_cap_per_segment=100*queries,
        information_used='own paid observations only; native anchor plus shared exact-candidate cache')
