"""Measured interaction search on a finite legal catalog, without workload names.

The oracle is the only source of performance/eligibility. Pair features are a
regularized ranking model, not a correctness proof or a statistical certificate.
"""
from collections import defaultdict
from itertools import combinations
import random
import numpy as np


def features(candidates, pairwise=True):
    levels = [list(dict.fromkeys(c.values[i] for c in candidates))
              for i in range(len(candidates[0].values))]
    columns = [np.ones(len(candidates))]
    singles = []
    for i, values in enumerate(levels):
        axis = [np.array([float(c.values[i] == v) for c in candidates]) for v in values[1:]]
        singles.append(axis)
        columns.extend(axis)
    if pairwise:
        for i, j in combinations(range(len(levels)), 2):
            columns.extend(a*b for a in singles[i] for b in singles[j])
    return np.array(columns).T


def conservative(rows):
    values = [r['loss'] for r in rows]
    if not all(r['qualified'] for r in rows):
        return float('inf')
    return float(np.mean(values) + (max(values)-min(values))/2)


def rank_predictions(candidates, observed, pairwise=True):
    """Ridge mean and leverage bonus in reference-normalized time units."""
    x = features(candidates, pairwise)
    by_key = {c.key:i for i,c in enumerate(candidates)}
    base = next(iter(observed.values()))[0]['loss']
    xs, ys = [], []
    for key, rows in observed.items():
        for row in rows:
            xs.append(x[by_key[key]])
            # An ineligible candidate is not a fast deliverable candidate.
            ys.append(row['loss']/base if row['qualified'] else 2.0)
    xs, ys = np.array(xs), np.array(ys)
    ridge = np.eye(x.shape[1]) * .1
    ridge[0,0] = .001
    inv = np.linalg.inv(xs.T @ xs + ridge)
    beta = inv @ xs.T @ ys
    mean = x @ beta
    uncertainty = np.sqrt(np.maximum(0, np.sum((x @ inv)*x, axis=1)))
    return {c.key:(float(m),float(u)) for c,m,u in zip(candidates,mean,uncertainty)}


def search(candidates, reference, budget, query, seed=0, pairwise=True,
           beam_width=3, adaptive_repeat=True, propose=None):
    """query(key, repeat) returns loss, qualified and cost_s; at most two blocks.

    Optional proposer gets only public catalog, observations and model ranking.
    It returns one legal remaining key; errors are explicit, never silently fixed.
    """
    if not candidates or budget < 1 or beam_width < 1:
        raise ValueError('positive budget/beam and nonempty catalog required')
    by_key = {c.key:c for c in candidates}
    if len(by_key) != len(candidates) or reference not in by_key:
        raise ValueError('unique keys and a legal reference required')
    rng = random.Random(seed)
    shuffled = list(by_key); rng.shuffle(shuffled)
    tie = {k:i for i,k in enumerate(shuffled)}
    seen = defaultdict(list); trace = []

    def observe(key, reason):
        row = dict(query(key, len(seen[key])))
        if row['cost_s'] < 0 or not np.isfinite(row['loss']) or row['loss'] <= 0:
            raise ValueError('invalid oracle loss/cost')
        seen[key].append(row)
        trace.append(dict(key=key, repeat=len(seen[key])-1, reason=reason, **row))

    observe(reference, 'reference')
    while len(trace) < budget:
        ordered = sorted(seen, key=lambda k:(conservative(seen[k]),tie[k]))
        # Every fourth slot may confirm a close, singly measured contender.
        if adaptive_repeat and len(trace)%4 == 3:
            eligible = [k for k in ordered if np.isfinite(conservative(seen[k]))]
            if eligible:
                best = conservative(seen[eligible[0]])
                close = [k for k in eligible if len(seen[k])<2 and conservative(seen[k])<=best*1.02]
                if close:
                    observe(close[0], 'close_candidate_repeat'); continue
        remaining = [c for c in candidates if c.key not in seen]
        if not remaining: break
        preds = rank_predictions(candidates, seen, pairwise)
        beam = ordered[:beam_width]
        local = [c for c in remaining if any(sum(a!=b for a,b in zip(c.values,by_key[k].values))<=2 for k in beam)]
        pool = remaining if len(trace)%3 == 0 or not local else local
        # Broad joint changes remain possible even after a harmful single change.
        ranked = sorted(pool,key=lambda c:(preds[c.key][0]-.1*preds[c.key][1],tie[c.key]))
        key = ranked[0].key
        if propose is not None:
            key = propose(candidates,dict(seen),[c.key for c in ranked],preds)
            if key not in {c.key for c in pool}:
                raise ValueError('proposer returned candidate outside the shared proposal pool')
        observe(key, 'joint_model' if propose is None else 'agent_joint_proposal')
    qualified = [k for k in seen if np.isfinite(conservative(seen[k]))]
    selected = min(qualified,key=lambda k:(conservative(seen[k]),tie[k])) if qualified else None
    return dict(selected=selected,trace=trace,cost_s=sum(r['cost_s'] for r in trace),
                distinct=len(seen),queries=len(trace))
