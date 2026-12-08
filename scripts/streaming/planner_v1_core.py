"""Budgeted measured selection with artifact reuse and fallible stage ranking.

No workload names or hidden table scores. Predictions never grant eligibility.
Worst repeated observation is a conservative heuristic, not a confidence bound.
"""
import math
import random
from statistics import mean


def select(candidates, reference, budget, query, predict, epsilon, seed=0):
    if not candidates or budget < 1 or epsilon < 0:
        raise ValueError('nonempty eligible candidates, positive budget and epsilon required')
    by_key = {c.key: c for c in candidates}
    if len(by_key) != len(candidates) or reference not in by_key:
        raise ValueError('candidate identity/reference')
    order = list(by_key)
    random.Random(seed).shuffle(order)
    rank = {key:i for i,key in enumerate(order)}
    samples, trace = {}, []

    def observe(key):
        observation = query(key, len(samples.get(key, [])))
        if not math.isfinite(observation['value']):
            raise ValueError('nonfinite observation')
        samples.setdefault(key, []).append(observation)
        trace.append(dict(candidate=key, artifact=by_key[key].artifact, **observation))

    observe(reference)
    while len(trace) < budget:
        artifacts = {by_key[key].artifact for key in samples}
        unseen = [c for c in candidates if c.key not in samples]
        new_artifact = [c for c in unseen if c.artifact not in artifacts]
        # Give each artifact a runtime-matched anchor; no premature artifact pruning.
        if new_artifact:
            current = by_key[reference]
            c = min(new_artifact, key=lambda c: (sum(a != b for a,b in zip(c.values,current.values)),rank[c.key]))
            observe(c.key)
            continue
        best = min(samples, key=lambda k: (max(s['value'] for s in samples[k]),rank[k]))
        center = mean(s['value'] for s in samples[best])
        # A single observation has unknown variance, even far from the incumbent.
        repeat = [k for k in samples if len(samples[k]) < 2]
        if repeat and (not unseen or len(trace) % 2 == 0):
            key = min(repeat, key=lambda k: (min(s['value'] for s in samples[k]) > center+epsilon,
                      len(samples[k]), min(s['value'] for s in samples[k]),rank[k]))
            observe(key)
        elif unseen:
            estimates = {c.key:predict(c, samples) for c in unseen}
            # Unknown predictions are explored, not treated as poor scores.
            c = min(unseen, key=lambda c: (estimates[c.key] is not None,
                    estimates[c.key] if estimates[c.key] is not None else 0,rank[c.key]))
            observe(c.key)
        else:
            break
    selected = min(samples, key=lambda k: (max(s['value'] for s in samples[k]),rank[k]))
    return dict(selected=selected, trace=trace, observations=samples,
                rule='minimize worst observed loss; not a statistical bound')
