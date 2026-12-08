"""Finite candidate search, independent of workloads and stored measurements.

Development prototype, not a model rewriter or a qualification authority.
"""
from dataclasses import dataclass
from itertools import combinations
import random


@dataclass(frozen=True)
class Candidate:
    key: str
    values: tuple
    artifact: str
    exact: bool


def eligible(candidates, purpose):
    if purpose not in ('exact_development', 'timing_screen'):
        raise ValueError(purpose)
    return [c for c in candidates if c.exact or purpose == 'timing_screen']


def tokens(candidate):
    axes = list(enumerate(candidate.values))
    return set(combinations(axes, 2)) if len(axes) > 1 else set(axes)


def recipe(candidates, reference, artifact_axes, name):
    """Explicit boundary recipes, with the same eligibility supplied as search."""
    if not candidates:
        return None
    if name == 'reference':
        return next((c for c in candidates if c.key == reference), None)
    base = next((c for c in candidates if c.key == reference), candidates[0])
    target = list(base.values)
    for i in range(len(target)):
        if name == 'minimum':
            target[i] = min(c.values[i] for c in candidates)
        elif name == 'maximum' or (name == 'artifact_max' and i in artifact_axes):
            target[i] = max(c.values[i] for c in candidates)
    return min(candidates, key=lambda c: (sum(a != b for a, b in zip(c.values, target)), c.values))


def search(candidates, reference, groups, budget, query, method, seed=0):
    """Minimize losses seen through query(key); no unqueried scores are accepted.

    Groups partition dimensions. Reference is a starting configuration, not the
    expert. Search cannot alter eligibility, period, contract or measurement scope.
    """
    if budget < 1:
        raise ValueError('positive query budget required')
    if not candidates:
        return dict(selected=None, queries=[], stopped='no_eligible_candidate')
    width = len(candidates[0].values)
    if sorted(i for g in groups for i in g) != list(range(width)):
        raise ValueError('groups must partition dimensions')
    if len({c.key for c in candidates}) != len(candidates):
        raise ValueError('duplicate candidate')
    shuffled = list(candidates)
    random.Random(seed).shuffle(shuffled)
    rank = {c.key: i for i, c in enumerate(shuffled)}
    start = next((c for c in candidates if c.key == reference), shuffled[0])
    seen, order = {}, []
    limit = min(budget, len(candidates))

    def observe(c):
        if c.key not in seen:
            if len(seen) >= limit:
                return False
            seen[c.key] = query(c.key)
            order.append(c.key)
        return True

    def best(pool):
        return min((c for c in pool if c.key in seen),
                   key=lambda c: (seen[c.key], order.index(c.key)))

    observe(start)
    stopped = 'budget_or_exhausted'
    if method in ('pair_cover', 'random'):
        while len(seen) < limit:
            todo = [c for c in candidates if c.key not in seen]
            if method == 'random':
                nxt = min(todo, key=lambda c: rank[c.key])
            else:
                measured = [c for c in candidates if c.key in seen]
                covered = set().union(*(tokens(c) for c in measured))
                artifacts = {c.artifact for c in measured}
                incumbent = best(measured)
                nxt = min(todo, key=lambda c: (-len(tokens(c) - covered),
                          c.artifact not in artifacts,
                          sum(a != b for a, b in zip(c.values, incumbent.values)), rank[c.key]))
            observe(nxt)
    elif method in ('forward', 'reverse', 'coordinate_forward', 'coordinate_reverse'):
        current = start
        axis_groups = list(reversed(groups)) if method.endswith('reverse') else groups
        revisit = method.startswith('coordinate_')
        while len(seen) < limit:
            old = current.key
            for group in axis_groups:
                neighbors = [c for c in candidates if all(
                    c.values[i] == current.values[i] for i in range(width) if i not in group)]
                for c in sorted(neighbors, key=lambda c: rank[c.key]):
                    if not observe(c):
                        break
                current = best(neighbors)
                if len(seen) >= limit:
                    break
            if not revisit or current.key == old:
                stopped = 'one_pass' if not revisit else 'no_point_improvement'
                break
    else:
        raise ValueError(method)
    return dict(selected=best(candidates).key, queries=order, stopped=stopped)
