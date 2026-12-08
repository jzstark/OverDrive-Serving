"""Min-sum variable elimination on explicit costs and hard constraints.

The caller supplies all factor dependencies. This module does not infer that
hardware costs or output error are independent from a program's dataflow.
"""
from itertools import product
from math import prod


def assignments(domains, scope):
    return product(*(domains[k] for k in scope))


def elimination_shape(domains, scopes, order):
    if set(order)!=set(domains) or len(order)!=len(domains):
        raise ValueError('eliminate each variable exactly once')
    active = [set(s) for s in scopes]
    if set().union(*active) - set(domains):
        raise ValueError('unknown factor variable')
    trace = []
    for key in order:
        bucket = [s for s in active if key in s]
        union = set().union(*bucket) | {key}
        remain = union - {key}
        trace.append(dict(variable=key, joint_scope=sorted(union),
                          joint_entries=prod(len(domains[k]) for k in union),
                          message_scope=sorted(remain),
                          message_entries=prod(len(domains[k]) for k in remain)))
        active = [s for s in active if key not in s] + [remain]
    return dict(configurations=prod(map(len, domains.values())),
                input_factor_entries=sum(prod(len(domains[k]) for k in s) for s in scopes),
                evaluated_entries=sum(r['joint_entries'] for r in trace),
                largest_joint_entries=max((r['joint_entries'] for r in trace),default=1), trace=trace)


def minimize(domains, factors, order):
    """Factor=(ordered variable tuple, {value tuple: cost}); inf means forbidden."""
    shape = elimination_shape(domains, [s for s,_ in factors], order)
    active = [(tuple(s),dict(t)) for s,t in factors]
    for scope, table in active:
        if len(set(scope))!=len(scope) or set(table)!=set(assignments(domains,scope)):
            raise ValueError('complete nonduplicated factor table required')
    choices = []
    for key in order:
        bucket = [(s,t) for s,t in active if key in s]
        rest = tuple(sorted(set().union(*(set(s) for s,_ in bucket)) - {key}))
        message, back = {}, {}
        for values in assignments(domains, rest):
            point = dict(zip(rest,values)); best = None
            for option in domains[key]:
                point[key] = option
                value = sum(t[tuple(point[k] for k in s)] for s,t in bucket)
                if best is None or value < best[0]: best = (value,option)
            message[values], back[values] = best
        choices.append((key,rest,back))
        active = [(s,t) for s,t in active if key not in s] + [(rest,message)]
    total = sum(t[()] for _,t in active)
    if total == float('inf'):
        return dict(cost=total, assignment=None, shape=shape)
    result = {}
    for key,rest,back in reversed(choices):
        result[key] = back[tuple(result[k] for k in rest)]
    return dict(cost=total, assignment=result, shape=shape)


def profile_cover(domains, scopes, max_rows=1000):
    """Cover homogeneous local choice patterns by coloring co-occurrences.

    A run can expose many separately instrumented stages. Coverage is a design
    property, not evidence that those stages' costs depend only on these scopes.
    """
    choices = next(iter(domains.values()))
    if any(tuple(v)!=tuple(choices) for v in domains.values()):
        raise ValueError('this covering construction requires common choice domains')
    neighbors = {k:set() for k in domains}
    for scope in scopes:
        for k in scope: neighbors[k].update(set(scope)-{k})
    colors = {}
    for k in domains:
        used = {colors[n] for n in neighbors[k] if n in colors}
        colors[k] = next(i for i in range(len(domains)) if i not in used)
    width = max(colors.values())+1
    count = len(choices)**width
    if count>max_rows:
        return dict(colors=colors, colors_used=width, required_rows=count, rows=None)
    rows=[{k:pattern[color] for k,color in colors.items()} for pattern in product(choices,repeat=width)]
    return dict(colors=colors, colors_used=width, required_rows=count, rows=rows)
