"""Planner: choose the serving plan from measured costs, the period and the age budget.

A plan must suit both the backend and the program. It is offered only if the
backend has the operations it needs and it still runs every stage the analyzer
marks Keep. On a request-level backend a plan may drop a frame only if the
dropped call runs no Keep work; splitting the history update from the
trajectory needs ingest/generate/advance.
"""
from .analyzer import future_states, keep_stages

SPLIT = frozenset({'ingest', 'generate', 'advance'})


def candidate_plans(cadences=(1, 2, 4, 8, 16)):
    return ([dict(policy='every-m', m=m) for m in cadences]
            + [dict(policy='ingestion-first'), dict(policy='latest-ready')])


def name(plan):
    return f"every-{plan['m']}" if plan['policy'] == 'every-m' else plan['policy']


def allowed(plan, ops, spec):
    keep = keep_stages(spec)
    history = bool(future_states(spec))
    split = SPLIT <= set(ops)
    drops = plan['policy'] == 'latest-ready' or (plan['policy'] == 'every-m' and plan['m'] > 1 and not split)
    if plan['policy'] == 'ingestion-first' and not split:
        return False, 'needs ingest/generate/advance'
    if drops and keep:
        return False, f"would skip Keep stages {sorted(keep)}"
    if plan['policy'] == 'latest-ready' and history:
        return False, 'drops history updates'
    return True, ''


def simulate(plan, ops, costs, period_ms, frames):
    """Event-driven replay of one plan; returns [(source_ms, publish_ms)] and the work per input.

    costs: dict(call=[ms...]) for request-level backends, or dict(update=[ms], trajectory=[ms])
    for split backends; lists are reused cyclically.
    """
    pick = lambda xs, i: xs[i % len(xs)]
    sources = [i * period_ms for i in range(frames)]
    # a frame reaches the GPU after its CPU preparation, which runs ahead in its own worker
    prep = costs.get('prepare') or [0.0]
    arrivals, cpu = [], 0.0
    for i, s in enumerate(sources):
        cpu = max(cpu, s) + pick(prep, i)
        arrivals.append(cpu)
    pubs, free, work = [], 0.0, 0.0
    if SPLIT <= set(ops):
        i = 0
        while i < frames:
            start = max(free, arrivals[i])
            t = start + pick(costs['update'], i)
            work += pick(costs['update'], i)
            want = (i % plan.get('m', 1) == 0) if plan['policy'] == 'every-m' else (
                not (i + 1 < frames and arrivals[i + 1] <= t)) if plan['policy'] == 'ingestion-first' else True
            if want:
                t += pick(costs['trajectory'], i)
                work += pick(costs['trajectory'], i)
                pubs.append((sources[i], t))
            free, i = t, i + 1
        return pubs, work / frames
    if plan['policy'] == 'latest-ready':
        i, n = 0, 0
        while i < frames:
            start = max(free, arrivals[i])
            ready = [j for j in range(i, frames) if arrivals[j] <= start]
            j = ready[-1] if ready else i
            t = start + pick(costs['call'], n)
            work += pick(costs['call'], n)
            pubs.append((sources[j], t))
            free, i, n = t, j + 1, n + 1
        return pubs, None                      # never queues
    m = plan.get('m', 1)
    for n, i in enumerate(range(0, frames, m)):
        start = max(free, arrivals[i])
        free = start + pick(costs['call'], n)
        work += pick(costs['call'], n)
        pubs.append((sources[i], free))
    return pubs, work / frames


def coverage(pubs, budget_ms, end_ms):
    """Share of [first publish, end) during which the held trajectory is at most budget_ms old."""
    if not pubs:
        return 0.0
    pubs = sorted(pubs, key=lambda p: p[1])
    good = 0.0
    for j, (s, p) in enumerate(pubs):
        nxt = pubs[j + 1][1] if j + 1 < len(pubs) else end_ms
        good += max(0.0, min(nxt, s + budget_ms) - p)
    span = end_ms - pubs[0][1]
    return good / span if span > 0 else 0.0


def choose(spec, ops, costs, period_ms, budget_ms, frames=64, plans=None):
    rows = []
    for plan in plans or candidate_plans():
        ok, why = allowed(plan, ops, spec)
        row = dict(plan=plan, name=name(plan), allowed=ok, reason=why)
        if ok:
            pubs, work = simulate(plan, ops, costs, period_ms, frames)
            end = max(frames * period_ms, max(p for _, p in pubs))
            cpu = sum(costs['prepare']) / len(costs['prepare']) if costs.get('prepare') else 0.0
            # CPU preparation overlaps the GPU and must meet the same bound on its own
            row.update(keeps_up=(work is None or work < period_ms) and cpu < period_ms,
                       work_ms_per_input=work, prepare_ms_per_input=cpu,
                       coverage=coverage(pubs, budget_ms, end), published=len(pubs))
        rows.append(row)
    feasible = [r for r in rows if r['allowed'] and r['keeps_up']]
    if not feasible:
        return dict(chosen=None, rows=rows, saturated='GPU: no allowed plan keeps up at this period')
    best = max(feasible, key=lambda r: (round(r['coverage'], 6), r['published']))
    return dict(chosen=best['plan'], rows=rows)
