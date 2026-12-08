"""Experiment B serving rules and metrics; pure Python so the CPU tests need no model.

A rule decides, whenever the GPU is free, which arrived input to take next and whether the
step after its history update also generates a result.
"""

RULES = ('ordinary', 'latest', 'every2', 'every3', 'every4', 'ingest_first')


def interval(rule):
    return int(rule[5:]) if rule.startswith('every') else 1


def take(rule, arrived, taken):
    """Return (index to process, indices dropped from history) or (None, []) when nothing waits.

    arrived: count of inputs whose arrival time has passed; taken: inputs already consumed or dropped.
    """
    if taken >= arrived:
        return None, []
    if rule == 'latest':
        return arrived - 1, list(range(taken, arrived - 1))
    return taken, []


def generate(rule, position, waiting, last):
    """position: index in the offered stream; waiting: another input has arrived and waits."""
    if rule in ('ordinary', 'latest') or last:
        return True
    if rule == 'ingest_first':
        return not waiting
    return position % interval(rule) == 0


def minimum_interval(update_ms, generate_ms, period_ms):
    """Smallest every-m that keeps up (A + G/m < T); None when updates alone fill the period."""
    if update_ms >= period_ms:
        return None
    return int(generate_ms // (period_ms - update_ms)) + 1


def coverage(rows, period_ns, count, budget_ns, trim_ns=0):
    """Fraction of the observation window during which the held result is at most budget old."""
    end = count * period_ns
    points = sorted((r['publish_ns'], r['source_ns']) for r in rows if r['generated'])
    good = 0
    for j, (published, source) in enumerate(points):
        until = points[j + 1][0] if j + 1 < len(points) else end
        left = max(trim_ns, published)
        right = min(end, until, source + budget_ns)
        good += max(0, right - left)
    return good / (end - trim_ns)


def simulate(rule, count, period_ms, update_ms, generate_ms):
    """Event model of one stream with fixed stage costs; used by the CPU tests and the pilot check."""
    now, taken, rows = 0.0, 0, []
    while taken < count:
        arrived = min(count, int(now // period_ms) + 1)
        index, dropped = take(rule, arrived, taken)
        if index is None:
            now = arrived * period_ms
            continue
        taken = index + 1
        start = now
        now += update_ms
        waiting = taken < min(count, int(now // period_ms) + 1)
        gen = generate(rule, index, waiting, taken == count)
        if gen:
            now += generate_ms
        rows.append(dict(index=index, dropped=dropped, source_ns=int(index * period_ms * 1e6),
                         start_ns=int(start * 1e6), publish_ns=int(now * 1e6), generated=gen))
    return rows
