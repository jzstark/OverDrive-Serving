"""Exact time coverage of the result actually held by a consumer."""


def age_coverage(publications, *, start_ns, end_ns, budgets):
    """Integrate half-open intervals; no sampling and no removal of empty time.

    Publications are (delivery_ns, source_ns, eligible) in delivery order.
    Budgets are (effective_ns, maximum_age_ns); the first covers start_ns.
    Eligibility is supplied by the caller, never inferred from latency.
    """
    if end_ns <= start_ns or not budgets or budgets[0][0] > start_ns:
        raise ValueError("need a nonempty window and an initial budget")
    if any(b < 0 for _, b in budgets):
        raise ValueError("age budgets must be nonnegative")
    if any(a[0] >= b[0] for a, b in zip(budgets, budgets[1:])):
        raise ValueError("budget changes must be strictly ordered")
    if any(a[0] > b[0] for a, b in zip(publications, publications[1:])):
        raise ValueError("deliveries must be ordered")
    if any(source > delivery for delivery, source, _ in publications):
        raise ValueError("cannot publish a future observation")
    points = sorted({start_ns, end_ns}
                    | {t for t, _, _ in publications if start_ns < t < end_ns}
                    | {t for t, _ in budgets if start_ns < t < end_ns})
    source, eligible, pi, bi = None, False, 0, 0
    good = empty = longest = gap = 0
    for left, right in zip(points, points[1:]):
        while pi < len(publications) and publications[pi][0] <= left:
            _, candidate, flag = publications[pi]
            if source is None or candidate >= source:
                source, eligible = candidate, flag
            pi += 1
        while bi + 1 < len(budgets) and budgets[bi + 1][0] <= left:
            bi += 1
        passed = 0
        if source is None:
            empty += right - left
        elif eligible:
            passed = max(0, min(right, source + budgets[bi][1]) - left)
        good += passed
        if passed:
            longest = max(longest, gap)
            gap = right - left - passed
        else:
            gap += right - left
        longest = max(longest, gap)
    total = end_ns - start_ns
    return dict(duration_ns=total, covered_ns=good, empty_ns=empty,
                longest_gap_ns=longest, coverage=good / total)
