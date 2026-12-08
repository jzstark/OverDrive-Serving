"""Qualifier: decide delivery from the frozen shortlist, unseen inputs and alpha.

With the whole unseen population measured, the deviation fraction is exact.
With a uniform sample without replacement, a candidate is admitted only if an
upper confidence bound on its deviation fraction is within alpha; the bounds
hold simultaneously for the shortlist (Bonferroni), so choosing the fastest
admitted candidate after seeing the results keeps the guarantee.
"""
from math import comb


def upper_bound(k, n, N, beta):
    """Largest deviation count M in a population of N consistent with k deviations in a sample of n."""
    best = k
    for M in range(k, N - (n - k) + 1):
        tail = sum(comb(M, i) * comb(N - M, n - i) for i in range(0, k + 1)) / comb(N, n)
        if tail >= beta:
            best = M
        else:
            break
    return best


def qualify(evaluator, shortlist, original, inputs, unseen, alpha, population=None, beta=0.05, log=print):
    reference = evaluator.measure(original, inputs, unseen)
    if reference['status'] != 'ok':
        raise RuntimeError('the original program failed on unseen inputs')
    targets = [o['frame'] for o in reference['outputs']]
    n = len(targets)
    if not n:
        raise ValueError('the unseen inputs must include targets after warm-up')
    population = n if population is None else population
    if population < n:
        raise ValueError('more measured targets than the declared population')
    rows = []
    for theta in shortlist:
        row = evaluator.measure(theta, inputs, unseen)
        if row['status'] == 'ok' and [o['frame'] for o in row['outputs']] == targets:
            dev = evaluator.deviations(row, reference)
            bound = len(dev) if n == population else upper_bound(len(dev), n, population, beta / len(shortlist))
            row.update(deviations=dev, deviation_fraction=bound / population, admitted=bound / population <= alpha)
            log(f"unseen {evaluator.backend_cls.name} {theta}: {len(dev)}/{n} deviate, "
                f"{'admitted' if row['admitted'] else 'rejected'} at alpha={alpha}")
        else:
            row['admitted'] = False
        rows.append(row)
    admitted = [r for r in rows if r['admitted']]
    delivered = min(admitted, key=lambda r: r['latency_ms']) if admitted else dict(reference, admitted=True)
    return dict(alpha=alpha, population=population, reference=reference, rows=rows, delivered=delivered)
