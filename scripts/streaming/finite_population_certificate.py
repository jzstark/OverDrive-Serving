"""Exact one-sided risk bound for a frozen finite pool, sampled without replacement."""
from math import comb


def lower_tail(population, failures, draws, observed):
    lo = max(0, draws - population + failures)
    hi = min(observed, failures, draws)
    return sum(comb(failures, k) * comb(population-failures, draws-k)
               for k in range(lo, hi+1)) / comb(population, draws)


def upper_count(population, draws, observed, beta=.05):
    if not (0 <= observed <= draws <= population and population > 0 and 0 < beta < 1):
        raise ValueError('invalid finite population experiment')
    # Invert the lower-tail test. Include equality for conservative coverage.
    lo, hi = observed, population - draws + observed
    while lo < hi:
        mid = (lo + hi + 1)//2
        if lower_tail(population, mid, draws, observed) >= beta:
            lo = mid
        else:
            hi = mid-1
    return lo
