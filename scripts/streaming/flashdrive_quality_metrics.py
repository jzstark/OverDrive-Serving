"""Clip-level development quality statistics; no frame-level pseudo-replication."""
import math
import random
from statistics import mean


def ade_xy(prediction,truth):
    if not prediction or len(prediction)!=len(truth):
        raise ValueError('matched nonempty trajectory required')
    if not all(math.isfinite(v) for row in prediction+truth for v in row):
        raise ValueError('nonfinite trajectory')
    return mean(math.hypot(p[0]-t[0],p[1]-t[1]) for p,t in zip(prediction,truth))


def clip_gate(deltas, expected=10,seed=2711,confidence=.95):
    if len(deltas)!=expected or not all(math.isfinite(x) for x in deltas):
        raise ValueError('all registered finite clip deltas required')
    if not 0<confidence<1:raise ValueError('confidence must lie between zero and one')
    rng=random.Random(seed)
    means=sorted(mean(rng.choices(deltas,k=len(deltas))) for _ in range(10000))
    upper=means[math.ceil(confidence*len(means))-1]
    return dict(mean_delta_m=mean(deltas),**{f'upper_one_sided_{100*confidence:g}_m':upper},
        development_screen_pass=upper<=.10,clip_count=len(deltas),bootstrap=10000,
        tolerance_m=.10,scope='development minADE noninferiority screen, not distribution equivalence or safety')
