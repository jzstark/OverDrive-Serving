"""Finite tool instantiation from declared program facts; no model-name rules.

Facts are adapter declarations, not automatically proven program properties.
Generated candidates still require measured output/state qualification.
"""
from dataclasses import dataclass
from itertools import product

from planner_v0_core import Candidate


@dataclass(frozen=True)
class Tool:
    key: str
    family: str
    choices: tuple
    requires: tuple = ()
    dependencies: tuple = ()
    contract_target: str = 'exact'


def instantiate(tools, facts):
    if len({t.key for t in tools}) != len(tools):
        raise ValueError('duplicate tool')
    accepted, rejected = [], []
    for values in product(*[(None,)+t.choices for t in tools]):
        enabled = {t.key: v for t, v in zip(tools, values) if v is not None}
        reasons = []
        for t in tools:
            if t.key not in enabled:
                continue
            reasons += [t.key+': missing fact '+r for r in t.requires if facts.get(r) is not True]
            reasons += [t.key+': requires tool '+r for r in t.dependencies if r not in enabled]
        key = '+'.join(k+'='+str(v) for k,v in enabled.items()) or 'native'
        row = dict(key=key, options=enabled, values=list(values), contract_target='numeric' if any(
            t.contract_target == 'numeric' for t in tools if t.key in enabled) else 'exact',
            qualification='unmeasured', cost=dict(cold_build_s=None, restore_s=None, warmup_s=None))
        if reasons:
            rejected.append(dict(**row, reasons=reasons))
        else:
            accepted.append(row)
    return accepted, rejected


def selector_candidates(rows):
    return [Candidate(r['key'], tuple(r['values']), r.get('artifact', r['key']),
                      r['key']=='native') for r in rows]


class ScopedMemo:
    """Cache a declared pure computation, invalidated at each request/version."""
    def __init__(self):
        self.values = {}
        self.hits = self.misses = 0

    def begin(self, version):
        self.version = version
        self.values.clear()
        self.hits = self.misses = 0

    def get(self, key, compute):
        if key not in self.values:
            self.values[key] = compute()
            self.misses += 1
        else:
            self.hits += 1
        return self.values[key]
