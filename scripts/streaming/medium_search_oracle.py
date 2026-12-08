"""Paid training-block oracle; the evaluator keeps the scoring block elsewhere."""
import copy
import math


class BudgetExhausted(Exception):
    pass


class TrainingOracle:
    def __init__(self, rows, *, block, query_limit, cost_limit_s):
        if query_limit < 1 or not math.isfinite(cost_limit_s) or cost_limit_s <= 0:
            raise ValueError('positive finite budget required')
        self._rows = {}
        for row in rows:
            if row['block'] != block:
                raise ValueError('scoring block must not enter training oracle')
            key = row['candidate']
            if key in self._rows:
                raise ValueError('duplicate process observation')
            cost = row['cost_s']
            if not math.isfinite(cost) or cost < 0:
                raise ValueError('invalid measured cost')
            self._rows[key] = copy.deepcopy(row)
        self.query_limit, self.cost_limit_s = query_limit, cost_limit_s
        self.trace, self.spent_s = [], 0.
        self._seen = set()

    def __call__(self, key, repeat=0):
        if repeat != 0 or key in self._seen:
            raise ValueError('no independent repeat in this block; cannot borrow scoring data')
        if len(self.trace)>=self.query_limit or self.spent_s>=self.cost_limit_s:
            raise BudgetExhausted('query or cost budget exhausted')
        row = copy.deepcopy(self._rows[key])
        remaining = self.cost_limit_s-self.spent_s
        if row['cost_s'] > remaining:
            self.trace.append(dict(key=key, cost_s=remaining, status='budget_censored', qualified=False))
            self.spent_s += remaining
            raise BudgetExhausted('query censored at common cost limit; no outcome exposed')
        self.spent_s += row['cost_s']
        self._seen.add(key)
        result = {k:row[k] for k in ('loss', 'qualified', 'cost_s', 'status', 'block')}
        self.trace.append(dict(key=key, **result))
        return result
