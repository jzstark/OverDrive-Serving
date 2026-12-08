"""Structure-guided search on development inputs, then a frozen shortlist.

Factors that touch a common stage form a group; the search measures each group's
legal combinations around the current best, fewest changes first, until the
query budget is spent. A configuration passes the development check if no
development input deviates from the original (and, for an exact-contract
configuration, the tokens match exactly).
"""


def passes(space, evaluator, row, reference):
    deviations = evaluator.deviations(row, reference)
    exact_ok = True
    if space.contract(row['theta']) == 'exact':
        ref = {o['frame']: o['tokens'] for o in reference['outputs']}
        exact_ok = all(o['tokens'] == ref[o['frame']] for o in row['outputs'])
    return deviations, (not deviations and exact_ok)


def search(space, evaluator, inputs, frames, budget, shortlist=3, log=print):
    conditions = dict(inputs=str(inputs), frames=list(frames))
    reference = evaluator.measure(space.original(), inputs, frames)
    if reference['status'] != 'ok':
        raise RuntimeError(f"the original program failed to run: {reference.get('failure')}")
    reference.update(passed=True, deviations=[], contract='exact')
    history = [reference]
    best = reference
    log(f"original {space.key(reference['theta'])}: {reference['latency_ms']:.1f} ms")
    for group in space.groups():
        for cfg in space.combos(group, best['theta']):
            if evaluator.queries >= budget:
                break
            if space.failed(cfg, conditions):
                continue
            row = evaluator.measure(cfg, inputs, frames)
            row['contract'] = space.contract(cfg)
            if row['status'] != 'ok':
                space.record_failure(cfg, conditions, row['failure']['kind'])
                row['passed'] = False
                log(f"query {evaluator.queries} {space.key(cfg)}: failed ({row['failure']['kind']})")
            else:
                row['deviations'], row['passed'] = passes(space, evaluator, row, reference)
                log(f"query {evaluator.queries} {space.key(cfg)}: {row['latency_ms']:.1f} ms, "
                    f"{'pass' if row['passed'] else 'deviates on ' + str(row['deviations'])}")
                if row['passed'] and row['latency_ms'] < best['latency_ms']:
                    best = row
            history.append(row)
    passed = sorted((r for r in history if r['passed'] and r is not reference),
                    key=lambda r: r['latency_ms'])
    frozen = [r['theta'] for r in passed[:shortlist]]
    return dict(reference=reference, history=history, shortlist=frozen, queries=evaluator.queries)
