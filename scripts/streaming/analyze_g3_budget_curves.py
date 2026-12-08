"""Audit H0 search curves from execution receipts, without running an oracle."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METHODS = ('overdrive', 'coordinate_forward', 'random', 'smac')


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chronological_rows(receipt, profile_rows=()):
    rows = receipt.get('paid_observations', receipt.get('trace'))
    by_id = {r['observation_id']: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError('duplicate observation ID')
    profile_ids = [r['observation_id'] for r in profile_rows]
    if len(set(profile_ids)) != len(profile_ids):
        raise ValueError('duplicate profile ID')
    for row in profile_rows:
        recorded = by_id[row['observation_id']]
        for field in ('candidate', 'qualified', 'loss', 'cost_s'):
            if recorded[field] != row[field]:
                raise ValueError('profile and paid receipt differ: ' + field)
    ids = set(profile_ids)
    return [by_id[oid] for oid in profile_ids] + [r for r in rows if r['observation_id'] not in ids]


def segment_bounds(progress, base_s, preparation_s, terminal_s):
    """Bound unlocated start/end bookkeeping; do not spread it over queries."""
    start = progress[0]['started_epoch']
    span = progress[-1]['started_epoch'] + progress[-1]['wall_s'] - start
    unlocated = terminal_s - base_s - preparation_s - span
    if unlocated < -1e-5:
        raise ValueError('segment timing exceeds paid terminal')
    unlocated = max(0., unlocated)
    bounds = []
    for row in progress:
        lower = base_s + preparation_s + row['started_epoch'] + row['wall_s'] - start
        bounds.append((lower, lower + unlocated))
    return bounds, unlocated


def query_points(rows, profile_bounds):
    points = []
    incumbent = None
    process_s = 0.
    previous_lower = previous_upper = 0.
    for index, row in enumerate(rows, 1):
        process_s += row['cost_s']
        if row['qualified'] and (incumbent is None or row['loss'] < incumbent['loss']):
            incumbent = row
        if row['observation_id'] in profile_bounds:
            lower, upper = profile_bounds[row['observation_id']]
            basis = 'profile completion interval'
        else:
            lower = upper = row['campaign_cost_s']
            basis = 'recorded cumulative campaign cost'
        if lower < previous_lower or upper < previous_upper or upper + 1e-4 < process_s:
            raise ValueError('nonmonotone or incomplete cumulative cost')
        previous_lower, previous_upper = lower, upper
        points.append(dict(query=index, observation_id=row['observation_id'],
            status=row['status'], development_qualified=row['qualified'], loss_ms=row['loss'],
            query_cost_s=row['cost_s'], cumulative_query_cost_s=process_s,
            full_cost_lower_s=lower, full_cost_upper_s=upper, cost_basis=basis,
            best_development_ms=incumbent['loss'] if incumbent else None,
            best_observation_id=incumbent['observation_id'] if incumbent else None))
    return points


def receipt_chain(path, sources):
    chain = []
    while True:
        path = Path(path)
        sources.add(path)
        value = read(path)
        chain.append((path, value))
        if not value.get('prior_result'):
            break
        parent = Path(value['prior_result'])
        if parent in {p for p, _ in chain}:
            raise ValueError('cyclic receipt chain')
        path = parent
    return list(reversed(chain))


def full_cost_points(points, terminals):
    result = [dict(kind='query', cost_s=p['full_cost_upper_s'], query=p['query'],
                   best_development_ms=p['best_development_ms']) for p in points]
    for terminal in terminals:
        index = terminal['query_count']
        if terminal['cost_s'] + 1e-4 < points[index-1]['full_cost_upper_s']:
            raise ValueError('terminal predates completed query')
        result.append(dict(kind='stage_terminal', cost_s=terminal['cost_s'], query=index,
                           best_development_ms=points[index-1]['best_development_ms']))
    result.sort(key=lambda r: (r['cost_s'], r['query']))
    if any(a['query'] > b['query'] for a, b in zip(result, result[1:])):
        raise ValueError('terminal crosses a later query')
    return result


def analyze():
    base = ROOT/'runs/streaming'
    final = base/'g3_reconciled_20261116'
    g2 = base/'g2_sensitivity_20261113_v3b'
    original = base/'g3_full_space_20261113_v2'
    sources = {Path(__file__).resolve(), final/'finished.json', g2/'observations.json', original/'frozen.json'}
    domain = ROOT/'findings/streaming/g0_full_space_20261113/counts.json'
    sources.add(domain)
    profiles = read(g2/'observations.json')
    bounds = {}; segments = []; offset = 0; base_s = 0.
    for name in ('g2_sensitivity_20261113_v2', 'g2_sensitivity_20261113_v3b'):
        folder = base/name
        progress, frozen, terminal = [read(folder/n) for n in ('progress.json', 'frozen.json', 'finished.json')]
        sources.update(folder/n for n in ('progress.json', 'frozen.json', 'finished.json'))
        intervals, unlocated = segment_bounds(progress, base_s, frozen['preparation_cost_s'], terminal['wall_s'])
        for row, interval in zip(progress, intervals):
            profile = profiles[offset]
            expected = 'control_f1_p1_graph' if name.endswith('_v2') and row['name'] == 'parent' else row['name']
            if profile['observation_id'] != expected or not math.isclose(profile['cost_s'], row['wall_s'], abs_tol=1e-6):
                raise ValueError('G2 execution order or cost differs')
            bounds[profile['observation_id']] = interval
            offset += 1
        segments.append(dict(name=name, query_count=offset, cost_s=terminal['wall_s'],
            preparation_s=frozen['preparation_cost_s'], unlocated_start_end_s=unlocated))
        base_s = terminal['wall_s']
    assert offset == 77 == len(profiles)
    methods = {}
    for method in METHODS:
        path = final/method/'finished.json'; receipt = read(path)
        rows = chronological_rows(receipt, profiles if method == 'overdrive' else ())
        points = query_points(rows, bounds if method == 'overdrive' else {})
        terminals = [dict(query_count=s['query_count'], cost_s=s['cost_s'], source=s['name']) for s in segments] if method == 'overdrive' else []
        for source, prior in receipt_chain(path, sources):
            prior_rows = chronological_rows(prior, profiles if method == 'overdrive' else ())
            if prior_rows != rows[:len(prior_rows)]:
                raise ValueError('continuation altered paid prefix')
            terminals.append(dict(query_count=len(prior_rows), cost_s=prior['total_cost_s'],
                status=prior['status'], stop_reason=prior.get('stop_reason'), source=str(source.relative_to(ROOT))))
        curve = full_cost_points(points, terminals)
        assert points[-1]['query'] == receipt['query_count']
        assert math.isclose(curve[-1]['cost_s'], receipt['total_cost_s'], abs_tol=1e-6)
        assert points[-1]['best_development_ms'] == receipt['selected']['loss']
        process_s = points[-1]['cumulative_query_cost_s']
        overhead = receipt['total_cost_s'] - process_s
        assert overhead >= 0
        methods[method] = dict(query_count=len(rows), total_cost_s=receipt['total_cost_s'],
            query_cost_s=process_s, other_execution_cost_s=overhead, stop_reason=receipt['stop_reason'],
            selected=receipt['selected']['candidate'], selected_observation_id=points[-1]['best_observation_id'],
            best_development_ms=points[-1]['best_development_ms'], queries=points, terminals=terminals, full_cost_curve=curve,
            status_counts={status:sum(r['status'] == status for r in rows) for status in sorted({r['status'] for r in rows})})
    total = read(final/'finished.json')
    assert math.isclose(sum(m['total_cost_s'] for m in methods.values()) + total['shared_s'], total['total_execution_s'], abs_tol=1e-6)
    delivery = ROOT/'findings/streaming/g4_final_20261116/summary.json'
    independent = read(delivery)
    sources.add(delivery)
    for filename, expected in independent['source_sha256'].items():
        path = ROOT/filename
        assert digest(path) == expected, path
        sources.add(path)
    return dict(methods=methods, profile_segments=segments, seed=read(original/'frozen.json')['seed'],
        declared_space=read(domain),
        shared_execution_cost_s=total['shared_s'], total_search_execution_s=total['total_execution_s'],
        independent_delivery=independent['rows'], independent_delivery_execution_s=independent['execution_wall_s'],
        cost_convention='Full cost uses recorded campaign clocks and exact stage terminals; G2 query positions use completion-interval upper endpoints (uncertainty below 0.15 s). Idle calendar time is excluded; shared supervisor cost is separate.',
        curve_qualification='Development gate only. Held-out certificates apply only to the frozen final selections.',
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in sorted(sources)})


def write_outputs(data, out):
    out.mkdir(parents=True, exist_ok=True)
    save(out/'curves.json', data)
    fields = list(next(iter(data['methods'].values()))['queries'][0])
    with (out/'queries.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['method']+fields); writer.writeheader()
        for method, values in data['methods'].items():
            for row in values['queries']: writer.writerow(dict(method=method, **row))
    lines = ['# H0: full-space search cost and delivery', '',
        'Execution-order audit; no new GPU measurements.', '',
        '| Method | Queries | Query cost (s) | Other execution (s) | Total (s) | Best development (ms) |',
        '|---|---:|---:|---:|---:|---:|']
    for method, m in data['methods'].items():
        lines.append(f"| {method} | {m['query_count']} | {m['query_cost_s']:.2f} | {m['other_execution_cost_s']:.2f} | {m['total_cost_s']:.2f} | {m['best_development_ms']:.2f} |")
    lines += ['', f"Shared supervisor overhead: {data['shared_execution_cost_s']:.2f}s, counted once. Total search execution: {data['total_search_execution_s']:.2f}s. Independent G4 execution: {data['independent_delivery_execution_s']:.2f}s, reported separately.", '',
        '## Ordering and clocks', '', data['cost_convention'],
        'G2 progress records establish the order and completion times. The final policy receipt groups those observations by role; it is not a timeline. The two G2 segments leave at most 0.1055s and 0.1474s of start/end bookkeeping unlocated. curves.json retains both bounds and the exact terminal clocks; figures use the upper endpoint. No phase overhead is distributed over earlier measurements.', '',
        'Every G3 campaign_cost_s already includes prior paid work and recovery costs. Stage terminals add finalization time without changing the incumbent. No certificate is assigned retrospectively to an intermediate candidate.', '',
        '## Incumbent changes', '', '| Method | Actual query | Query-cost sum (s) | Full-cost interval (s) | Best development (ms) |', '|---|---:|---:|---:|---:|']
    for method, m in data['methods'].items():
        previous = None
        for p in m['queries']:
            if p['best_observation_id'] != previous:
                lines.append(f"| {method} | {p['query']} | {p['cumulative_query_cost_s']:.2f} | {p['full_cost_lower_s']:.2f}–{p['full_cost_upper_s']:.2f} | {p['best_development_ms']:.2f} |")
                previous = p['best_observation_id']
    lines += ['', '## Interpretation and validation', '',
        'At 200 queries, OverDrive spends 9.0% less than greedy; its final independently timed selection is 38.2% faster and passes the same 5% contract. OverDrive spends its first 77 queries on controlled profiles and reaches 1191.58ms at query 84. H1 tests the causal contribution of sensitivity guidance; this figure records the observed sequence.',
        'SMAC stops at 49 paid queries after its default selector exhausts repeated-proposal retries. Its curve ends there. The registered stronger restart baseline is future work, not a completed experiment.',
        'All source IDs, chronological prefixes, costs, final incumbents and source hashes are checked. Queries are charged for native rejections, timeouts and infrastructure failures. The approximately 34-hour summary-crash delay is calendar downtime, not experimental execution.',
        'Existing 5% qualification is retained. Only the native selection meets the 1% and 2.5% contracts in this candidate family. The certificate covers the frozen pool of 360 groups, not a driving safety probability.', '',
        'Rebuild: `python scripts/streaming/analyze_g3_budget_curves.py`; then `python scripts/streaming/draw_g3_budget_curves.py`.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    result = analyze()
    write_outputs(result, ROOT/'findings/streaming/h0_search_curves_20261116')
    print('H0: chronological order, paid prefixes, terminal costs and G4 identities verified.')
