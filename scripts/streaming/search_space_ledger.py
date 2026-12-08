"""CPU provenance and conditional-factor accounting for E0/E1.

Counts describe explicit domains. Local-table sizes are model storage costs,
not a certificate that complete-candidate measurements can be skipped.
"""
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import median
import numpy as np

from frame_program import analyze, instantiate, influence
from structure_search import decomposition

ROOT = Path(__file__).resolve().parents[2]
DESCRIPTIONS = ROOT/'scripts/streaming/program_descriptions'
OUT = ROOT/'findings/streaming/search_space_e0_20261112'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def enumeration(program):
    """Separate native applicability, semantic premises and inactive aliases."""
    decisions = analyze(program)['decisions']
    factors = program['factors']
    rows, kept = [], []
    counts = dict(raw=0, after_native=0, after_semantic=0, unique=0)
    for values in product(*(f['choices'] for f in factors)):
        opts = dict(zip((f['key'] for f in factors), values))
        row = dict(key='_'.join(map(str, values)) or 'native', options=opts,
                   values=list(values), native=[], semantic=[], equivalence=[])
        for index, rule in enumerate(program['constraints']):
            if all(opts[k] in vs for k,vs in rule['when'].items()) and not all(
                    opts[k] in vs for k,vs in rule['require'].items()):
                field = 'equivalence' if rule['kind']=='equivalence' else 'native'
                row[field].append(dict(rule=f'constraints/{index}', reason=rule['reason']))
        for i, factor in enumerate(factors):
            if values[i] == factor['choices'][0]:
                continue
            for j, need in enumerate(factor.get('requires_decisions', [])):
                if not any(all(d.get(k)==v for k,v in need.items()) for d in decisions):
                    row['semantic'].append(dict(rule=f'factors/{i}/requires_decisions/{j}', missing=need))
        counts['raw'] += 1
        if not row['native']:
            counts['after_native'] += 1
            if not row['semantic']:
                counts['after_semantic'] += 1
                if not row['equivalence']:
                    counts['unique'] += 1
                    kept.append(dict(key=row['key'], options=opts, values=list(values)))
        rows.append(row)
    # Same accepted candidates as the actual v1 rules, different accounting.
    assert {r['key'] for r in kept} == {r['key'] for r in instantiate(program)['candidates']}
    return dict(counts=counts, candidates=kept, ledger=rows, decisions=decisions)


def factor_accounting(program, candidates):
    result = decomposition(program)
    keys = [f['key'] for f in program['factors']]
    groups = result['groups']
    shared = [i for i in range(len(keys)) if sum(i in g for g in groups)>1]
    tables = [dict(factors=[keys[i] for i in g], entries=len({tuple(r['values'][i] for i in g)
              for r in candidates})) for g in groups]
    return dict(groups=tables, largest_group=max((t['entries'] for t in tables), default=0),
                local_entries=sum(t['entries'] for t in tables),
                boundaries=[keys[i] for i in shared],
                boundary_assignments=len({tuple(r['values'][i] for i in shared) for r in candidates}),
                shared_resource_hypotheses=influence(program),
                hard_performance_prunes=0,
                meaning='Conditional cost model; shared-resource and quality couplings require joint checks.')


def medium_programs():
    md = json.loads((DESCRIPTIONS/'minddrive.json').read_text())
    md['name'] = 'minddrive_medium'
    md['factors'][1]['choices'] = [0, 1, 3, 6]
    md['factors'] += [
        dict(key='torch_threads', choices=[24, 2],
             stages=[s['id'] for s in md['stages']], changes=['cpu_pool', 'host_submission'],
             requires_decisions=[], contract_target='numeric'),
        dict(key='opencv_threads', choices=[32, 1], stages=['prepare'], changes=['cpu_pool'],
             requires_decisions=[], contract_target='numeric')]
    md['execution_entry'] = 'scripts/streaming/medium_minddrive_job.py'
    md['binding_sources'] = dict(
        token='adapters/minddrive/execution.py::freeze_token_registration',
        camera='scripts/streaming/interaction_minddrive_job.py::program / ThreadPoolExecutor(max_workers); 0=serial, 1=single-worker control, 3=half cameras, 6=all cameras',
        half='scripts/streaming/interaction_minddrive_job.py::program / backbone.half',
        compile='scripts/streaming/interaction_minddrive_job.py::program / torch.compile(reduce-overhead)',
        torch_threads='scripts/streaming/minddrive_service_pair.py::main / 24 and 2; medium_minddrive_job sets pool before setup',
        opencv_threads='scripts/streaming/planner_locked_batch.py default 32; minddrive_period_probe.py --opencv-threads; 1=serial inner-pool control')
    imp = json.loads((DESCRIPTIONS/'impromptu.json').read_text())
    imp['name'] = 'impromptu_medium_alternative'
    imp['factors'][2]['choices'] = [0, 1, 2, 4, 8, 16, 32]
    imp['factors'][3]['choices'] = ['2_4', '2_8', '2_16', '4_8', '4_16', '8_16']
    imp['binding_sources'] = dict(
        precision='scripts/streaming/impromptu_engine_probe.py --quantization fp8 / default bf16',
        template='scripts/streaming/impromptu_engine_probe.py --template; frozen 63-token template',
        spec='scripts/streaming/impromptu_engine_probe.py --spec-tokens; log grid 1..32 plus native 0',
        window='scripts/streaming/impromptu_engine_probe.py --lookup-min/--lookup-max; six ordered pairs of 2,4,8,16')
    return md, imp


def cost_estimate(rows, options, reserve=20):
    """Build-aware historical projections, without looking at candidate latency."""
    strata = {}
    for compiled in (0, 1):
        costs = sorted(r['process_s'] for r in rows if int(r['candidate'].split('_')[-1])==compiled)
        strata[str(compiled)] = dict(n=len(costs), p50=median(costs), p90=costs[math.ceil(.9*len(costs))-1])
    estimates = {}
    for q in ('p50', 'p90'):
        table = 2*sum(strata[str(o['compile'])][q] for o in options)
        estimates[q+'_hours'] = (table + reserve*max(v[q] for v in strata.values()))/3600
    return dict(strata=strata, independent_blocks=2, reserved_processes=reserve,
                reserve_split='8 pilots + up to 12 confirmations, conservatively all compiled',
                **estimates, gpu_budget_hours=12,
                pilot_rule='Project using per-stratum max(pilot maximum, historical p90); include spent and 12 confirmations; stop before table if >12h.')


def development_residuals(program, table):
    """Historical data only; complete rows are diagnostics, never new E1 hints."""
    candidates = table['catalog']['candidates']
    groups = decomposition(program)['groups']
    columns = [np.ones(len(candidates))]
    for group in groups:
        patterns = sorted({tuple(r['values'][i] for i in group) for r in candidates})
        for pattern in patterns[1:]:
            columns.append(np.array([tuple(r['values'][i] for i in group)==pattern for r in candidates], dtype=float))
    x = np.array(columns).T
    records = {(r['candidate'], r['block']):r for r in table['rows']}
    a, b = [np.array([records[r['key'], block]['loss'] for r in candidates], dtype=float) for block in (0, 1)]
    valid = np.isfinite(a) & np.isfinite(b) & (a>0) & (b>0)
    x, a, b = x[valid], a[valid], b[valid]
    predicted = x@np.linalg.lstsq(x, a, rcond=None)[0]
    return dict(paired=len(a), fit_block=0, check_block=1,
        in_sample_median_relative_residual=float(np.median(abs(predicted-a)/a)),
        cross_start_median_relative_residual=float(np.median(abs(predicted-b)/b)),
        same_config_median_cross_start_change=float(np.median(abs(a-b)/a)),
        same_config_max_cross_start_change=float(np.max(abs(a-b)/a)),
        pair_order_disagreements=sum(bool((predicted[i]-predicted[j])*(b[i]-b[j])<0)
                                     for i in range(len(a)) for j in range(i)),
        pairs=len(a)*(len(a)-1)//2,
        scope='Existing developer table; fit uses complete old block, not a search-efficiency experiment.')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = list(DESCRIPTIONS.glob('*.json')) + [Path(__file__),
        ROOT/'scripts/streaming/frame_program.py', ROOT/'scripts/streaming/structure_search.py',
        ROOT/'scripts/streaming/structure_search_v2.py',
        ROOT/'scripts/streaming/interaction_minddrive_job.py',
        ROOT/'scripts/streaming/medium_minddrive_job.py',
        ROOT/'scripts/streaming/minddrive_period_probe.py',
        ROOT/'scripts/streaming/planner_locked_batch.py',
        ROOT/'scripts/streaming/impromptu_engine_probe.py',
        ROOT/'scripts/streaming/analyze_interaction_matrix.py',
        ROOT/'findings/streaming/interaction_campaign_20261103.json']
    existing = {}
    for path in sorted(DESCRIPTIONS.glob('*.json')):
        program = json.loads(path.read_text())
        result = enumeration(program)
        result['factors'] = factor_accounting(program, result['candidates'])
        existing[path.stem] = result
    md, imp = medium_programs()
    medium = {}
    for program in (md, imp):
        result = enumeration(program)
        result['factors'] = factor_accounting(program, result['candidates'])
        result['program'] = program
        medium[program['name']] = result
    costs = json.loads(sources[-1].read_text())['cost_audit']
    residuals = {}
    for name in ('minddrive', 'impromptu', 'safeauto'):
        path = ROOT/f'runs/streaming/interaction_20261103/{name}_table.json'
        sources.append(path)
        residuals[name] = development_residuals(json.loads((DESCRIPTIONS/(name+'.json')).read_text()), json.loads(path.read_text()))
    estimate = cost_estimate(costs['minddrive']['rows'], [r['options'] for r in medium[md['name']]['candidates']])
    manifest = dict(version='E0-20261112-v1', existing=existing, alternatives=medium,
                    selected=md['name'], selection_reason='CPU/GPU factor coverage and shared CPU-pool boundary; build-stratified budget fits 12h. No new outcomes used.',
                    cost_estimate=estimate, historical_residuals=residuals, hardware='RTX 4090 single GPU',
                    unbound_dimensions=['per-layer precision', 'per-stage arbitrary backends', 'trained draft model generation'],
                    source_sha256={str(p.relative_to(ROOT)):digest(p) for p in sources})
    constraints = dict(native=[dict(source=str(path.relative_to(ROOT)), index=i, **r)
                     for path in sorted(DESCRIPTIONS.glob('*.json'))
                     for i,r in enumerate(json.loads(path.read_text())['constraints']) if r['kind']!='equivalence'],
        equivalence=[dict(source='scripts/streaming/program_descriptions/impromptu.json/constraints/0',
                         reason='N-gram window is not passed when spec=0; all six windows map to the same native command.')],
        semantic=[dict(program=name, factor=f['key'], premises=f.get('requires_decisions', []))
                  for name,program in [(p.stem,json.loads(p.read_text())) for p in sorted(DESCRIPTIONS.glob('*.json'))]
                  for f in program['factors'] if f.get('requires_decisions')],
        performance='No dominance fixing or hard performance pruning is enabled.',
        runtime='OOM, build and behavioral failures discovered only by execution; charge measured discovery cost.')
    for name, data in [('space_manifest.json', manifest), ('constraint_sources.json', constraints),
                       ('minddrive_program.json', md)]:
        (OUT/name).write_text(json.dumps(data, indent=2)+'\n')
    print(json.dumps(dict(existing={k:v['counts'] for k,v in existing.items()},
        alternatives={k:dict(counts=v['counts'], groups=v['factors']['groups'],
                            boundaries=v['factors']['boundaries']) for k,v in medium.items()}, cost=estimate)))


if __name__ == '__main__':
    main()
