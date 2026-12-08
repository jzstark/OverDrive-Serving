"""Recompute the evidence in paper order. Run from any directory."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / 'findings/streaming'
E = ROOT / 'evidence'
sys.path.insert(0, str(ROOT / 'scripts/streaming'))
from frame_program import analyze, instantiate
from minddrive_history_service_rules import coverage
from analyze_impromptu_trt_single import summarize


def read(path):
    return json.loads(path.read_text())


def motivation():
    by_age = defaultdict(list)
    for row in read(F / 'stale_plan_closed_loop_20261121/results.json')['rows']:
        by_age[row['age_ms']].append(row['scores']['score_composed'])
    for age, scores in sorted(by_age.items()):
        print(f'{age:4} ms   {len(scores)} routes   mean driving score {mean(scores):.2f}')
    for row in read(E / 'batching.json')['runs']:
        print(f"T={row['period_ms']} ms   batch {row['batch']}   B=4s coverage {row['coverage']['4000']:.1%}")
    certificate = read(ROOT / 'runs/streaming/interaction_20261103/numeric_certificate/certificate.json')
    for candidate in certificate['candidates']:
        print(f"SafeAuto {candidate['options']['precision']}: {candidate['failures']}/{certificate['n']} sampled groups; upper count {candidate['upper_count']}/{certificate['population']}")



def q1():
    bars = read(ROOT / 'figure_scripts/data/fig12_timings.json')['series']
    for name, blocks in read(E / 'q1_blocks.json').items():
        variants = defaultdict(list)
        for block in blocks:
            value = (block['drain_ms']/block['count'] if block['variant']=='optimized_pipe'
                     else mean((end-start)/1e6 for start,end in block['times_ns']))
            variants[block['variant']].append(value)
        series = [median(variants[k]) for k in ('native_serial','optimized_serial','optimized_pipe')]
        chart = next(v for k,v in bars.items() if k.replace(chr(10),' ') == name)
        assert all(abs(a-b)<1e-8 for a,b in zip(series,chart))
    for name, (base, single, stream) in bars.items():
        print(f"{name.replace(chr(10), ' '):21} {base:7.1f} -> {single:7.1f} ms",
              f" stream {stream:.1f} ms/input" if stream else " clip requests")
    pair = read(F / 'alpamayo_single_frame_20261130/summary.json')['pairs']['full_benchmark']['released']
    assert all(b['outputs_equal'] == b['trajectories'] == 89 for b in pair['blocks'])
    print(f"FlashDrive / selected: {pair['original']['total_ms']/pair['selected']['total_ms']:.2f}x")
    record_root = ROOT / 'runs/streaming/impromptu_trt_single_20261204'
    ids = [r['sample_id'] for r in read(E / 'impromptu_manifest.json')]
    assert len(set(ids)) == 171
    prepared = {}
    for arm, blocks in [('OverDrive', ['overdrive0','overdrive1']), ('trt',['trt0r1','trt1'])]:
        all_rows = []
        for b in blocks:
            rows = [json.loads(line) for line in (record_root / b / 'rows.jsonl').read_text().splitlines()]
            assert [r['sample_id'] for r in rows] == ids
            all_rows.extend(rows)
        stats = summarize(all_rows)
        assert not stats['deviations'] and not stats['parse_failures']
        prepared[arm] = stats['ready_to_trajectory_mean_ms']
        print(f"{arm}: {prepared[arm]:.1f} ms prepared, {stats['mean_ms']:.1f} ms JPEG, {len(all_rows)} requests")
    vllm = read(E / 'impromptu_vllm.json')['summary']
    print(f"TRT ratio {prepared['trt']/prepared['OverDrive']:.2f}x; tuned vLLM ratio {vllm['ngram']['mean_ms']/vllm['selected']['mean_ms']:.2f}x")


def q2():
    for path in sorted((ROOT / 'scripts/streaming/program_descriptions').glob('*.json')):
        program = read(path)
        result = analyze(program)
        catalog = instantiate(program)
        print(f"{path.stem:10} kept={result['retained_stages']}   candidate catalog={len(catalog['candidates'])}/{catalog['raw_count']}")
    gate_rows = [json.loads(line) for line in (E / 'simlingo_gate.jsonl').read_text().splitlines()]
    assert len(gate_rows) == 96 and all(r['exact'] == 8 for r in gate_rows)
    print('SimLingo split tool space:', read(F / 'simlingo_split_20261205/summary.json')['gate'])


def q3():
    streams = read(E / 'minddrive_streams.json')
    for run in streams:
        s = run['summary']
        score = coverage(run['rows'], s['period_ms'] * 10**6, s['offered'], 300_000_000, 10**9)
        assert abs(score - s['coverage']['300']['after_1s']) < 1e-10
        if s['period_ms'] == 150 and s['build'] == 'qualified' and s['rule'] in ('ordinary','latest','ingest_first'):
            print(f"MindDrive start {s['start']} {s['rule']:13} coverage={score:.1%} exact={s['exact_vs_full']}/{s['generated']}")
    for start in read(F / 'history_confirmation_20261107.json')['starts']:
        plans = {f['rule']:f for f in start['flows']}
        for plan, budget in [('every2','400'), ('ingest_first','500')]:
            sel, baseline = plans[plan], plans['latest']
            pp = 100 * (sel['summary']['budgets'][budget]['all'] - baseline['summary']['budgets'][budget]['all'])
            print(f"Alpamayo start {start['start']} {plan}: {pp:+.1f} pp vs latest; own {sel['own']['n']} targets, max {100*sel['own']['max_xy_m']:.2f} cm")


def q4():
    from g0_full_space import counts
    domain = counts()
    assert domain['tagged_union']['raw'] == read(F / 'g0_full_space_20261113/counts.json')['tagged_union']['raw']
    print('Raw domain:',domain['tagged_union']['raw'])
    with (F / 'h0_search_curves_20261116/queries.csv').open() as f:
        last = {r['method']:r for r in csv.DictReader(f)}
    for m,r in last.items():
        print(f"{m}: {r['query']} queries, {float(r['cumulative_query_cost_s'])/3600:.2f} h, best dev {float(r['best_development_ms']):.1f} ms")
    by_key = defaultdict(list)
    for r in read(E / 'safeauto_timing.json'):
        by_key[r['key']].append(r['ms'])
    family = read(E / 'safeauto_members.json')
    census = read(E / 'safeauto_census.json')
    for k,members in family.items():
        r=census[k]
        assert len(by_key[k]) == 3 and r['evaluated'] == r['population'] == 107
        assert r['events'] == len(r['event_ids'])
        print(f"{','.join(members)}: {median(by_key[k]):.1f} ms   {r['events']}/107")
    for alpha in (0.01,0.025,0.05):
        eligible = [k for k in family if census[k]['events']/107 <= alpha]
        for group, test in [('OverDrive', lambda s:'overdrive' in s or 'strict' in s),
                            ('baseline',lambda s:'smac' in s or 'coordinate' in s)]:
            k = min((k for k in eligible if any(map(test,family[k]))),key=lambda k:median(by_key[k]))
            print(f"{alpha:.1%} {group}: {median(by_key[k]):.1f} ms ({census[k]['events']}/107)")
    first=defaultdict(list)
    for r in read(F / 'p2_first_delivery_20261111/results.json')['records']:
        first[r['method']].append(r['first']['cost_s'])
    print('Transfer, median seconds:', {k:round(median(v),1) for k,v in first.items()})


def q5():
    chart = read(ROOT / 'figure_scripts/data/fig17_costs.json')
    offline = defaultdict(list)
    for r in read(F / 'interaction_live_search_20261104.json')['searches']:
        if r['method'] == 'joint':
            offline[r['part'].lower()].append((r['search_s']+r['confirmation']['cost_s'])/60)
    for r in read(F / 'structure_p2_20261111_v2/analysis.json')['searches']:
        if r['method']=='reuse':
            offline['alpamayo'].append((r['query_s']+r['confirmation_cost_s'])/60)
    offline['simlingo']=[(r['search_s']+r['confirmation_s'])/60 for r in read(F/'simlingo_split_20261205/summary.json')['searches']]
    for name,v in chart['offline'].items():
        times=offline[name.lower()]
        assert abs(median(times)-median(v)) < 0.001
        print(f'{name}: offline {min(times):.2f}--{max(times):.2f} min')
    for name, pairs in read(E / 'dispatch_timestamps.json').items():
        delta=[]
        for pair in pairs:
            assert [r['index'] for r in pair['serial']] == [r['index'] for r in pair['pipe']]
            waits={}
            for arm,rows in pair.items():
                waits[arm]=mean((b['model_start_ns']-max(a['publish_ns'],b['prepare_end_ns']))/1000 for a,b in zip(rows,rows[1:]))
            delta.append(waits['pipe']-waits['serial'])
        assert abs(median(delta)-median(chart['online'][name])) < 1e-8
        print(f'{name}: online {median(delta):.1f} us/frame ({len(delta)} paired starts)')


if __name__ == '__main__':
    experiments = {f.__name__:f for f in (motivation,q1,q2,q3,q4,q5)}
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment',nargs='?',default='all',choices=['all',*experiments])
    key=parser.parse_args().experiment
    for name,run in experiments.items():
        if key in ('all',name):
            print('\n'+name.upper())
            run()
