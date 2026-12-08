"""Summarize full-call paired measurements and the package's own search/qualification records."""
import hashlib
import json
import math
import statistics

from alpamayo_single_frame_search import OUT, ROOT, save

FINDINGS = ROOT / 'findings/streaming/alpamayo_single_frame_20261130'


def read(path):
    return json.loads(path.read_text())


def evidence(path):
    return dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def compare(reference, candidate):
    a, b = reference['outputs'], candidate['outputs']
    assert [r['frame'] for r in a] == [r['frame'] for r in b]
    def points(row):
        xyz = row['data']['xyz']
        while isinstance(xyz[0][0], list):
            xyz = xyz[0]
        return [p[:2] for p in xyz]
    distances = [math.dist(px, py) for x, y in zip(a, b, strict=True)
                 for px, py in zip(points(x), points(y), strict=True)]
    return dict(targets=len(a), deviations=candidate['deviations'],
                bit_equal=sum((x['text'], x['data']) == (y['text'], y['data']) for x, y in zip(a, b)),
                text_equal=sum(x['text'] == y['text'] for x, y in zip(a, b)), max_xy_m=max(distances),
                original_ms=reference['latency_ms'], candidate_ms=candidate['latency_ms'])


def paired(path):
    r = read(path)
    a, b = r['paths']['0'], r['paths']['1']
    frames = r['measured_frames']
    assert all([row['frame'] for row in arm['rows']] == frames for arm in (a, b))
    assert list(map(int, r['input_checks'])) == frames
    exact = sum(x['result'] == y['result'] for x, y in zip(a['rows'], b['rows']))
    assert exact == r['exact'] and (a['history'] == b['history']) == r['history_exact']
    def timing(arm):
        return {k: statistics.mean(x[k] for x in arm['rows'])
                for k in ('total_ms', 'prepare_ms', 'model_ms')}
    out = dict(engine=r['engine'], block=r['block'], order=r['measured_order'],
                original=timing(a), selected=timing(b), trajectories=len(frames),
                processor_equal=sum(r['input_checks'].values()), outputs_equal=exact,
                final_history_equal=r['history_exact'], evidence=evidence(path))
    if 'waypoints' in a['rows'][0]:
        maxima = [max(math.dist(px, py) for px, py in zip(x['waypoints'], y['waypoints'], strict=True))
                  for x, y in zip(a['rows'], b['rows'], strict=True)]
        out['max_xy_m'] = max(maxima)
        out['contract_failures'] = [x['frame'] for x, y, m in zip(a['rows'], b['rows'], maxima, strict=True)
                                    if x['result']['text'] != y['result']['text'] or m > 0.05]
    return out


def main():
    s = read(OUT / 'search.json')
    q = read(OUT / 'qualification.json')
    assert s['shortlist'] == read(OUT / 'frozen.json')['shortlist'] == [q['delivered']['theta']]
    clips = {}
    for name, suffix in [('primary', ''), ('second', '_second_clip'), ('full_benchmark', '_full_benchmark')]:
        engines = ('released',) if name == 'full_benchmark' else ('released', 'repaired')
        clips[name] = {}
        for engine in engines:
            rows = [paired(OUT / f'pair_{engine}_{i}{suffix}.json') for i in range(2)]
            assert [r['order'] for r in rows] == [[0, 1], [1, 0]]
            arms = {arm: {k: statistics.mean(r[arm][k] for r in rows) for k in rows[0][arm]}
                    for arm in ('original', 'selected')}
            old, new = arms['original']['total_ms'], arms['selected']['total_ms']
            clips[name][engine] = dict(**arms, speedup=old / new, latency_reduction=1-new/old, blocks=rows)
    work = OUT / 'released_cli'
    d, cs, cq = [read(work / n) for n in ('delivery.json', 'search.json', 'fidelity.json')]
    core = dict(backend=d['backend'], factors=d['space']['factors'], queries=cs['queries'],
                search=compare(cs['reference'], cs['history'][1]), shortlist=cs['shortlist'],
                held=compare(cq['reference'], cq['rows'][0]), alpha=cq['alpha'],
                admitted=cq['rows'][0]['admitted'], selected=d['theta'], plan=d['plan'],
                installed=d['identity']['installed'], serve=read(work/'serve/report.json'))
    raw = ['preflight.json', 'frozen.json', 'search.json', 'qualification.json', 'second_clip/raw_identity.json',
           'released_cli/delivery.json', 'released_cli/search.json', 'released_cli/fidelity.json',
           'released_cli/service.json', 'released_cli/serve/report.json', 'released_cli/serve/published.jsonl']
    save(FINDINGS / 'summary.json', dict(
        upstream=read(ROOT/'runs/streaming/flashdrive_source_26265174/source_download.json'),
        torch_version=read(OUT/'pair_released_0.json')['torch_version'],
        device=read(OUT/'pair_released_0.json')['device'],
        repaired_search=compare(s['reference'], s['history'][1]),
        repaired_held=compare(q['reference'], q['rows'][0]),
        preflight=read(OUT/'preflight.json'), released_cli=core, pairs=clips,
        evidence=[evidence(OUT / f) for f in raw]))


if __name__ == '__main__':
    main()
