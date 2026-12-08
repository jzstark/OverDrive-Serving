"""Summarize fresh-process measurements in the same manifest order."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median, quantiles


def summarize(rows):
    times = [r['wall_ms'] for r in rows]
    label_errors = [r['mean_error_label_m'] for r in rows if r['mean_error_label_m'] is not None]
    return dict(n=len(rows), mean_ms=mean(times), median_ms=median(times),
                p95_ms=quantiles(times, n=100, method='inclusive')[94],
                prepare_mean_ms=mean(r['prepare_ms'] for r in rows),
                ready_to_trajectory_mean_ms=mean(r['wall_ms'] - r['prepare_ms'] for r in rows),
                parse_failures=sum(r['trajectory'] is None for r in rows),
                deviations=sum(r['deviation'] for r in rows),
                mean_error_label_m=mean(label_errors) if label_errors else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('blocks', nargs=4, metavar='BLOCK')
    args = parser.parse_args()
    blocks = {}
    result = dict(blocks={}, arms={})
    order = None
    for name in args.blocks:
        folder = args.root / name
        assert json.loads((folder/'complete.json').read_text())['count'] == 171
        raw = (folder/'rows.jsonl').read_bytes()
        rows = [json.loads(s) for s in raw.splitlines()]
        ids = [r['sample_id'] for r in rows]
        assert len(rows) == len(set(ids)) == 171 and (order is None or ids == order)
        assert all(r['wall_ms'] >= r['prepare_ms'] > 0 for r in rows)
        order = ids
        blocks[name] = rows
        result['blocks'][name] = dict(**summarize(rows), rows_sha256=hashlib.sha256(raw).hexdigest(),
                                      identity=json.loads((folder/'identity.json').read_text()))
    per_image = {}
    for arm in ('overdrive', 'trt'):
        first, second = [rows for name, rows in blocks.items() if name.startswith(arm)]
        totals = first + second
        scenes = sorted({r['scene_id'] for r in totals})
        assert len(scenes) == 5
        summary = summarize(totals)
        summary['by_scene'] = {s: summarize([r for r in totals if r['scene_id'] == s]) for s in scenes}
        summary['repeat_paths_equal'] = sum(a['trajectory'] == b['trajectory'] for a,b in zip(first, second))
        summary['distinct_images_deviating_in_either_pass'] = sum(a['deviation'] or b['deviation'] for a,b in zip(first, second))
        result['arms'][arm] = summary
        per_image[arm] = [(a['wall_ms'] + b['wall_ms']) / 2 for a,b in zip(first, second)]
    result['speedup_ratio_of_means'] = result['arms']['trt']['mean_ms'] / result['arms']['overdrive']['mean_ms']
    result['images_overdrive_faster'] = sum(b < t for b,t in zip(per_image['overdrive'], per_image['trt']))
    args.out.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
