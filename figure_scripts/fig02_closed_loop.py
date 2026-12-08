import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from plot_paths import DATA as INPUTS, FIGURES
DATA = INPUTS/'fig02_routes.json'
MARKERS = ['o', 's', '^', 'D', 'v', 'P']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--out', type=Path, default=FIGURES)
    a = p.parse_args()
    rows = [r for r in json.loads(a.data.read_text())['rows']]
    ages = sorted({r['age_ms'] for r in rows})
    routes = sorted({(r['route'], r['scenario']) for r in rows}, key=lambda x: x[0])
    plt.rcParams.update({'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(3.35, 1.55), gridspec_kw=dict(width_ratios=[1.25, 1]))
    used, means, collisions = {}, [], [0]*len(ages)
    for j, (route, scenario) in enumerate(routes):
        ys = []
        for k, age in enumerate(ages):
            r = next((r for r in rows if r['route'] == route and r['age_ms'] == age), None)
            ys.append(r['scores']['score_composed'] if r and r.get('complete') else float('nan'))
            collisions[k] += r['collisions'] if r and r.get('complete') else 0
        used[route] = dict(scenario=scenario, scores=ys)
        off = (j - (len(routes) - 1)/2)*.06
        ax.plot([k + off for k in range(len(ages))], ys, ls='none', marker=MARKERS[j % len(MARKERS)], ms=2.6,
                mfc='white', mec='#8a8a8a', mew=.6)
    for k in range(len(ages)):
        vals = [used[r]['scores'][k] for r in used if used[r]['scores'][k] == used[r]['scores'][k]]
        means.append(sum(vals)/len(vals) if vals else float('nan'))
    ax.plot(range(len(ages)), means, color='#1f4e79', lw=1.8, marker='o', ms=3.5)
    for k, m in enumerate(means):
        ax.annotate(f'{m:.0f}', (k, m), xytext=(4, 4), textcoords='offset points', ha='left',
                    fontsize=6.5, color='#1f4e79')
    ax.set_xticks(range(len(ages)), [str(x) for x in ages])
    ax.set_ylabel('Driving score')
    ax.set_ylim(-3, 105)
    ax.set_title('(a) mean (line), routes (marks)', fontsize=6.8, pad=2)
    bx.bar(range(len(ages)), collisions, width=.6, color='#bdbdbd', edgecolor='black', lw=.6, hatch='///')
    for k, c in enumerate(collisions):
        bx.annotate(str(c), (k, c), xytext=(0, 1.5), textcoords='offset points', ha='center', fontsize=6.5)
    bx.set_xticks(range(len(ages)), [str(x) for x in ages])
    bx.set_ylabel('Collisions')
    bx.set_ylim(0, max(collisions) + 1.5)
    bx.set_title('(b) total over six routes', fontsize=6.8, pad=2)
    fig.supxlabel('Age of the trajectory the car follows (ms)', fontsize=7.5, y=.02)
    fig.tight_layout(pad=.3)
    a.out.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(a.out/f'stale_plan_closed_loop.{ext}', bbox_inches='tight', pad_inches=.02, dpi=220)

if __name__ == '__main__':
    main()
