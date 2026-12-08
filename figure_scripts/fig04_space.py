import collections, csv, hashlib, json, pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from plot_paths import FIGURES, load
NF4_SAVING = {'KV\non': 18.5, 'KV\noff': 8.1}        # % latency saved by NF4
FINAL = {'FP4': (837.9, '2.18×', '49/299'), 'FP16': (1146.2, '1.59×', '0/299')}   # ms, speedup, deviations

GREEN, LGREEN, RED, BLUE, GRAY, INK = '#2e7d32', '#a5d6a7', '#c62828', '#1565c0', '#b0bec5', '#263238'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.2, 'pdf.fonttype': 42, 'axes.linewidth': .5})


def main():
    outcome = load('fig04_query_outcomes.json')
    parts = [('ran', outcome['ok'], BLUE), ('rejected', outcome['native_rejected'], RED),
             ('timed out', outcome['candidate_timeout'], '#ef9a9a'), ('infra.', outcome['infrastructure_failure'], GRAY)]

    fig, axes = plt.subplots(1, 3, figsize=(3.35, 1.85), gridspec_kw=dict(width_ratios=[.8, .9, 1.0], wspace=.9),
                             layout=None)
    fig.subplots_adjust(left=.1, right=.98, top=.82, bottom=.2)

    a = axes[0]
    vals = list(NF4_SAVING.values())
    a.bar([0, 1], vals, color=[GREEN, LGREEN], width=.62)
    for i, v in enumerate(vals):
        a.text(i, v + .6, f'{v:.1f}%', ha='center', fontsize=6.6)
    a.set_xticks([0, 1]); a.set_xticklabels(list(NF4_SAVING), fontsize=6.2, linespacing=.95)
    a.set_ylabel('NF4 saving (%)', fontsize=6.6, labelpad=1); a.set_ylim(0, 25); a.set_xlim(-.7, 1.6)
    a.set_title('(a) Tools interact', fontsize=7.0, weight='bold', loc='left', x=-.45)

    b = axes[1]
    names = list(FINAL)
    b.bar([0, 1.3], [FINAL[n][0] for n in names], color=[RED, BLUE], width=.7)
    for i, n in enumerate(names):
        ms, _, ev = FINAL[n]
        b.text(1.3 * i, ms + 40, f'{ev}\ndeviate', ha='center', fontsize=6.2, linespacing=.95,
               color=RED if n == 'FP4' else INK)
    b.set_xticks([0, 1.3]); b.set_xticklabels([f'{n}\n{FINAL[n][1]}' for n in names], fontsize=6.2, linespacing=.95)
    b.set_ylabel('latency (ms)', fontsize=6.6, labelpad=1); b.set_ylim(0, 1550); b.set_xlim(-.8, 1.95)
    b.set_title('(b) Fastest fails', fontsize=7.0, weight='bold', loc='left', x=-.55)

    c = axes[2]
    bottom = 0
    for label, n, color in parts:
        c.bar(0, n, bottom=bottom, color=color, edgecolor="white", linewidth=.8, width=.55)
        if n >= 20:
            c.text(.36, bottom + n / 2, f'{n} {label}', fontsize=6.0, va='center', linespacing=.95)
        bottom += n
    c.set_xlim(-.4, 2.3); c.set_xticks([]); c.set_ylim(0, 200)
    c.set_ylabel('queries', fontsize=6.6, labelpad=1)
    c.set_title('(c) Random search', fontsize=7.0, weight='bold', loc='left', x=-.5)

    for ax in axes:
        ax.tick_params(length=2, pad=1, labelsize=6.2)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)

    out = FIGURES
    fig.savefig(out / 'motivation_space.pdf')
    fig.savefig(out / 'motivation_space.png', dpi=220)

if __name__ == '__main__':
    main()
