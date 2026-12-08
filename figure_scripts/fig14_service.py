import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from plot_paths import FIGURES, load
BARS = [('fast', 'Every frame', '#9aa3ab', ''),
        ('latest', 'Drop stale frames', 'white', '////'),
        ('overdrive', 'OverDrive', '#2f5d70', '')]


def dev_text(values):
    lo, hi = 100 * min(values), 100 * max(values)
    if hi == 0:
        return '0 cm'
    if hi < .5:
        return '<1 cm'
    return f'{lo:.0f} cm' if round(lo) == round(hi) else f'{lo:.0f}–{hi:.0f} cm'


def panel(ax, rows, keys, title, xlabel):
    width = .8 / len(keys)
    for i, row in enumerate(rows):
        for j, key in enumerate(keys):
            _, _, color, hatch = next(b for b in BARS if b[0] == key)
            values = row[key]
            x = i + (j - (len(keys) - 1) / 2) * width
            mean = sum(values) / len(values)
            ax.bar(x, mean, width=.92 * width, facecolor=color, hatch=hatch, edgecolor='.2',
                   linewidth=.45, zorder=2)
            ax.vlines(x, min(values), max(values), colors='black', lw=.7, zorder=3)
            if key in ('latest', 'overdrive') and max(values) >= 1:
                inside = mean > 35
                ax.text(x, mean / 2 if inside else max(values) + 1.5, dev_text(row[f'{key}_dev']), rotation=90,
                        ha='center', va='center' if inside else 'bottom', fontsize=5.4,
                        color='#9b2c2c' if key == 'latest' else '#2f5d70',
                        bbox=dict(facecolor='white', edgecolor='none', pad=.5) if inside else None)
            if max(values) < 1:
                ax.text(x, 1, '0', ha='center', va='bottom', fontsize=5.4)
    ax.set_xticks(range(len(rows)), [r['label'] for r in rows], fontsize=6.2)
    for i, row in enumerate(rows):
        if 'note' in row:
            ax.text(i, 76, row['note'], ha='center', va='center', fontsize=5.8, color='.35')
    ax.set(ylim=(0, 81), yticks=[0, 25, 50, 75], xlim=(-.5, len(rows) - .5))
    ax.set_title(title, fontsize=7, pad=3)
    ax.set_xlabel(xlabel, labelpad=1.5)
    ax.tick_params(length=2, pad=1.5)
    ax.grid(axis='y', color='.9', linewidth=.5, zorder=0)


def main():
    plt.rcParams.update({'font.size': 6.6, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'hatch.linewidth': .45})
    data = load('fig14_service.json')
    mind, alpa = data['minddrive'], data['alpamayo']
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.335, 1.8), gridspec_kw=dict(width_ratios=[3, 2]))
    fig.subplots_adjust(left=.115, right=.99, bottom=.17, top=.8, wspace=.18)
    panel(a, mind, ['fast', 'latest', 'overdrive'], '(a) Frame rate, 300 ms age budget',
          'Input period')
    panel(b, alpa, ['fast', 'latest', 'overdrive'], '(b) Age budget, 5 Hz', 'Age budget')
    a.set_ylabel('Age-budget coverage (%)')
    b.set_yticklabels([])
    handles = [Rectangle((0, 0), 1, 1, facecolor=c, hatch=h, edgecolor='.2', linewidth=.45)
               for _, _, c, h in BARS]
    fig.legend(handles, [l for _, l, _, _ in BARS], loc='upper center', bbox_to_anchor=(.53, 1.0),
               ncol=3, frameon=False, fontsize=6.4, handlelength=1.1, columnspacing=.8, handletextpad=.3)
    for ext in ('pdf', 'png'):
        fig.savefig(FIGURES / f'q3_service.{ext}', dpi=300)
    plt.close(fig)
    pdf = FIGURES / 'q3_service.pdf'
    subprocess.run(['pdfcrop', '--hires', '--margins', '1', pdf, pdf], check=True, stdout=subprocess.DEVNULL)

if __name__ == '__main__':
    main()
