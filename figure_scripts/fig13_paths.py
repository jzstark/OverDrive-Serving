import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from plot_paths import FIGURES as OUT, load
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
colors=['#b9c5ce','#4886a8','#529985','#b286b4','#d7a354','#cf7458']
hatches = ['', '///', '...', 'xxx', '---', '++']
fig, axs = plt.subplots(2, 2, figsize=(3.335, 2.02))
fig.subplots_adjust(left=.02, right=.985, bottom=.13, top=.90, hspace=.73, wspace=.12)


def waterfall(ax, name, labels, vals, kinds):
    ax.set_title(name.split(' · ')[0], loc='left', fontsize=8.2, fontweight='bold', pad=2)
    ax.bar(0, vals[0], width=.64, facecolor=colors[0], edgecolor='.25', linewidth=.5)
    for i, kind in enumerate(kinds, start=1):
        before, after = vals[i-1:i+1]
        ax.plot([i-1+.32, i-.32], [before, before], color='.4', lw=.6)
        ax.bar(i, before-after, bottom=after, width=.64, facecolor=colors[kind],
               hatch=hatches[kind], edgecolor='.25', linewidth=.5)
    for i, value in enumerate(vals):
        # Put the remaining time below the floating bar so even small steps stay visible.
        ax.annotate(f'{value:.0f}', (i, value), xytext=(0, 2 if i == 0 else -2),
                    textcoords='offset points', va='bottom' if i == 0 else 'top',
                    ha='center', fontsize=6.4)
    ax.set_xticks(range(len(labels)), [label.replace(' ', '\n', 1) for label in labels])
    ax.set(yticks=[], ylim=(0, max(vals)*1.32))
    ax.margins(x=.025)
    ax.tick_params(axis='x', length=0, pad=2, labelsize=6.1)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_linewidth(.55)



measurements = load('fig13_paths.json')
kinds_by_model = {'SimLingo': [1,2], 'MindDrive': [1,5,3,4], 'Impromptu': [4,1,3], 'SafeAuto': [2,2,4]}
for ax, (name, row) in zip(axs.flat, measurements['series'].items()):
    vals = row['ms']
    waterfall(ax, name, row['labels'], vals, kinds_by_model[name.split(' · ')[0]])
ax = axs[1,1]
graph_label = ax.texts[-1]
graph_label.set_position((0, 3))
graph_label.set_va('bottom')
rejected = measurements['fp4_branch_ms']
ax.plot([2, 4], [vals[2], rejected], '--', lw=.65, color='.3')
ax.plot(4, rejected, 'x', color='.15', ms=4)
ax.annotate(f'{rejected:.0f}', (4, rejected), xytext=(0, -3), textcoords='offset points',
            va='top', ha='center', fontsize=6.4)
ax.set_xticks(range(5), ['Original', 'Visual\nreuse', 'KV', 'Graph', 'FP4*'])
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'scope_paths.{ext}', dpi=300, bbox_inches='tight', pad_inches=.012)
plt.close(fig)
