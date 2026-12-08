"""H0 paper figures and table from audited cost curves and independent delivery."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analyze_g3_budget_curves import ROOT, digest, read, save

SOURCE = ROOT/'findings/streaming/h0_search_curves_20261116/curves.json'
OUT = ROOT/'findings/paper/overdrive_20261103/figures'
STYLES = (
    ('overdrive','OverDrive','#0072b2','-'),
    ('coordinate_forward','Revisiting greedy','#009e73','--'),
    ('smac','SMAC (default)','#d55e00','-.'),
    ('random','Random','#777777',':'),
)


def draw():
    data = read(SOURCE)
    plt.rcParams.update({'font.size':8, 'axes.labelsize':8, 'legend.fontsize':7.5,
        'pdf.fonttype':42, 'ps.fonttype':42})
    panels = [plt.subplots(figsize=(3.335, height)) for height in (1.84, 2.15)]
    axes = [ax for _, ax in panels]
    for method,label,color,style in STYLES:
        m = data['methods'][method]
        for ax, points, xkey, scale in (
            (axes[0],m['full_cost_curve'],'cost_s',3600),
            (axes[1],m['queries'],'query',1)):
            values = [p for p in points if p['best_development_ms'] is not None]
            x = [p[xkey]/scale for p in values]; y = [p['best_development_ms'] for p in values]
            ax.step(x,y,where='post',label=label,color=color,linestyle=style,linewidth=1.7)
            ax.plot(x[-1],y[-1],'o',color=color,markersize=3.5)
        if method in ('overdrive','random','smac'):
            for p in m['terminals']:
                if p.get('status') == 'stopped':
                    best = m['queries'][p['query_count']-1]['best_development_ms']
                    axes[0].plot(p['cost_s']/3600,best,marker='|',color=color,markersize=7)
    profile_end = data['profile_segments'][-1]['cost_s']/3600
    axes[0].axvspan(0,profile_end,color='#0072b2',alpha=.055)
    axes[1].axvspan(0,77,color='#0072b2',alpha=.055)
    axes[0].text(profile_end/2,1030,'OverDrive profiles',ha='center',fontsize=7,color='#005784')
    axes[1].text(38.5,1030,'Profiling phase',ha='center',fontsize=7,color='#005784')
    axes[1].annotate('Joint proposal: 1192 ms',xy=(84,1191.58),xytext=(88,1390),
        fontsize=7,arrowprops=dict(arrowstyle='-',color='#0072b2'),color='#005784')
    smac = data['methods']['smac']
    axes[0].annotate('Default retry limit',xy=(smac['total_cost_s']/3600,smac['best_development_ms']),
        xytext=(2.5,1990),fontsize=7,color='#b34b00',arrowprops=dict(arrowstyle='-',color='#d55e00'))
    axes[0].annotate('1088 ms', xy=(data['methods']['overdrive']['total_cost_s']/3600,
                    data['methods']['overdrive']['best_development_ms']), xytext=(-3, 6),
                    textcoords='offset points', ha='right', fontsize=7, color='#005784')
    for ax in axes:
        ax.set_ylim(1000,2200);ax.set_yticks([1000,1300,1600,1900,2200]);ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_xlim(0,10.6);axes[0].set_xlabel('Cumulative search execution (hours)')
    axes[0].set_ylabel('Best dev. latency (ms)')
    axes[1].set_xlim(0,205);axes[1].set_xlabel('Cumulative paid queries')
    axes[1].set_ylabel('Best latency on dev. inputs (ms)')
    outputs = {}
    for (fig, ax), name in zip(panels, ('full_space_search', 'full_space_search_queries')):
        fig.subplots_adjust(left=.165, right=.98, bottom=.22, top=.76)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False,
                   bbox_to_anchor=(.55, 1.015), columnspacing=1.2, handlelength=2.1)
        for ext in ('pdf', 'png'):
            path = OUT / f'{name}.{ext}'
            if ax is axes[0] and ext == 'pdf':
                with TemporaryDirectory() as tmp:
                    raw_pdf = Path(tmp) / path.name
                    fig.savefig(raw_pdf, dpi=300)
                    subprocess.run(['pdfcrop', '--hires', '--margins', '1',
                                    str(raw_pdf), str(path)], check=True)
            else:
                fig.savefig(path, dpi=300)
            outputs[path.name] = digest(path)
        plt.close(fig)
    labels = {m:label for m,label,_,_ in STYLES}
    table = [r'\begin{table}[t]',r'\centering\small',r'\setlength{\tabcolsep}{3pt}',
        r'\begin{tabular}{lrrrrr}',r'\toprule',
        r'Method & Calls & Cost (h) & Time (ms) & Events & Bound\\',r'\midrule']
    for row in data['independent_delivery']:
        method=row['method'];m=data['methods'][method]
        label = 'Greedy' if method == 'coordinate_forward' else ('SMAC' if method == 'smac' else labels[method])
        table.append(f"{label} & {m['query_count']} & {m['total_cost_s']/3600:.2f} & {row['median_ms']:.0f} & {row['events']}/239 & {100*row['upper_rate']:.2f}\\%\\\\")
    table += [r'\bottomrule',r'\end{tabular}',
        r'\caption{Frozen SafeAuto selections. Latency is the median over three independent timing blocks. Deviation bounds cover the 360-clip pool simultaneously for all four candidates at 95\% confidence.}',
        r'\label{tab:full-space-delivery}',r'\end{table}']
    (OUT.parent/'generated'/'full_space_delivery_table.tex').write_text('\n'.join(table)+'\n')
    save(OUT.parent/'generated'/'full_space_search_sources.json',dict(source=str(SOURCE.relative_to(ROOT)),sha256=digest(SOURCE),
        generator=str(Path(__file__).relative_to(ROOT)),generator_sha256=digest(Path(__file__)),
        outputs=outputs|{'full_space_delivery_table.tex':digest(OUT.parent/'generated'/'full_space_delivery_table.tex')}))


if __name__ == '__main__': draw()
