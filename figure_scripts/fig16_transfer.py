import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_paths import FIGURES as out, load
data = load('fig16_records.json')
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'legend.fontsize':7})
fig, ax = plt.subplots(figsize=(3.335, 1.68))
for method,label,color,style in [
    ('reuse','OverDrive (profile transfer)','#0072b2','-'),('smac','SMAC','#d55e00','--'),
    ('coordinate_forward','Revisiting greedy','#009e73','-.'),('joint','OverDrive (joint controller)','#777777',':')]:
    records=[r for r in data['records'] if r['method']==method]
    assert len(records) == 3
    hits = sorted(r['first']['cost_s'] for r in records if r['first'])
    completed = list(range(len(hits) + 1))
    ax.step([0, *hits, 500], [*completed, len(hits)], where='post', label=label,
            color=color, linestyle=style, linewidth=1.5)
ax.set(xlim=(0, 500), ylim=(-.06, 3.1), yticks=range(4),
       xlabel='Measurement time at the new period (s)', ylabel='Searches reaching target')
ax.spines[['top', 'right']].set_visible(False)
ax.grid(alpha=.2)
fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False,
           fontsize=6.6, handlelength=2.2, columnspacing=1.0)
fig.tight_layout(pad=.4, rect=(0, 0, 1, .80))
with TemporaryDirectory() as tmp:
    raw_pdf = Path(tmp) / 'period_transfer.pdf'
    fig.savefig(raw_pdf)
    subprocess.run(['pdfcrop', '--hires', '--margins', '1', str(raw_pdf),
                    str(out / 'period_transfer.pdf')], check=True)
fig.savefig(out/'period_transfer.png',dpi=180)
