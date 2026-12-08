from plot_paths import FIGURES as OUT, load
import matplotlib.pyplot as plt
import numpy as np
import json

inputs = load('fig12_timings.json')
data = inputs['series']
alpamayo = data['Alpamayo\nFlashDrive']
stream_reference = inputs['stream_reference']
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "axes.linewidth": .55, "hatch.linewidth": .5})
fig, ax = plt.subplots(figsize=(3.335, 2.1))
fig.subplots_adjust(left=.135, right=.992, top=.80, bottom=.174)
x = np.arange(len(data))
styles = [("Baseline", "#eeeeee", ""), ("OverDrive single frame", "#b2cddc", "////"),
          ("OverDrive stream", "#176081", "")]
for i, (legend, color, hatch) in enumerate(styles):
    for j, values in enumerate(data.values()):
        pos = x[j] + (i - 1) * .245
        value = values[i]
        if value is None:
            ax.text(pos, .035, "n/a", ha="center", va="bottom", rotation=90, fontsize=6.1)
            continue
        alpamayo_stream = values is alpamayo and i == 2
        height = value / (stream_reference if alpamayo_stream else values[0])
        ax.bar(pos, height, width=.215, color=color, edgecolor="#20262b", linewidth=.5,
               hatch=hatch, zorder=3, label=legend if j == 0 else None)
        if alpamayo_stream:
            ax.text(pos, height / 2, "45/89", color="white", ha="center", va="center", rotation=90, fontsize=6)
        ax.text(pos, height+.028, f"{value:.0f}", ha="center", va="bottom",
                rotation=90, fontsize=6.3)
expert_speedup = inputs['expert_speedup']
baseline_x = list(data).index("Alpamayo\nFlashDrive") - .245
ax.annotate(f"{expert_speedup:.1f}× vs. original (model call)", xy=(baseline_x, 1.20),
            xytext=(baseline_x+.63, 1.36), ha="right", va="bottom", fontsize=6.2,
            arrowprops=dict(arrowstyle="<|-", color=".15", linewidth=1.35,
                            mutation_scale=8, shrinkA=1, shrinkB=1))
ax.set_xticks(x, data.keys(), fontsize=6.1)
ax.set_xlim(-.51, 5.51)
ax.set_ylim(0, 1.35)
ax.set_yticks([0, .5, 1], labels=["0", "0.5", "1.0"])
ax.set_ylabel("Time / baseline", labelpad=2)
ax.set_axisbelow(True)
ax.grid(axis="y", color=".82", linewidth=.45)
ax.spines[["right", "top"]].set_visible(False)
ax.tick_params(axis="both", length=0, pad=3)
fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.51, .995),
           ncol=3, frameon=False, handlelength=1.1, columnspacing=.8, handletextpad=.35)
ax.text(0, 1.035, "Labels: ms per input", transform=ax.transAxes, fontsize=6.5)
for ext in ["pdf", "png"]:
    fig.savefig(OUT / f"q1_delivery.{ext}", dpi=320)
print(json.dumps(data, indent=2))
