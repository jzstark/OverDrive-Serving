import json
from pathlib import Path
from statistics import mean, median
import subprocess
from tempfile import TemporaryDirectory

import matplotlib as mpl
import matplotlib.pyplot as plt

from plot_paths import FIGURES as OUT, load
inputs = load('fig17_costs.json')
offline, online = inputs['offline'], inputs['online']
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.3, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(3.44, 1.61))
fig.subplots_adjust(left=.194, right=.965, bottom=.30, top=.89, wspace=.40)
models = ["SafeAuto", "MindDrive", "Impromptu", "Alpamayo", "SimLingo"]
for index, (ax, values, title, unit, limit, ticks) in enumerate(zip(
    axes, [offline, online], ["Offline search", "Online dispatch"],
    ["Search + confirm (min)", "Added delay (µs/frame)"], [23, 530], [[0, 10, 20], [0, 200, 400]],
)):
    ax.set_title(title, weight="bold", pad=3)
    ax.set_xlim(-.025 * limit, limit)
    ax.set_ylim(4.5, -.5)
    ax.set_xticks(ticks)
    ax.set_xlabel(unit, labelpad=2)
    ax.set_yticks(range(5), labels=models if index == 0 else [""] * 5)
    ax.tick_params(length=0, axis="y", pad=3)
    ax.tick_params(length=2, axis="x", pad=2, labelsize=6.5)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(".55")
    for y, model in enumerate(models):
        ax.axhline(y, color=".91", lw=.6, zorder=0)
        if model not in values:
            ax.text(.04 * limit, y, "—", va="center", color=".35")
            continue
        runs = values[model]
        x = median(runs)
        ax.plot([min(runs), max(runs)], [y, y], color=".25", lw=1.1)
        marker = "s" if index == 0 and model == "Alpamayo" else "o"
        ax.scatter([x], [y], color="#20536a", edgecolor="black", linewidth=.45, s=17,
                   marker=marker, zorder=3)
        label = f"{x:.1f}" if index == 0 else f"{x:.0f}"
        ax.annotate(label, (max(runs), y), xytext=(3, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=6.6)
fig.text(.03, .035, "Offline:   ● Configuration search     ■ Replan at new frame rate", fontsize=6.6)
with TemporaryDirectory() as tmp:
    raw_pdf = Path(tmp) / "q5_cost.pdf"
    fig.savefig(raw_pdf)
    subprocess.run(["pdfcrop", "--hires", "--margins", "1", str(raw_pdf),
                    str(OUT / "q5_cost.pdf")], check=True)
subprocess.run(["pdftoppm", "-r", "250", "-png", "-singlefile",
                str(OUT / "q5_cost.pdf"), str(OUT / "q5_cost")], check=True)
print("Offline (minutes)", offline)
print("Online paired handoff differences (µs/frame)", online)
