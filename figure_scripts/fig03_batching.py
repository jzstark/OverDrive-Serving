from plot_paths import FIGURES, load
import matplotlib.pyplot as plt

rows = load('fig03_coverage.json')
fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.6), sharex=True, sharey=True)
for col, period in enumerate([1500, 500]):
    runs = sorted((r for r in rows if r["period_ms"] == period), key=lambda r: r["batch"])
    x = range(len(runs))
    axes[col].set_title(f"{period / 1000:g} s between frames", fontsize=8)
    for budget, style, color in [(3000, "o-", "#166c79"), (4000, "s--", "#9d5520")]:
        axes[col].plot(x, [100 * r["coverage"][str(budget)] for r in runs], style,
                          color=color, ms=3, label=f"{budget // 1000} s age budget")
    axes[col].set_xticks(list(x), [r["batch"] for r in runs])
    axes[col].set_xlabel("Frames per batch", fontsize=8)
axes[0].set_ylabel("Coverage (%)", fontsize=8)
axes[0].set_ylim(-4, 104)
for ax in axes:
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=7)
fig.tight_layout(rect=(0, .12, 1, 1), pad=.4)
fig.savefig(FIGURES / "batching_freshness.pdf")
