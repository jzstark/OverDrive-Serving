from plot_paths import FIGURES as out, load
import io
import tokenize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

inputs = load('fig08_repair.json')
failed, declarations, runs = (inputs[k] for k in ('failed', 'declarations', 'runs'))

width, height = (7.0 - 0.33) / 2 * 72, 219
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(width / 72, height / 72))
ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
ax.axis("off")

def label(x, y, msg, size=8.25, **kwargs):
    ax.text(x, y, msg, fontsize=size, va="center", color="#202020", **kwargs)

def heading(y, name, method=None):
    ax.add_patch(Rectangle((11, y), width - 11, 14, facecolor="#e8ebed", edgecolor="none"))
    label(15, y + 7, name, size=8.75, weight="bold")
    if method:
        label(width - 4, y + 7, f"{runs[method]['mean_ms']:.0f} ms/request", size=8, ha="right")

def excerpt(y, source, code):
    # Line wrapping may differ from the candidate. The displayed tokens must
    # occur in the recorded source in this order, without skipped statements.
    def tokens(text):
        return [t.string for t in tokenize.generate_tokens(io.StringIO(text).readline)
                if t.type in (tokenize.NAME, tokenize.OP, tokenize.NUMBER, tokenize.STRING)]
    fragment, full = tokens(code), tokens(source)
    assert any(full[i:i + len(fragment)] == fragment for i in range(len(full)))
    for i, line in enumerate(code.splitlines()):
        label(15, y + 9.6 * i, line, size=7.7, family="DejaVu Sans Mono")

heading(0, "Failing candidate")
excerpt(22, failed, "if path not in self.cache:\n    self.cache[path] = self.original(\n        path, **kwargs)\nreturn self.cache[path]")
# Both feedback conditions start from the same failed cache.
ax.plot([11, 3, 3], [7, 7, 116], color="#666666", lw=.7)
for y in (69, 116):
    ax.annotate("", xy=(11, y), xytext=(3, y),
                arrowprops=dict(arrowstyle="-|>", color="#555555", lw=.7,
                                mutation_scale=6, shrinkA=0, shrinkB=0))

heading(62, "Plain feedback", "ordinary")
label(15, 83, "Output/state mismatch. Remove the cache.")
excerpt(94, declarations["plain"]["code"], "def setup(context):\n    pass")

heading(109, "OverDrive feedback", "overdrive")
label(15, 131, "Request 0: rng_after differs in the Python RNG.")
repair = declarations["structured"]["code"]
excerpt(144, repair, "self.prefix = Compose(transform.transforms[:-1])\nself.flip = transform.transforms[-1]")
label(15, 167, "On a cache miss", size=7.9, style="italic")
excerpt(178, repair, "prepared = self.original(\n    video_path, self.prefix, **options)\nself.cache[key] = prepared")
label(15, 209, "Every call", size=7.9, style="italic")
label(61, 209, "return self.flip(prepared)", size=7.7, family="DejaVu Sans Mono")
assert "return self.flip(prepared)" in repair
for ext in ("pdf", "png"):
    fig.savefig(out / f"agent_scope_repair.{ext}", dpi=240)
plt.close(fig)
