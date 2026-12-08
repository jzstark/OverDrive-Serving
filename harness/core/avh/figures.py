"""零额外依赖的 M2 SVG 草图。"""

from html import escape
from pathlib import Path


def _svg(path, title, body):
    Path(path).write_text('<svg xmlns="http://www.w3.org/2000/svg" width="900" height="420">'
                          '<style>text{font:14px sans-serif}.t{font-weight:bold}</style>'
                          '<text class="t" x="20" y="28">%s</text>%s</svg>' % (escape(title), body),
                          encoding="utf-8")


def breakdown(path, rows):
    vals = [(str(r["stage"] or "run/setup"), r.get("critical_path_ns") or 0) for r in rows]
    peak = max((v for _, v in vals), default=1)
    body = []
    for i, (name, value) in enumerate(vals):
        y, w = 60 + i * 32, 700 * value / peak
        body.append('<text x="20" y="%d">%s</text><rect x="180" y="%d" width="%.1f" height="20" fill="#3973ac"/><text x="%d" y="%d">%.2f ms</text>' %
                    (y + 15, escape(name), y, w, 190 + w, y + 15, value / 1e6))
    _svg(path, "Fig.2 draft — critical-path stage breakdown", "".join(body))


def timeline(path, idle, bubble):
    b = (bubble or {}).get("ratio")
    text = "GPU idle: %s; exploitable bubble: %s" % (idle, b if b is not None else "refused")
    _svg(path, "Fig.3 draft — GPU timeline / bubble", '<rect x="40" y="120" width="780" height="70" fill="#ddd"/><rect x="40" y="120" width="420" height="70" fill="#3973ac"/><text x="40" y="240">%s</text>' % escape(text))


def similarity(path, stats):
    body = []
    for i, (tap, value) in enumerate(stats.items()):
        frac = value.get("fraction_ge_0_9") or 0
        y = 80 + 60 * i
        body.append('<text x="20" y="%d">%s ≥0.9</text><rect x="180" y="%d" width="%.1f" height="24" fill="#4c9a63"/><text x="%d" y="%d">%.1f%%</text>' %
                    (y + 18, escape(tap), y, 600 * frac, 190 + 600 * frac, y + 18, 100 * frac))
    _svg(path, "Fig.4 draft — aligned-token similarity", "".join(body))
