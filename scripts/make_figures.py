#!/usr/bin/env python3
"""Draw the figures from the results files, as SVG (no plotting library needed).

  fig1-positions.svg  time per call at six prompt positions: vLLM default, vLLM best settings, vLLM PR 75862 best
                      settings and B20p (median of rounds, whiskers p10-p90), with the reference time
  fig2-overlap.svg    how many blocks 16 neighbouring queries need together, against one query, over all recorded calls
  fig3-ladder.svg     geometric mean over the six positions for each kept stage, with the baselines and the reference

Usage: scripts/make_figures.py [out_dir]       (default: figures)
PNG for sharing: rsvg-convert -z 2 figures/fig1-positions.svg -o figures/fig1-positions.png
"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "results" / "final-bench"
OVERLAP = ROOT / "results" / "study" / "qsa-overlap" / "overlap.jsonl"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"

# Static images, so one mode. The four series colors keep this order: adjacent pairs pass the color-vision checks.
# Orange and aqua are under 3:1 on white, so every value is also in the table next to the figure.
SURF, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
C_STOCK, C_PR, C_TUNED, C_B20P = "#f47230", "#6a4ce2", "#00b894", "#257de0"
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
W, H = 1200, 675
GPU = "RTX PRO 6000 Blackwell Server Edition"
METHOD = "SM clock locked at 2,250 MHz, L2 emptied before each run"

DEPTHS = ["d0k", "d23k", "d46k", "d69k", "d91k", "d114k"]
DEPTH_LABEL = ["Start of prompt", "After 23K tokens", "After 46K", "After 69K", "After 91K", "After 114K"]
FILES = {"stock": "V-stock", "tuned": "V-stock-16-1-4", "pr": "V-pr75862-16-1-4", "B0": "V-B0_qsa_grouped_plain",
         "B2p": "V-B2p_qsa_grouped_bitmap_prep", "B5m": "V-B5m_qsa_persistent_mbarrier_ring",
         "B9c": "V-B9c_qsa_skip_zfill_rowperm", "B18i": "V-B18i_qsa_overlapped_item_boundary",
         "B20p": "V-B20p_qsa_padding_rows"}


def load():
    d = {}
    for name, stem in FILES.items():
        for rnd in (1, 2):
            for line in open(BENCH / f"r{rnd}-{stem}.jsonl"):
                r = json.loads(line)
                d.setdefault((name, r["sample"]), []).append(r)
    return d


def med(d, n, s):
    return st.median(r["cold"]["us_median"] for r in d[(n, s)])


def band(d, n, s):
    return min(r["cold"]["us_p10"] for r in d[(n, s)]), max(r["cold"]["us_p90"] for r in d[(n, s)])


def mean(d, n):
    return st.geometric_mean(med(d, n, s) for s in DEPTHS)


def reference(d, s):
    return d[("B20p", s)][0]["floor_group16_us"]


def fmt(v):
    return f"{v:,.0f}"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("'", "&apos;")


class Svg:
    def __init__(self, title, subtitle, source):
        self.p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
                  f'font-family="{FONT}" role="img" aria-label="{esc(title)}">',
                  f'<title>{esc(title)}</title>', f'<rect width="{W}" height="{H}" fill="{SURF}"/>']
        self.text(40, 46, title, 22, INK, weight=600)
        self.text(40, 74, subtitle, 14, INK2)
        self.text(40, H - 20, source, 12, INK2)

    def add(self, s):
        self.p.append(s)

    def text(self, x, y, s, size=13, fill=INK, anchor="start", weight=400, extra=""):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
                 f'font-weight="{weight}" {extra}>{esc(s)}</text>')

    def line(self, x1, y1, x2, y2, stroke, width=1, dash=None):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
                 f'stroke-width="{width}"{da}/>')

    def bar(self, x, w, y_top, y_base, fill, r=4):
        """Column with a rounded data end and a square baseline."""
        r = min(r, y_base - y_top, w / 2)
        self.add(f'<path d="M{x:.1f},{y_base:.1f} V{y_top + r:.1f} Q{x:.1f},{y_top:.1f} {x + r:.1f},{y_top:.1f} '
                 f'H{x + w - r:.1f} Q{x + w:.1f},{y_top:.1f} {x + w:.1f},{y_top + r:.1f} V{y_base:.1f} Z" fill="{fill}"/>')

    def whisker(self, x, y1, y2):
        self.line(x, y1, x, y2, INK)
        self.line(x - 4, y1, x + 4, y1, INK)
        self.line(x - 4, y2, x + 4, y2, INK)

    def key(self, x, y, fill, label):
        if fill is None:
            self.line(x, y - 4, x + 18, y - 4, INK2, 1.5, "6 4")
        else:
            self.add(f'<rect x="{x}" y="{y - 10}" width="12" height="12" rx="2" fill="{fill}"/>')
        dx = 24 if fill is None else 18
        self.text(x + dx, y, label)
        return x + dx + 6.9 * len(label) + 26

    def y_axis(self, x0, x1, ytop, ybase, vmax, step, label):
        for i in range(int(vmax / step) + 1):
            v = i * step
            y = ybase - (ybase - ytop) * v / vmax
            self.line(x0, y, x1, y, AXIS if v == 0 else GRID)
            self.text(x0 - 10, y + 4, fmt(v), 12, INK2, "end", extra='font-variant-numeric="tabular-nums"')
        xl, yl = x0 - 62, (ytop + ybase) / 2
        self.text(xl, yl, label, 13, INK2, "middle", extra=f'transform="rotate(-90 {xl:.1f} {yl:.1f})"')

    def save(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / name).write_text("\n".join(self.p + ["</svg>"]) + "\n")
        print("wrote", OUT / name)


def fig1(d):
    svg = Svg(f"One sparse attention call of a prompt, {GPU}",
              f"7,616 prompt tokens, Qwen4-35B-A3B, BF16. Median of 30 runs x 2 rounds, whiskers p10 to p90. {METHOD}.",
              "Source: results/final-bench/. Lower is better.")
    x0, x1, ytop, ybase, vmax = 110, W - 40, 150, H - 112, 10000
    y = lambda v: ybase - (ybase - ytop) * v / vmax
    svg.y_axis(x0, x1, ytop, ybase, vmax, 2000, "µs per call")
    series = [("stock", C_STOCK, "vLLM default"), ("pr", C_PR, "vLLM PR 75862, best settings"),
              ("tuned", C_TUNED, "vLLM, best settings"), ("B20p", C_B20P, "B20p")]
    lx = x0
    for _, c, label in series:
        lx = svg.key(lx, 112, c, label)
    svg.key(lx, 112, None, "Reference time")
    gw, bw, gap = (x1 - x0) / len(DEPTHS), 24, 2
    for i, s in enumerate(DEPTHS):
        cx = x0 + gw * (i + 0.5)
        width = len(series) * bw + (len(series) - 1) * gap
        left = cx - width / 2
        for j, (n, c, _) in enumerate(series):
            bx = left + j * (bw + gap)
            svg.bar(bx, bw, y(med(d, n, s)), ybase, c)
            lo, hi = band(d, n, s)
            svg.whisker(bx + bw / 2, y(hi), y(lo))
        svg.line(left - 12, y(reference(d, s)), left + width + 12, y(reference(d, s)), INK2, 1.5, "6 4")
        svg.text(cx, ybase + 24, DEPTH_LABEL[i], 13, INK, "middle")
        svg.text(cx, ybase + 46, f"{med(d, 'stock', s) / med(d, 'B20p', s):.2f}× faster", 14, INK, "middle", 600)
    svg.text((x0 + x1) / 2, ybase + 70, "B20p against vLLM's default, at six positions in a prompt", 12, INK2, "middle")
    svg.save("fig1-positions.svg")


def fig2():
    rows = [json.loads(line) for line in open(OVERLAP)]
    ratio = [r["tiles"]["16"]["union_mean"] / r["blocks_per_query_mean"] for r in rows]
    svg = Svg("16 neighbouring queries share most of the blocks they read",
              f"Blocks that 16 neighbouring queries need together, as a multiple of one query's. {len(rows)} calls: "
              "2 prompts of 126,000 tokens, 17 pieces each, 10 layers.",
              "Source: results/study/qsa-overlap/overlap.jsonl. If neighbours shared nothing, every call would be at 16.")
    x0, x1, ytop, ybase, vmax = 110, W - 150, 110, H - 90, 16
    X = lambda tok: x0 + (x1 - x0) * tok / 126000
    y = lambda v: ybase - (ybase - ytop) * v / vmax
    svg.y_axis(x0, x1, ytop, ybase, vmax, 4, "times one query's blocks")
    for tok in range(0, 125000, 20000):
        svg.text(X(tok), ybase + 22, fmt(tok), 12, INK2, "middle", extra='font-variant-numeric="tabular-nums"')
    svg.text((x0 + x1) / 2, ybase + 46, "Tokens of the prompt read before the call", 13, INK2, "middle")
    svg.line(x0, y(16), x1, y(16), INK2, 1.5, "6 4")
    svg.text(x1 + 10, y(16) + 4, "No sharing: 16", 13, INK)
    for r, v in zip(rows, ratio):
        svg.add(f'<circle cx="{X(r["pos_first"]):.1f}" cy="{y(v):.1f}" r="4" fill="{C_B20P}" fill-opacity="0.35"/>')
    pos = sorted({r["pos_first"] for r in rows})
    mid = [(p, st.median(v for r, v in zip(rows, ratio) if r["pos_first"] == p)) for p in pos]
    pts = " ".join(f"{X(p):.1f},{y(v):.1f}" for p, v in mid)
    svg.add(f'<polyline points="{pts}" fill="none" stroke="{INK}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
    svg.text(X(pos[-1]) + 14, y(mid[-1][1]) + 4, f"Median {mid[-1][1]:.1f}", 13, INK, weight=600)
    svg.save("fig2-overlap.svg")


def fig3(d):
    svg = Svg(f"From vLLM's kernel to B20p, {GPU}",
              f"Average (geometric mean) over the six prompt positions. {METHOD}.",
              "Source: results/final-bench/, all timed in one session. Lower is better.")
    x0, x1, ytop, ybase, vmax = 110, W - 230, 110, H - 104, 10000
    y = lambda v: ybase - (ybase - ytop) * v / vmax
    svg.y_axis(x0, x1, ytop, ybase, vmax, 2000, "µs per call")
    ref = st.geometric_mean(reference(d, s) for s in DEPTHS)
    for v, label in [(mean(d, "stock"), "vLLM default"), (mean(d, "tuned"), "vLLM, best settings"),
                     (mean(d, "pr"), "PR 75862, best settings"), (ref, "Reference time")]:
        svg.line(x0, y(v), x1, y(v), INK2, 1.5, "6 4")
        svg.text(x1 + 10, y(v) + 4, f"{label} {fmt(v)}", 13, INK)
    steps = [("B0", "Shared reads"), ("B2p", "Cheaper setup"), ("B5m", "Cores kept fed"), ("B9c", "Skipped work"),
             ("B18i", "Fewer instructions"), ("B20p", "Fixed for the server")]
    gw = (x1 - x0) / len(steps)
    for i, (n, label) in enumerate(steps):
        cx, v = x0 + gw * (i + 0.5), mean(d, n)
        svg.bar(cx - 12, 24, y(v), ybase, C_B20P)
        # The white outline is its own element: some SVG viewers ignore paint-order and would draw it over the text.
        svg.text(cx, y(v) - 8, fmt(v), 13, SURF, "middle", 600, f'stroke="{SURF}" stroke-width="5" stroke-linejoin="round"')
        svg.text(cx, y(v) - 8, fmt(v), 13, INK, "middle", 600)
        svg.text(cx, ybase + 24, n, 14, INK, "middle", 600)
        svg.text(cx, ybase + 44, label, 12, INK2, "middle")
    svg.save("fig3-ladder.svg")


if __name__ == "__main__":
    data = load()
    fig1(data)
    fig2()
    fig3(data)
