#!/usr/bin/env python3
"""Summarize the server runs in results/e2e/<prefix>-<kernel>-r<run>/.

Per run, over the 61 users:
  TTFT         time to first token, from sending the request; it includes waiting for the users ahead
  TPOT         time per output token after the first: (last token - first token) / (output tokens - 1)
  output tok/s output tokens of all users / time from the first request to the last token
  1-user TTFT  median of the five runs with a single user
Percentiles interpolate linearly, as vLLM's own benchmark does. Output tokens are the server's own count (`usage`). The
`tokens` field in the files is lower by 1-2%: it counts streamed pieces that carry text, and some tokens carry none.
The table gives the mean over the runs and, in brackets, the lowest and highest run.
Usage: scripts/e2e_summary.py [--prefix final] [--dir results/e2e]"""
import argparse
import glob
import json
import os
import re
import statistics

ap = argparse.ArgumentParser()
ap.add_argument("--prefix", default="final")
ap.add_argument("--dir", default="results/e2e")
a = ap.parse_args()
NAMES = {"stock": "vLLM default", "tuned": "vLLM kernel, best settings", "pr75862": "vLLM PR 75862, best settings",
         "b20p": "B20p"}
COLS = [("tok_s", "output tok/s", 1), ("ttft50", "TTFT median, s", 1), ("ttft99", "TTFT P99, s", 1),
        ("tpot50", "TPOT median, ms", 1), ("tpot99", "TPOT P99, ms", 1), ("single", "1-user TTFT, s", 2)]


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    i = int(k)
    return xs[i] + (k - i) * (xs[min(i + 1, len(xs) - 1)] - xs[i])


def load(f):
    rows = [json.loads(line) for line in open(f)]
    return [r for r in rows if "summary" not in r], next(r["summary"] for r in rows if "summary" in r)


runs = {}
for d in sorted(glob.glob(os.path.join(a.dir, f"{a.prefix}-*-r*"))):
    m = re.fullmatch(rf"{re.escape(a.prefix)}-(.+)-r(\d+)", os.path.basename(d))
    if not m or not os.path.exists(os.path.join(d, "load1-r5.jsonl")):   # an unfinished run
        continue
    rows, s = load(os.path.join(d, "load61.jsonl"))
    out = [r["usage"]["completion_tokens"] for r in rows]
    assert len(rows) == 61 and min(out) == 4096, f"{d}: a request did not finish"
    ttft = [r["ttft_s"] for r in rows]
    tpot = [1e3 * (r["t_last"] - r["t_first"]) / (n - 1) for r, n in zip(rows, out)]
    single = [load(g)[0][0]["ttft_s"] for g in sorted(glob.glob(os.path.join(d, "load1-r*.jsonl")))]
    runs.setdefault(m.group(1), []).append({
        "tok_s": sum(out) / s["wall_s"], "ttft50": pct(ttft, 50), "ttft99": pct(ttft, 99), "tpot50": pct(tpot, 50),
        "tpot99": pct(tpot, 99), "single": statistics.median(single)})

print("# Server runs\n\n61 users at once, 126,000-token prompts, 4,096 output tokens each. Mean over the runs [lowest to "
      "highest run].\n")
print("| sparse attention kernel | runs | " + " | ".join(c[1] for c in COLS) + " |\n|---|---|" + "---|" * len(COLS))
order = [k for k in NAMES if k in runs] + sorted(k for k in runs if k not in NAMES)
mean = {k: {c: statistics.mean(r[c] for r in runs[k]) for c, _, _ in COLS} for k in order}
for k in order:
    cells = [f"{mean[k][c]:.{dp}f} [{min(r[c] for r in runs[k]):.{dp}f} to {max(r[c] for r in runs[k]):.{dp}f}]"
             for c, _, dp in COLS]
    print(f"| {NAMES.get(k, k)} | {len(runs[k])} | " + " | ".join(cells) + " |")
if "b20p" in runs:
    print("\n## B20p against each kernel (means)\n\n| compared with | " + " | ".join(c[1] for c in COLS) + " |\n|---|" +
          "---|" * len(COLS))
    for k in order:
        if k != "b20p":
            print(f"| {NAMES.get(k, k)} | " +
                  " | ".join(f"{100 * (mean['b20p'][c] / mean[k][c] - 1):+.1f}%" for c, _, _ in COLS) + " |")
