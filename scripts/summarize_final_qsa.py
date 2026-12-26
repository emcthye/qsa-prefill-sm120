#!/usr/bin/env python3
"""Summarize a scripts/final_bench_qsa.sh folder.
Final: per implementation and depth, the median over rounds of each round's median, and the widest p10-p90 band of any
round; the geometric mean over depths; B20p's speed-up over every baseline; and the share of the grouped-read floor.
Tune (--tune): the fastest setting of each baseline by geometric mean over depths, among settings that pass everywhere.
Usage: scripts/summarize_final_qsa.py [--tune] <out_dir>"""
import argparse
import collections
import glob
import json
import math
import os
import statistics

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--tune", action="store_true")
a = ap.parse_args()
FINAL = "B20p"


def rows(pattern):
    for f in sorted(glob.glob(os.path.join(a.out_dir, pattern))):
        for line in open(f):
            yield json.loads(line)


def geomean(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


def depth(s):
    return int(s.strip("dk"))


if a.tune:
    by = collections.defaultdict(dict)
    for r in rows("tune-*.jsonl"):
        by[r["impl"]][r["sample"]] = r
    depths = {s for d in by.values() for s in d}
    ok = {i: geomean([r["cold"]["us_median"] for r in d.values()]) for i, d in by.items()
          if set(d) == depths and all(r["pass"] for r in d.values())}
    print(f"# Tuning sweep ({len(depths)} depths, cold, geometric mean)\n")
    for fam in ("stock", "pr75862", "fi_b12x"):
        mine = sorted((us, i) for i, us in ok.items() if i.split("@")[0] == fam)
        tried = sum(i.split("@")[0] == fam for i in by)
        if not tried:
            continue
        print(f"## {fam}: {len(mine)} of {tried} settings pass at every depth\n")
        for us, i in mine[:5]:
            print(f"- `{i}` {us:.1f} us")
        if fam in ok:
            print(f"- its own setting: `{fam}` {ok[fam]:.1f} us")
        print()
    raise SystemExit

data = collections.defaultdict(lambda: collections.defaultdict(list))
bad = []
for r in rows("r[0-9]*-*.jsonl"):
    where = r["tag"].split("-")[1]                     # V = bench environment, F = newer FlashInfer environment
    name = os.path.basename(r["impl"][5:]).split("_")[0] if r["impl"].startswith("file:") else r["impl"]
    if where == "F" and name == FINAL:
        name = FINAL + " (FlashInfer env)"
    if not r["pass"]:
        bad.append((name, r["sample"], r.get("error", f'rel L2 {r.get("rel_l2")}')))
    if "cold" in r:
        data[name][r["sample"]].append(r)
depths = sorted({s for d in data.values() for s in d}, key=depth)
floor = {s: next(d[s][0]["floor_group16_us"] for d in data.values() if s in d) for s in depths}

for kind in ("cold", "warm"):
    us = {n: {s: statistics.median(r[kind]["us_median"] for r in rs) for s, rs in d.items()} for n, d in data.items()}
    print(f"# {kind}: us per call, median over rounds [widest p10-p90 of any round]\n")
    print("| implementation | " + " | ".join(depths) + " | geomean |\n|---|" + "---|" * (len(depths) + 1))
    full = {}
    for n in us:
        cells = []
        for s in depths:
            rs = data[n].get(s)
            cells.append("-" if not rs else f"{us[n][s]:.1f} [{min(r[kind]['us_p10'] for r in rs):.0f}-"
                                            f"{max(r[kind]['us_p90'] for r in rs):.0f}]")
        if set(us[n]) == set(depths):
            full[n] = geomean(us[n].values())
        print(f"| {n} | " + " | ".join(cells) + f" | {full[n]:.1f} |" if n in full else f"| {n} | " + " | ".join(cells) + " | - |")
    print("| floor, 16 queries sharing reads | " + " | ".join(f"{floor[s]:.1f}" for s in depths) +
          f" | {geomean(floor.values()):.1f} |\n")
    if FINAL not in full:
        continue
    print(f"## {FINAL} speed-up ({kind})\n\n| over | " + " | ".join(depths) + " | geomean | range |\n|---|" + "---|" * (len(depths) + 2))
    for n in full:
        if n.startswith("B"):
            continue
        x = [us[n][s] / us[FINAL][s] for s in depths]
        print(f"| {n} | " + " | ".join(f"{v:.2f}x" for v in x) + f" | {full[n] / full[FINAL]:.2f}x | {min(x):.2f}-{max(x):.2f}x |")
    print(f"\n{FINAL} time / floor: " + ", ".join(f"{s} {us[FINAL][s] / floor[s]:.2f}" for s in depths) +
          f"; geomean {full[FINAL] / geomean(floor.values()):.2f}\n")
print("Failures: " + ("none" if not bad else "; ".join(f"{n} {s}: {e}" for n, s, e in bad)))
