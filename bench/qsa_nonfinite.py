#!/usr/bin/env python3
"""Values that are not finite, and very large keys: the cases in which B20p gives NaN where it should not.

  large_keys_<x>   d69k with the keys multiplied by x: no output may be NaN or infinite
  <value>_values   d69k with NaN or an infinity in the values of 12 tokens that few rows select: exactly the rows that
                   select one of them may be non-finite, and the others must pass the usual limits
  nan_two_req      the same with rows of two requests in one group of 16
  nan_repeat       the clean call after a NaN call gives the same bits as before it
Prints one JSON line per case. Exit code 1 if a case fails.
Usage: bench/qsa_nonfinite.py file:<kernel.py> [--time]
  --time   only time one call as recorded and with NaN in the values of 1 and of 12 tokens (GPU time, median of 15)
"""
import json
import sys

import torch

import qsa_gate as g

qb, qin, qref = g.qb, g.qin, g.qref


def poison(inp, value, tokens=12):
    """A copy of inp with `value` in the values of some tokens, and the rows that select one of them."""
    rows, valid = qref.selected_rows(inp["indices"], inp["positions"], inp["block_table"], inp["token_to_req"])
    rows = torch.where(valid, rows, -1)
    users = torch.bincount(rows[valid])
    kv = inp["kv"].clone()
    flat = kv.view(-1, 2, 2, 256)
    hit = torch.zeros(len(rows), dtype=torch.bool, device=rows.device)
    for r in torch.linspace(0, len(rows) - 1, tokens).long().tolist():
        own = rows[r][valid[r]]
        t = own[users[own].argmin()]                  # the token of this row that the fewest rows select
        flat[t, :, 1] = value
        hit |= (rows == t).any(1)
    return {**inp, "kv": kv}, hit


def nonfinite_rows(out):
    return (~torch.isfinite(out)).flatten(1).any(1)


def gpu_us(f, inp):
    a, b, us = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), []
    for _ in range(18):
        a.record()
        f(inp)
        b.record()
        torch.cuda.synchronize()
        us.append(a.elapsed_time(b) * 1000)
    return round(sorted(us[3:])[7], 1)


def timing(f):
    base = qin.make_inputs("d69k", qb.SEEDS["d69k"])
    print(json.dumps({"case": "clean", "us": gpu_us(f, base)}))
    for n in (1, 12):
        poisoned, hit = poison(base, float("nan"), n)
        print(json.dumps({"case": f"nan_in_{n}_tokens", "selecting_rows": int(hit.sum()), "us": gpu_us(f, poisoned)}))


def main():
    f = g.candidate(sys.argv[1])
    if sys.argv[2:] == ["--time"]:
        return timing(f)
    ok = True

    def report(case, **r):
        nonlocal ok
        ok &= r["pass"]
        print(json.dumps({"impl": sys.argv[1], "case": case, **r}), flush=True)

    base = qin.make_inputs("d69k", qb.SEEDS["d69k"])
    for x in (1e8, 1e12):
        kv = base["kv"].clone().view(-1, 2, 2, 256)
        kv[:, :, 0] *= x
        bad = int(nonfinite_rows(f({**base, "kv": kv.view_as(base["kv"])})).sum())
        report(f"large_keys_{x:.0e}", rows=len(base["q"]), nonfinite_rows=bad, **{"pass": bad == 0})
        del kv
    two = g.rows(base, 1000)
    two["block_table"] = torch.stack([two["block_table"][0], two["block_table"][0]]).contiguous()
    two["token_to_req"] = (torch.arange(1000, device="cuda") // 24 % 2).to(base["token_to_req"].dtype)
    for name, inp, value in (("nan_values", base, float("nan")), ("inf_values", base, float("inf")),
                             ("neg_inf_values", base, float("-inf")), ("nan_two_req", two, float("nan"))):
        ref = g.run_ref(inp)
        before = f(inp).clone()
        poisoned, hit = poison(inp, value)
        out = f(poisoned)
        bad = nonfinite_rows(out)
        # the rows that select no such value, against the reference of the clean call
        same_rows = torch.equal(bad, hit)
        limits = qb.passes(qb.errors(torch.where(hit[:, None, None], ref, out), ref))
        report(name, rows=len(hit), selecting_rows=int(hit.sum()), nonfinite_rows=int(bad.sum()),
               other_rows_nonfinite=int((bad & ~hit).sum()), other_rows_within_limits=bool(limits),
               **{"pass": bool(same_rows and limits)})
        if name == "nan_values":
            again = torch.equal(f(inp), before)
            report("nan_repeat", same_bits=again, **{"pass": again})
    sys.exit(not ok)


if __name__ == "__main__":
    main()
