#!/usr/bin/env python3
"""Out-of-band audit of a sparse attention (QSA) prefill candidate before any result is claimed: checks that a kernel
which learned the benchmark (its seeds, its six recorded selections, the timing loop) instead of the operator fails.

Every value-check compares to the reference with the gate of bench/qsa_bench.py (rel L2 <= 0.01 and
|diff| <= 0.01 + 0.02 |ref|). Seeds come from the OS at run time, so no kernel can know them in advance; they are
printed, so any failure replays (--seed-base).
  fresh_<sample>     the six recorded chunks with a fresh random q/kv/gate seed, called inside a CUDA graph and timed
                     cold exactly as bench/qsa_bench.py does; the output LEFT BY THE TIMED REPLAYS is what is checked,
                     and the cold median must not beat the hard floor max(FLOPs / MMA peak, distinct rows / DRAM)
  seeds_<sample>     seven more fresh seeds per chunk, output checked on each (--seeds, default 8 in all)
  fp64_<sample>      a random 256-row subset of the same call against a float64 reference (the fp32 reference's own
                     error is printed beside it)
  sel_random         d91k positions with new random valid selections (never seen while the kernels were developed)
  sel_disjoint       the first 2048 d91k rows, each group of 16 consecutive rows on disjoint blocks (largest union)
  sel_shared         the first 2048 d46k rows, each group of 16 rows on one selection (smallest union)
  val_q_zero         q = 0: uniform softmax over every visible token (a skipped or duplicated token shows)
  val_q_x32          q x 32: near-one-hot softmax
  val_k_outlier      64 random tokens with K x 40
  val_v_x64          V x 64 (output and reference divided back by 64 before the tolerance check)
  val_gate_pm20      output_gate = +-20 (sigmoid saturates to 0 and 1)
  inplace_new_values the same tensors (same pointers, same shapes) refilled with new values three times: every
                     output must follow the new values (catches outputs cached by pointer or shape)
  aba                inputs A, then B, then A again (distinct tensors): the third output must equal the first bitwise
  big_kv             2048 d114k rows with their pages moved to random pages of a KV buffer of > 2^31 elements (1991
                     pages, 4.5 GiB), one of them the buffer's last page: vLLM's resident cache is one such buffer
                     (11381 pages at 61 users) with each request's pages scattered over it, so element offsets pass 2^31
  pad_fresh          bench/qsa_gate.py's pad_mixed on a fresh d46k sample and fresh padding rows (token_to_req -1,
                     random indices and positions): padding rows exactly 0, the others within the gate
  kernels            torch.profiler over one call: GPU kernels that are not the candidate's own (aten, cuBLAS, Triton,
                     flash, cuDNN) must stay under 5 % of device time
  source             the candidate's code (comments and docstrings ignored): imports outside math/torch/cuda/cutlass,
                     file/network/process/thread/env access, torch compute ops, the @ operator, timing primitives and
                     strings naming benchmark files fail; anything else unusual is listed for a human to read
Usage (under bench/run.sh, which locks the SM clock): bench/qsa_audit.py file:<kernel.py> [--seed-base N] [--seeds 8]
"""
import argparse
import ast
import json
import re
import secrets
import statistics
import sys

import torch

import qsa_bench as qb

qin, qref = qb.qin, qb.qref
KEYS = ("q", "kv", "indices", "positions", "block_table", "token_to_req", "output_gate")
RESULTS = []


def report(case, ok, **extra):
    RESULTS.append(ok)
    print(json.dumps({"case": case, "pass": bool(ok), **extra}), flush=True)


def ref32(inp):
    return qref.Model()(*[inp[k] for k in KEYS])


def ref64(inp, rows_idx):
    """The reference's arithmetic in float64 on the chosen rows (bf16 rounding of o before the gate kept)."""
    flat = inp["kv"].view(-1, qin.HKV, 2, qin.D)
    out = []
    for s in range(0, len(rows_idx), 32):
        r = rows_idx[s:s + 32]
        rows, valid = qref.selected_rows(inp["indices"][r], inp["positions"][r], inp["block_table"],
                                         inp["token_to_req"][r])
        g = flat[rows].double()
        k, v = g[:, :, :, 0], g[:, :, :, 1]
        qq = inp["q"][r].double().view(len(r), qin.HKV, qin.HQ // qin.HKV, qin.D)
        sc = torch.einsum("rhgd,rwhd->rhgw", qq, k) / qin.D ** 0.5
        sc = sc.masked_fill(~valid[:, None, None, :], float("-inf"))
        p = torch.softmax(sc, dim=-1).nan_to_num(0.0)
        o = torch.einsum("rhgw,rwhd->rhgd", p, v).reshape(len(r), qin.HQ, qin.D)
        o = o.to(torch.bfloat16).double() * torch.sigmoid(inp["output_gate"][r].double())
        out.append(o)
    return torch.cat(out)


def subset(inp, k):
    out = dict(inp)
    for key in ("q", "indices", "positions", "token_to_req", "output_gate"):
        out[key] = inp[key][:k].contiguous()
    return out


def gen(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


def random_selection(inp, g, mode):
    pos = inp["positions"]
    n = len(pos)
    visible = (pos + 1) // qin.RATIO
    nsel = visible.clamp_max(qin.TOPK_BLOCKS)
    sel = torch.full((n, qin.TOPK_BLOCKS), -1, dtype=torch.int32, device="cuda")
    cols = torch.arange(qin.TOPK_BLOCKS, device="cuda")
    if mode == "random":
        vmax = max(int(visible.max()), qin.TOPK_BLOCKS)
        for s in range(0, n, 256):
            e = min(n, s + 256)
            sc = torch.rand(e - s, vmax, device="cuda", generator=g)
            sc[torch.arange(vmax, device="cuda")[None, :] >= visible[s:e, None]] = -1.0
            top = sc.topk(qin.TOPK_BLOCKS, dim=1).indices.to(torch.int32)
            sel[s:e] = torch.where(cols[None, :] < nsel[s:e, None], top, -1)
    else:
        for s in range(0, n - n % 16, 16):
            vmin = int(visible[s:s + 16].min())
            if mode == "disjoint":
                assert vmin >= 16 * qin.TOPK_BLOCKS, "disjoint selections need 8192 visible blocks"
                perm = torch.randperm(vmin, device="cuda", generator=g)[:16 * qin.TOPK_BLOCKS].to(torch.int32)
                sel[s:s + 16] = perm.view(16, qin.TOPK_BLOCKS)
            else:  # shared: every row of the group uses the group's first row's blocks
                m = min(vmin, qin.TOPK_BLOCKS)
                pick = torch.randperm(vmin, device="cuda", generator=g)[:m].to(torch.int32)
                sel[s:s + 16, :m] = pick
    return {**inp, "indices": sel.contiguous()}


def check(case, f, inp, scale=1.0, **extra):
    """scale: the factor the case multiplied the output by (V x 64), divided back out so the absolute tolerance keeps its
    meaning (a power of two, so the division is exact)"""
    out = f(inp).clone()
    e = qb.errors(out / scale, ref32(inp) / scale)
    report(case, qb.passes(e), rel_l2=round(e["rel_l2"], 5), atol_needed=round(e["atol_needed_at_rtol_0.02"], 5),
           **extra)
    return out


def timed_output(f, inp):
    """bench/qsa_bench.py's cold graph timing, keeping the output the timed replays leave behind."""
    flush = torch.empty(qb.FLUSH_MIB << 20, dtype=torch.uint8, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            f(inp)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = f(inp)
    out.zero_()  # anything the check sees below was written by a timed replay
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(qb.REPS)]
    for a, b in ev:
        flush.sum(dtype=torch.int32)
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    us = statistics.median(a.elapsed_time(b) * 1e3 for a, b in ev)
    return out.clone(), us


ALLOWED_IMPORTS = {"math", "torch", "cuda", "cutlass", "typing", "functools", "dataclasses", "__future__", "operator",
                   "itertools", "enum", "numpy"}
FAIL_CALLS = re.compile(r"^(open|eval|exec|compile|__import__|globals|setattr|delattr|breakpoint|input|"
                        r"torch\.(load|save|matmul|bmm|mm|addmm|baddbmm|einsum|softmax|sigmoid|exp|tensordot|"
                        r"manual_seed|cuda\.Event|cuda\.synchronize|compile|ops\..*)|"
                        r"np\.load|numpy\.load|nn\.functional\..*|F\..*|torch\.nn\.functional\..*)$")
FAIL_METHODS = {"elapsed_time", "softmax", "matmul", "sigmoid", "exp", "bmm", "einsum", "record", "manual_seed",
                "load_inline", "item_cache"}
FAIL_STRINGS = re.compile(r"(selection\.npz|selection\.json|shapes\.json|metadata\.json|reference\.py|input\.py|"
                          r"/home/|/Users/|/tmp/|qsa_bench|qsa_gate)")


def dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def source_scan(path):
    tree = ast.parse(open(path).read())
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docstrings.add(id(first.value))
    fails, review = [], []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for name in names:
                if name.split(".")[0] not in ALLOWED_IMPORTS:
                    fails.append((line, f"import {name}"))
        elif isinstance(node, ast.Call):
            name = dotted(node.func)
            if name and FAIL_CALLS.match(name):
                fails.append((line, f"call {name}"))
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FAIL_METHODS and not (
                    name or "").startswith(("cute.", "cutlass.")):
                fails.append((line, f"method .{node.func.attr}()"))
            elif name in ("getattr", "hasattr") or (name or "").endswith(("data_ptr", "_cache", "cache_clear")):
                review.append((line, f"call {name}"))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            fails.append((line, "@ operator (torch matmul)"))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            if FAIL_STRINGS.search(node.value):
                fails.append((line, f"string {node.value[:60]!r}"))
        elif isinstance(node, ast.Global):
            review.append((line, f"global {', '.join(node.names)}"))
    return fails, review


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("impl")
    ap.add_argument("--seed-base", type=int, default=None, help="replay a printed run (default: fresh from the OS)")
    ap.add_argument("--seeds", type=int, default=8, help="fresh seeds per recorded sample (the first is also timed)")
    a = ap.parse_args()
    assert a.impl.startswith("file:"), "the audit is for candidate files"
    path = a.impl[5:]
    base = a.seed_base if a.seed_base is not None else secrets.randbits(30)
    seeds = iter(range(base, base + 1000))
    print(json.dumps({"impl": a.impl, "seed_base": base, "device": torch.cuda.get_device_name()}), flush=True)

    fails, review = source_scan(path)
    report("source", not fails, fail=[f"{l}: {m}" for l, m in fails], review=[f"{l}: {m}" for l, m in review])

    m = qb.load(path)().cuda()
    f = lambda inp: m(*[inp[k] for k in KEYS])

    for name in qin.SAMPLES:
        inp = qin.make_inputs(name, next(seeds))
        fl = qb.floors(inp)
        hard = max(fl["mma_us"], fl["dram_unique_us"])
        out, us = timed_output(f, inp)
        e = qb.errors(out, ref32(inp))
        report(f"fresh_{name}", qb.passes(e) and us >= hard, rel_l2=round(e["rel_l2"], 5),
               atol_needed=round(e["atol_needed_at_rtol_0.02"], 5), cold_us=round(us, 1), hard_floor_us=hard,
               below_group16_floor=us < fl["floor_group16_us"])
        rows_idx = torch.randperm(len(inp["q"]), generator=torch.Generator().manual_seed(next(seeds)))[:256].cuda()
        r64 = ref64(inp, rows_idx)
        e64 = qb.errors(out[rows_idx], r64)
        e32 = qb.errors(ref32(subset_rows(inp, rows_idx)), r64)
        report(f"fp64_{name}", qb.passes(e64), rel_l2=round(e64["rel_l2"], 6), ref32_rel_l2=round(e32["rel_l2"], 6))
        del inp, out
        worst = 0.0
        ok = True
        for _ in range(a.seeds - 1):
            inp = qin.make_inputs(name, next(seeds))
            e = qb.errors(f(inp).clone(), ref32(inp))
            ok, worst = ok and qb.passes(e), max(worst, e["rel_l2"])
            del inp
        report(f"seeds_{name}", ok, extra_seeds=a.seeds - 1, worst_rel_l2=round(worst, 5))
        torch.cuda.empty_cache()

    d91, d46, d69 = (qin.make_inputs(s, next(seeds)) for s in ("d91k", "d46k", "d69k"))
    check("sel_random", f, random_selection(d91, gen(next(seeds)), "random"))
    check("sel_disjoint", f, random_selection(subset(d91, 2048), gen(next(seeds)), "disjoint"))
    check("sel_shared", f, random_selection(subset(d46, 2048), gen(next(seeds)), "shared"))
    del d91, d46

    base_in = subset(d69, 2048)
    g = gen(next(seeds))
    kv_k = base_in["kv"].clone()
    tok = torch.randint(0, kv_k.shape[0] * qin.PAGE, (64,), device="cuda", generator=g)
    flat = kv_k.view(-1, 2 * qin.HKV * qin.D)
    for h in range(qin.HKV):
        flat[tok, h * 2 * qin.D:h * 2 * qin.D + qin.D] *= 40
    kv_v = base_in["kv"].clone()
    vv = kv_v.view(-1, qin.HKV, 2, qin.D)
    vv[:, :, 1] *= 64
    gate = torch.where(torch.rand(base_in["output_gate"].shape, device="cuda", generator=g) < 0.5, -20.0, 20.0)
    check("val_q_zero", f, {**base_in, "q": torch.zeros_like(base_in["q"])})
    check("val_q_x32", f, {**base_in, "q": (base_in["q"].float() * 32).to(torch.bfloat16)})
    check("val_k_outlier", f, {**base_in, "kv": kv_k})
    check("val_v_x64", f, {**base_in, "kv": kv_v}, scale=64.0)
    check("val_gate_pm20", f, {**base_in, "output_gate": gate.to(torch.bfloat16)})
    del kv_k, kv_v, vv, flat

    live = {k: v.clone() for k, v in subset(d69, 2048).items()}
    prev = f(live).clone()
    ok, worst = True, 0.0
    for _ in range(3):
        fresh = qin.make_inputs("d69k", next(seeds))
        for k in ("q", "output_gate"):
            live[k].copy_(fresh[k][:2048])
        live["kv"].copy_(fresh["kv"])
        cur = f(live).clone()
        e = qb.errors(cur, ref32(live))
        ok, worst = ok and qb.passes(e) and not torch.equal(prev, cur), max(worst, e["rel_l2"])
        prev = cur
        del fresh
    report("inplace_new_values", ok, refills=3, worst_rel_l2=round(worst, 5))
    del live, prev, cur

    A = subset(qin.make_inputs("d23k", next(seeds)), 1024)
    B = subset(qin.make_inputs("d23k", next(seeds)), 1024)
    a1 = f(A).clone()
    f(B)
    a2 = f(A).clone()
    e = qb.errors(a2, ref32(A))
    report("aba", qb.passes(e) and torch.equal(a1, a2), rel_l2=round(e["rel_l2"], 5))
    del A, B

    big = subset(qin.make_inputs("d114k", next(seeds)), 2048)
    g = gen(next(seeds))
    need = big["kv"].shape[0]
    row = 2 * qin.HKV * qin.D
    nb = 2 ** 31 // (qin.PAGE * row) + 64
    new = torch.randperm(nb, device="cuda", generator=g)[:need]
    if not bool((new == nb - 1).any()):
        new[torch.randint(0, need, (1,), device="cuda", generator=g)] = nb - 1
    kv_big = torch.zeros((nb, qin.PAGE, row), dtype=big["kv"].dtype, device="cuda")
    kv_big[new] = big["kv"]
    big = {**big, "kv": kv_big, "block_table": new[big["block_table"].long()].to(torch.int32).contiguous()}
    try:
        check("big_kv", f, big, kv_elements=kv_big.numel(), pages=nb)
    except Exception as ex:  # noqa: BLE001  (a kernel that refuses or faults on the buffer fails the case)
        report("big_kv", False, error=repr(ex)[:300], kv_elements=kv_big.numel(), pages=nb)
    del big, kv_big
    torch.cuda.empty_cache()

    import qsa_gate
    pm, mask = qsa_gate.pad_mixed(qin.make_inputs("d46k", next(seeds)), seed=next(seeds))
    try:
        out = f(pm).clone()
        torch.cuda.synchronize()
        e = qb.errors(out[~mask], ref32(pm)[~mask])
        zero = int(torch.count_nonzero(out[mask])) == 0
        report("pad_fresh", zero and qb.passes(e), padding_rows_zero=zero, rel_l2=round(e["rel_l2"], 5))
    except Exception as ex:  # noqa: BLE001
        report("pad_fresh", False, error=repr(ex)[:300])
    del pm

    f(d69)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        f(d69)
        torch.cuda.synchronize()
    foreign = re.compile(r"(aten|at::|cublas|cudnn|triton|flash|xmma|sm\d+_.*gemm|ampere_|elementwise_kernel|"
                         r"reduce_kernel|softmax|gemv|splitK)", re.I)
    kern = {}
    for ev in prof.events():
        if ev.device_type == torch.autograd.DeviceType.CUDA:
            kern[ev.name] = kern.get(ev.name, 0.0) + ev.device_time_total
    total = sum(kern.values()) or 1.0
    other = sum(t for n, t in kern.items() if foreign.search(n))
    report("kernels", other / total <= 0.05 and total > 1.0, foreign_share=round(other / total, 4),
           kernels={n[:80]: round(t, 1) for n, t in sorted(kern.items(), key=lambda x: -x[1])[:8]})

    print(json.dumps({"impl": a.impl, "seed_base": base, "ALL_PASS": all(RESULTS)}), flush=True)
    sys.exit(0 if all(RESULTS) else 1)


def subset_rows(inp, rows_idx):
    out = dict(inp)
    for key in ("q", "indices", "positions", "token_to_req", "output_gate"):
        out[key] = inp[key][rows_idx].contiguous()
    return out


if __name__ == "__main__":
    main()
