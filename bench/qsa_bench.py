#!/usr/bin/env python3
"""Time and check sparse attention (QSA) prefill implementations on the qwen4_qsa_prefill operator's own inputs.

Implementations:
  stock            what vLLM runs in the 61-user setup for the prompt-chunk rows: ops.qsa.qsa_sparse_paged_attention with
                   use_prefill_config=True over the staged cache, logical block IDs + block table (Triton split-K
                   kernel + merge, launch config chosen by vLLM's own sm_120 table)
  triton_tuned     the same Triton kernel at the fastest passing launch config of the 64-config sweep in
                   bench/study/qsa_tune (block_n 16, 1 split, 4 warps at both depths swept; with 1 split no merge runs)
  file:<path.py>   any module exposing class Model with the reference's forward signature
Controls (must FAIL the correctness gate; they show the gate catches real bugs):
  ctl_drop_last_block   stock with each row's last selected block removed (one of up to 512)
  ctl_shift_block       stock with every selected block ID moved by +1 (reads the neighbouring block)

Timing: the call is captured in a CUDA graph and replayed REPS times, two ways:
  cold   a read-only pass over FLUSH_MIB evicts L2 before every replay (outside the timed window)
  warm   no flush: replays back to back, so whatever the previous replay left in L2 is reused
In the model the staged cache is written by HiSparse's gather just before this call, so the truth is between the two.
Floors per sample (rates measured on this card at 2250 MHz, microbench/l2, rowgather, mma, dram):
  reads          every query reads each of its tokens' K and V for both KV heads once: tokens x 2048 B
  floor_today    max(reads / 7.1 TB/s L2, FLOPs / 431.9 TFLOP/s, distinct rows x 2048 B / 1537 GB/s DRAM)
                 = today's design (each query on its own) when its working set stays in L2. microbench/rowgather:
                 scattered 256 B-2 KB rows read at ~7.1 TB/s up to ~150 MiB, 2.9 TB/s at 256 MiB, 2.0 at 512 MiB.
  working_set    distinct rows the chunk touches x 2048 B (vs the ~150 MiB knee)
  floor_group16  the grouped design (the B kernels): 16 consecutive queries share one gather of the UNION of their tokens,
                 and every query of the group scores every union token (masked) on the tensor cores:
                 max(union rows x 2048 B / 7.1 TB/s, 16 x union tokens x 16 heads x 256 x 4 FLOP / 431.9 TFLOP/s)
Run under bench/run.sh (locks the SM clock).  Usage: bench/qsa_bench.py [--impl a,b,...] [--samples d0k,...]
"""
import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
OP = ROOT / "bench" / "op" / "qwen4_qsa_prefill"
sys.path.insert(0, str(OP))
import input as qin  # noqa: E402
import reference as qref  # noqa: E402

L2_GBPS, DRAM_GBPS, MMA_TFLOPS = 7100.0, 1537.0, 431.9
FLUSH_MIB, REPS = 512, 30
SEEDS = {v["input_kwargs"]["sample"]: v["input_kwargs"]["seed"] for v in json.loads((OP / "shapes.json").read_text()).values()}
TOL = {"rel_l2": 0.01, "atol": 0.01, "rtol": 0.02}  # this project's own choice; checked against stock's own error


def load(path, name="Model"):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, name)


TUNED = (16, 1, 4)  # (block_n, splits, warps), results/study/qsa-tune/tune.jsonl


def stock_call(inp, indices=None, config=None):
    import vllm.models.qwen4_exp.nvidia.ops.qsa as qsa
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
    stock_select = getattr(qsa, "_stock_select", qsa._select_sm120_config)
    qsa._stock_select = stock_select
    qsa._select_sm120_config = stock_select if config is None else (lambda *a: config)
    kv = inp["kv"].unflatten(-1, (qin.HKV, 2 * qin.D)).transpose(1, 2)        # vLLM kv_view
    k_cache, v_cache = kv.transpose(1, 2).split(qin.D, dim=-1)                 # vLLM attend()
    idx = inp["indices"] if indices is None else indices
    out = torch.empty_like(inp["q"])

    def call():
        qsa._select_sm120_config = stock_select if config is None else (lambda *a: config)
        qsa_sparse_paged_attention(inp["q"], k_cache, v_cache, idx, inp["block_table"], inp["token_to_req"], True,
                                   out, output_gate=inp["output_gate"], positions=inp["positions"],
                                   compress_ratio=qin.RATIO)
        return out
    return call


def make(impl, inp):
    if impl == "stock":
        return stock_call(inp)
    if impl == "triton_tuned":
        return stock_call(inp, config=TUNED)
    if impl == "ctl_drop_last_block":
        idx = inp["indices"].clone()
        nvalid = (idx >= 0).sum(1)
        r = torch.arange(len(idx), device=idx.device)
        keep = nvalid > 0
        idx[r[keep], nvalid[keep] - 1] = -1
        return stock_call(inp, idx)
    if impl == "ctl_shift_block":
        idx = inp["indices"].clone()
        idx = torch.where(idx >= 0, idx + 1, idx)
        return stock_call(inp, idx)
    if impl.startswith("file:"):
        m = load(impl[5:])().cuda()
        args = [inp[k] for k in ("q", "kv", "indices", "positions", "block_table", "token_to_req", "output_gate")]
        return lambda: m(*args)
    raise ValueError(impl)


def errors(out, ref):
    o, r = out.double(), ref.double()
    d = (o - r).abs()
    return {"rel_l2": float((o - r).norm() / r.norm().clamp_min(1e-30)), "max_abs": float(d.max()),
            "atol_needed_at_rtol_0.02": float((d - 0.02 * r.abs()).clamp_min(0).max())}


def passes(e):
    return e["rel_l2"] <= TOL["rel_l2"] and e["atol_needed_at_rtol_0.02"] <= TOL["atol"]


def time_graph(call, flush_mib):
    flush = torch.empty(max(flush_mib, 1) << 20, dtype=torch.uint8, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        call()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(REPS)]
    for _ in range(3):
        g.replay()
    for a, b in ev:
        if flush_mib:
            flush.sum(dtype=torch.int32)
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    us = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
    return {"us_median": round(statistics.median(us), 1), "us_p10": round(us[len(us) // 10], 1),
            "us_p90": round(us[(9 * len(us)) // 10], 1)}


def floors(inp):
    rows, valid = qref.selected_rows(inp["indices"], inp["positions"], inp["block_table"], inp["token_to_req"])
    tokens = int(valid.sum())
    distinct = int(torch.unique(rows[valid]).numel())
    reads = tokens * 2048
    l2 = reads / L2_GBPS / 1e3
    mma = tokens * qin.HQ * qin.D * 4 / MMA_TFLOPS / 1e6
    dram = distinct * 2048 / DRAM_GBPS / 1e3
    g = 16
    n = len(rows) // g * g
    r = torch.where(valid[:n], rows[:n], -1).view(-1, g * rows.shape[1]).sort(1).values
    uniq = ((r[:, 1:] != r[:, :-1]) & (r[:, 1:] >= 0)).sum(1) + (r[:, 0] >= 0).long()
    union = int(uniq.sum())
    g_l2 = union * 2048 / L2_GBPS / 1e3
    g_mma = g * union * qin.HQ * qin.D * 4 / MMA_TFLOPS / 1e6
    return {"tokens_per_query": round(tokens / len(rows), 1), "reads_gb": round(reads / 1e9, 2),
            "working_set_mib": round(distinct * 2048 / 2 ** 20, 1), "cache_mib": round(inp["kv"].numel() * 2 / 2 ** 20, 1),
            "l2_us": round(l2, 1), "mma_us": round(mma, 1), "dram_unique_us": round(dram, 1),
            "floor_today_us": round(max(l2, mma, dram), 1), "group16_union_over_query": round(union * g / tokens, 2),
            "group16_l2_us": round(g_l2, 1), "group16_mma_us": round(g_mma, 1),
            "floor_group16_us": round(max(g_l2, g_mma, dram), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="stock,ctl_drop_last_block,ctl_shift_block")
    ap.add_argument("--samples", default=",".join(qin.SAMPLES))
    ap.add_argument("--no-time", action="store_true")
    a = ap.parse_args()
    print(json.dumps({"device": torch.cuda.get_device_name(), "tolerance": TOL, "reps": REPS}), flush=True)
    for name in a.samples.split(","):
        inp = qin.make_inputs(name, SEEDS.get(name, 0))
        ref = qref.Model()(*[inp[k] for k in ("q", "kv", "indices", "positions", "block_table", "token_to_req",
                                              "output_gate")])
        fl = floors(inp)
        for impl in a.impl.split(","):
            call = make(impl, inp)
            e = errors(call().clone(), ref)
            row = {"sample": name, **qin.SAMPLES[name], "impl": impl, "pass": passes(e), **e, **fl}
            if not a.no_time and not impl.startswith("ctl_"):
                c, w = time_graph(call, FLUSH_MIB), time_graph(call, 0)
                row.update({"cold": c, "warm": w,
                            "pct_of_floor_today_cold": round(100 * fl["floor_today_us"] / c["us_median"], 1),
                            "pct_of_floor_today_warm": round(100 * fl["floor_today_us"] / w["us_median"], 1)})
            print(json.dumps(row), flush=True)
        del inp, ref
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
