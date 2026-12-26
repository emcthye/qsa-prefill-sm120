#!/usr/bin/env python3
"""Final bench of the sparse attention prefill call: every baseline and every milestone kernel, with the timing and the
correctness gate of bench/qsa_bench.py unchanged (CUDA-graph replay, cold = 512 MiB L2 flush before each replay).

Implementations (--impl, separated by spaces):
  stock                 vLLM's Triton kernel at the launch config vLLM picks
  stock@BN,SPLITS,WARPS the same kernel at a given launch config (stock@16,1,4 = "tuned Triton" of the earlier sweep)
  pr75862[@BN,S,W]      vLLM PR 75862's version of that file, at its own config or a given one. The PR reads keys in the
                        coalesced form only when warps >= 4.
  fi_default            flashinfer.sparse.qsa_sparse_paged_attention(backend="default"); it has no launch settings
  fi_b12x[@KV_WARPS]    flashinfer's experimental b12x sparse GQA, direct path; KV_WARPS is 1, 2 (its default) or 4
  fi_b12x_gated[@W]     the same plus the output gate as PyTorch ops inside the timed window
  file:<kernel.py>      a kernel module with class Model

What is outside the timed window, always in the baseline's favour:
  - Both FlashInfer paths take token positions, not block IDs. The conversion is done once, before timing.
  - fi_b12x does not apply the output gate. Its timed call leaves the gate out; the gate is applied afterwards, only for
    the correctness check. fi_b12x_gated shows the cost with the gate included.

The vLLM implementations need the bench environment (.venv); the FlashInfer ones need the newer FlashInfer
(.venv-fi). The final kernel runs in both, to show that the two environments give the same time.
Usage: qsa_final.py --impl "stock fi_default" [--samples d0k,d69k] [--reps 30] [--tag r1] [--out rows.jsonl]
"""
import argparse
import importlib.metadata as md
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qsa_bench as qb  # noqa: E402
from qsa_bench import qin, qref  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PR_FILE = ROOT / "baselines" / "vllm_pr75862_qsa.py"


def token_positions(inp):
    """Each row's selected token positions, valid ones first, -1 after them: (n, 2051) int32, and the valid count.
    Same rule as reference.selected_rows, but logical positions instead of cache rows."""
    idx, pos = inp["indices"], inp["positions"]
    cols = torch.arange(qref.WIDTH, device=idx.device)[None]
    seq = (pos + 1).clamp_min(0)[:, None]
    visible = seq // qin.RATIO
    expanded = visible.clamp_max(qin.TOPK_BLOCKS) * qin.RATIO
    tail_start = visible * qin.RATIO
    in_block = cols < expanded
    col_block = (cols // qin.RATIO).clamp_max(qin.TOPK_BLOCKS - 1).expand(len(idx), -1)
    block = torch.gather(idx.long(), 1, col_block)
    tok = torch.where(in_block, block * qin.RATIO + cols % qin.RATIO, tail_start + cols - expanded)
    valid = torch.where(in_block, block >= 0, cols - expanded < seq - tail_start) & (inp["token_to_req"] >= 0)[:, None]
    tok = torch.where(valid, tok, -1)
    order = torch.argsort((~valid).to(torch.uint8), dim=1, stable=True)
    return tok.gather(1, order).to(torch.int32).contiguous(), valid.sum(1).to(torch.int32)


def kv_views(inp):
    kv = inp["kv"].view(-1, qin.PAGE, qin.HKV, 2, qin.D)
    return kv[:, :, :, 0], kv[:, :, :, 1]


def pr_call(inp, config):
    m = pr_call.__dict__.get("mod")
    if m is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("vllm_pr75862_qsa", PR_FILE)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        pr_call.mod, pr_call.select = m, m._select_sm120_config
    k, v = kv_views(inp)
    out = torch.empty_like(inp["q"])

    def call():
        m._select_sm120_config = pr_call.select if config is None else (lambda *a: config)
        m.qsa_sparse_paged_attention(inp["q"], k, v, inp["indices"], inp["block_table"], inp["token_to_req"], True, out,
                                     output_gate=inp["output_gate"], positions=inp["positions"],
                                     compress_ratio=qin.RATIO)
        return out
    return call


def fi_default_call(inp):
    from flashinfer.sparse import qsa_sparse_paged_attention
    k, v = kv_views(inp)
    tok, count = token_positions(inp)
    packed = torch.cat([tok, count[:, None]], 1).contiguous()
    out = torch.empty_like(inp["q"])

    def call():
        qsa_sparse_paged_attention(inp["q"], k, v, packed, inp["block_table"], inp["token_to_req"], True, out,
                                   output_gate=inp["output_gate"], backend="default")
        return out
    return call


def gate(raw, g):
    return (raw.float() * torch.sigmoid(g.float())).to(torch.bfloat16)


def b12x_call(inp, warps, gated):
    from b12x.attention.qsa._sparse_gqa import launch_sparse_paged_gqa
    k, v = kv_views(inp)
    tok, _ = token_positions(inp)
    raw, out = torch.empty_like(inp["q"]), torch.empty_like(inp["q"])

    def call():
        launch_sparse_paged_gqa(query=inp["q"], key_cache=k, value_cache=v, block_table=inp["block_table"],
                                request_ids=inp["token_to_req"], selected_positions=tok,
                                query_positions=inp["positions"], output=raw, partial_output=None, partial_lse=None,
                                softmax_scale=qin.D ** -0.5, block_n=16, splits=1, direct_kv_warps=warps)
        if gated:
            out.copy_(gate(raw, inp["output_gate"]))
            return out
        return raw
    return call


def make(impl, inp):
    """(timed call, function that turns its output into the operator's output)."""
    same = lambda x: x  # noqa: E731
    if impl.startswith(("file:", "ctl_")):
        return qb.make(impl, inp), same
    name, _, cfg = impl.partition("@")
    cfg = tuple(int(x) for x in cfg.split(",")) if cfg else None
    if name == "stock":
        return qb.stock_call(inp, config=cfg), same
    if name == "pr75862":
        return pr_call(inp, cfg), same
    if name == "fi_default":
        return fi_default_call(inp), same
    if name in ("fi_b12x", "fi_b12x_gated"):
        gated = name.endswith("gated")
        return b12x_call(inp, cfg[0] if cfg else 2, gated), same if gated else (lambda x: gate(x, inp["output_gate"]))
    raise ValueError(impl)


def version(p):
    try:
        return md.version(p)
    except md.PackageNotFoundError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True)
    ap.add_argument("--samples", default=",".join(qin.SAMPLES))
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out")
    ap.add_argument("--cold-only", action="store_true", help="tuning sweeps: skip the back-to-back timing")
    a = ap.parse_args()
    qb.REPS = a.reps
    sink = open(a.out, "a") if a.out else None

    def emit(d):
        line = json.dumps(d)
        print(line, flush=True)
        if sink:
            sink.write(line + "\n")
            sink.flush()

    env = {p: version(p) for p in ("torch", "triton", "vllm", "flashinfer-python", "nvidia-cutlass-dsl")}
    failed = 0
    for name in a.samples.split(","):
        inp = qin.make_inputs(name, qb.SEEDS.get(name, 0))
        ref = qref.Model()(*[inp[k] for k in ("q", "kv", "indices", "positions", "block_table", "token_to_req",
                                              "output_gate")])
        fl = qb.floors(inp)
        for impl in a.impl.split():
            row = {"tag": a.tag, "sample": name, "impl": impl, "reps": a.reps, "env": env, **fl}
            try:
                call, finish = make(impl, inp)
                e = qb.errors(finish(call()).clone(), ref)
                row.update({"pass": qb.passes(e), **e, "cold": qb.time_graph(call, qb.FLUSH_MIB)})
                if not a.cold_only:
                    row["warm"] = qb.time_graph(call, 0)
            except Exception as ex:  # a launch config can exceed shared memory or registers
                row.update({"pass": False, "error": f"{type(ex).__name__}: {str(ex).splitlines()[0][:200] if str(ex) else ''}"})
            failed += not row["pass"]
            emit(row)
            torch.cuda.empty_cache()
        del inp, ref
        torch.cuda.empty_cache()
    sys.exit(1 if failed and not a.cold_only else 0)


if __name__ == "__main__":
    main()
