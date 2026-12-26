"""Inputs for the Qwen4-35B-A3B sparse attention (QSA) prefill call (BF16), as served by vLLM in the 61-user setup on one
RTX PRO 6000 Blackwell (61 users at 128K context, chunked prefill, max-num-batched-tokens 8192, HiSparse).

What is real:
  selection   each query's 512 selected blocks of 4 tokens (request-relative block IDs, valid first, -1 padded) and
              its position, recorded from vLLM in the 61-user setup on LongBench prompts of 126K tokens (selection.npz, picked by
              bench/trace/select_qsa_samples.py; selection.json says which chunk and layer). One sample = one full
              7616-row prompt chunk at one layer, at six depths: chunk start 0, 23K, 46K, 69K, 91K, 114K tokens.
  layout      the cache the prefill call reads in the 61-user setup: HiSparse stages the request's whole context into a fresh
              buffer of [blocks, 1088, 1024] bf16 (page = 1088 tokens; one row = one token = 2048 bytes, K then V for KV head 0,
              then K then V for KV head 1, 256 dims each), read through a block table. The buffer holds every
              token up to the chunk's end (context_tokens), so its size grows with depth: 30 MB at the first chunk,
              ~250 MB at the deepest, against a 128 MiB L2.
Synthetic (values do not change what a kernel reads; they set realistic magnitudes for the correctness check):
  q, K, V     normal, std 1 (Q and K follow per-head RMSNorm in the model)
  output_gate normal, std 1 (the kernel multiplies its output by sigmoid(gate))
Geometry: 16 query heads, 2 KV heads (8 query heads per KV head), head_dim 256, compress ratio 4, 512 selected blocks
+ the open group's causal tail = up to 2051 tokens per query.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

HQ, HKV, D, PAGE, RATIO, TOPK_BLOCKS = 16, 2, 256, 1088, 4, 512
HERE = Path(__file__).resolve().parent
SAMPLES = json.loads((HERE / "selection.json").read_text())


def make_inputs(name: str, seed: int = 0) -> dict:
    z = np.load(HERE / "selection.npz")
    sel = torch.from_numpy(z[f"{name}_selected"]).cuda()
    pos = torch.from_numpy(z[f"{name}_positions"]).cuda()
    n, ctx = sel.shape[0], int(pos[-1].item()) + 1
    blocks = -(-ctx // PAGE)
    g = torch.Generator(device="cuda").manual_seed(seed)
    kv = torch.randn(blocks, PAGE, HKV * 2 * D, device="cuda", dtype=torch.bfloat16, generator=g)
    q = torch.randn(n, HQ, D, device="cuda", dtype=torch.bfloat16, generator=g)
    gate = torch.randn(n, HQ, D, device="cuda", dtype=torch.bfloat16, generator=g)
    return {"q": q, "kv": kv, "indices": sel.contiguous(), "positions": pos.contiguous(),
            "block_table": torch.arange(blocks, device="cuda", dtype=torch.int32)[None, :].contiguous(),
            "token_to_req": torch.zeros(n, device="cuda", dtype=torch.int32), "output_gate": gate}


def _make_inputs(sample: str = "d69k", seed: int = 0) -> dict:
    """One shape = one sample (shapes.json). Same dict as make_inputs; keys match reference.Model.forward."""
    return make_inputs(sample, seed)


def get_inputs(name: str = "d69k", seed: int = 0) -> list:
    i = make_inputs(name, seed)
    return [i["q"], i["kv"], i["indices"], i["positions"], i["block_table"], i["token_to_req"], i["output_gate"]]
