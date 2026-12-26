#!/usr/bin/env python3
"""Pick the sparse attention prefill samples for bench/op/qwen4_qsa_prefill from recorded top-k selections.

Source: out/qsa_dump/step{S}_layer{L}.pt, written by bench/study/qsa_overlap (vLLM in the 61-user setup, two 126K-token LongBench
prompts sent one at a time; steps 0-16 = prompt 0, 17-33 = prompt 1; 10 sparse layers). Each file holds one prompt
chunk's selection: "selected" int32 [n, 512] block IDs (request-relative, valid first, -1 padded) and "positions".
For each depth (a full 7616-row chunk of prompt 0) the layer whose union of 16 neighbouring queries is the median
of the 10 layers is kept (results/study/qsa-overlap/overlap.jsonl), so a sample is typical, not best or worst.
Output: bench/op/qwen4_qsa_prefill/selection.npz with keys "<name>_selected", "<name>_positions" and a json index.
Usage: python bench/trace/select_qsa_samples.py
"""
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DUMP = ROOT / "out" / "qsa_dump"
OP = ROOT / "bench" / "op" / "qwen4_qsa_prefill"
STEPS = {"d0k": 0, "d23k": 3, "d46k": 6, "d69k": 9, "d91k": 12, "d114k": 15}  # chunk start = 7616 x step

rows = [json.loads(l) for l in open(ROOT / "results" / "study" / "qsa-overlap" / "overlap.jsonl")]
out, index = {}, {}
for name, step in STEPS.items():
    cands = sorted((r for r in rows if r["step"] == step), key=lambda r: r["tiles"]["16"]["union_over_512"])
    pick = cands[len(cands) // 2]
    d = torch.load(DUMP / f"step{step}_layer{pick['layer']}.pt")
    sel, pos = d["selected"].numpy().astype(np.int32), d["positions"].numpy().astype(np.int64)
    assert sel.shape == (7616, 512) and pos[0] == 7616 * step and pos[-1] == pos[0] + 7615
    out[f"{name}_selected"], out[f"{name}_positions"] = sel, pos
    index[name] = {"step": step, "layer": pick["layer"], "rows": int(sel.shape[0]), "first_position": int(pos[0]),
                   "context_tokens": int(pos[-1] + 1), "union16_over_512": pick["tiles"]["16"]["union_over_512"],
                   "chunk_distinct_blocks": pick["chunk_distinct_blocks"]}
np.savez_compressed(OP / "selection.npz", **out)
(OP / "selection.json").write_text(json.dumps(index, indent=1) + "\n")
print(json.dumps(index, indent=1))
