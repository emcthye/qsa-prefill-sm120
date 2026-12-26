"""vLLM general plugin: save the sparse-attention top-k selection of chosen prefill steps.

Wraps QSAIndexer.forward. Nothing is saved until the file $QSA_DUMP_DIR/ARM exists (armed after start-up, so the
warm-up steps are not counted). After arming, every indexer call with >= QSA_DUMP_MIN_N rows is a prefill call;
calls are numbered in order, 10 per step (one per full-attention layer), and the steps listed in QSA_DUMP_STEPS
(0-based, default all) are saved as <dir>/step<S>_layer<L>.pt holding {"selected": int32 [n, 512], "positions": int64 [n]}.
Decode steps (CUDA graphs, n <= 64) are never touched.
"""
import os

import torch

_state = {"calls": 0}


def register():
    d = os.environ.get("QSA_DUMP_DIR")
    if not d:
        return
    from vllm.models.qwen4_exp.nvidia import qsa_indexer as qi

    raw = os.environ.get("QSA_DUMP_STEPS", "all")
    steps = None if raw == "all" else {int(s) for s in raw.split(",")}
    min_n = int(os.environ.get("QSA_DUMP_MIN_N", "4096"))
    layers = int(os.environ.get("QSA_DUMP_LAYERS", "10"))
    orig = qi.QSAIndexer.forward
    if getattr(orig, "_qsa_dump", False):
        return

    def forward(self, projected_qk, positions, out=None, **kw):
        res = orig(self, projected_qk, positions, out, **kw)
        n = projected_qk.shape[0]
        if n >= min_n and os.path.exists(os.path.join(d, "ARM")):
            i = _state["calls"]
            _state["calls"] += 1
            step, layer = divmod(i, layers)
            if steps is None or step in steps:
                pos = positions if positions.dim() == 1 else positions[0]
                torch.save({"selected": res[0][:n].to(torch.int32).cpu(), "positions": pos[:n].cpu()},
                           os.path.join(d, f"step{step}_layer{layer}.pt"))
        return res

    forward._qsa_dump = True
    qi.QSAIndexer.forward = forward
