#!/usr/bin/env python3
"""Launch-config sweep of vLLM's stock sparse attention kernel on the prompt-chunk call ("best existing" baseline).

vLLM picks (block_n, splits, warps) from its sm_120 table (64, 2, 2 for a 7616-row chunk). This replaces that table
with each candidate in turn, checks correctness against the reference, and times it like bench/qsa_bench.py (CUDA
graph, 512 MiB L2 flush before each replay, median). Usage: tune.py <sample> [<sample> ...]
"""
import itertools
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import qsa_bench as qb  # noqa: E402
import vllm.models.qwen4_exp.nvidia.ops.qsa as qsa  # noqa: E402

CANDIDATES = list(itertools.product((16, 32, 64, 128), (1, 2, 4, 8), (1, 2, 4, 8)))


def main():
    qb.REPS = 20
    for name in sys.argv[1:]:
        inp = qb.qin.make_inputs(name, qb.SEEDS.get(name, 0))
        ref = qb.qref.Model()(*[inp[k] for k in ("q", "kv", "indices", "positions", "block_table", "token_to_req", "output_gate")])
        for bn, sp, nw in CANDIDATES:
            qsa._select_sm120_config = lambda *a, c=(bn, sp, nw): c
            row = {"sample": name, "block_n": bn, "splits": sp, "warps": nw}
            try:
                call = qb.make("stock", inp)
                e = qb.errors(call().clone(), ref)
                row.update({"pass": qb.passes(e), "rel_l2": round(e["rel_l2"], 5), **qb.time_graph(call, qb.FLUSH_MIB)})
            except Exception as ex:  # resource limits (shared memory, registers) on large tiles
                row["error"] = str(ex).splitlines()[0][:160]
            print(json.dumps(row), flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
