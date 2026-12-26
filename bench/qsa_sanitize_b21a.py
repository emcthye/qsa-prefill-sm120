#!/usr/bin/env python3
"""One B21a call for compute-sanitizer, on the first rows of d69k: with NaN in the values of 12 tokens, or as recorded.

Usage: bench/qsa_sanitize_b21a.py <rows> [clean]      tools/sanitize_b21a.sh runs it under all four tools.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import torch  # noqa: E402
import qsa_gate as g  # noqa: E402
import qsa_nonfinite as nf  # noqa: E402

kernel = g.candidate(f"file:{ROOT}/kernels/cute_dsl/B21a_qsa_nonfinite_values.py")
inp = g.rows(g.qin.make_inputs("d69k", g.qb.SEEDS["d69k"]), int(sys.argv[1]))
if sys.argv[2:] == ["clean"]:
    out = kernel(inp)
    torch.cuda.synchronize()
    print("clean call ran, within limits:", g.qb.passes(g.qb.errors(out, g.run_ref(inp))))
else:
    poisoned, hit = nf.poison(inp, float("nan"))
    out = kernel(poisoned)
    torch.cuda.synchronize()
    print("NaN call ran, right rows:", torch.equal(nf.nonfinite_rows(out), hit), int(hit.sum()))
