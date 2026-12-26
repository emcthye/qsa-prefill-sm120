#!/usr/bin/env python3
"""Three B20p calls for compute-sanitizer: 129 rows, 1,000 rows, and real rows mixed with padding rows.

Usage: tools/sanitize.sh python bench/qsa_sanitize_cases.py
tools/racecheck.sh runs the race checker, on smaller calls and with controls.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import torch  # noqa: E402
import qsa_gate as g  # noqa: E402

kernel = g.candidate(f"file:{ROOT}/kernels/cute_dsl/B20p_qsa_padding_rows.py")
d69k = g.qin.make_inputs("d69k", g.qb.SEEDS["d69k"])
d46k = g.qin.make_inputs("d46k", g.qb.SEEDS["d46k"])
for name, inp in (("n_129", g.rows(d69k, 129)), ("n_1000", g.rows(d69k, 1000)), ("pad_mixed", g.pad_mixed(d46k)[0])):
    kernel(inp)
    torch.cuda.synchronize()
    print(name, "ran", flush=True)
