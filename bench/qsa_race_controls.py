#!/usr/bin/env python3
"""Run B20p and three changed copies of it under compute-sanitizer's racecheck, to show that its clean report means
something.

  B20p     the kernel unchanged
  offset   the arrival's address is not broadcast, so the compiler folds an offset into it. The barriers, their order
           and the instruction are the same. racecheck reports races for this form that are not there.
  early    each thread arrives at the barrier without waiting for its copies to land, which is a real race
  nowait   nobody waits at the barrier of one of the buffer slots, which is a real race

Each copy has one line or one instruction changed and is written to out/race-controls/.
Usage: tools/racecheck.sh, or: python bench/qsa_race_controls.py <form> [sample] [rows]
With "padding" as a fourth argument, every third row is a padding row.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
form = sys.argv[1]
sample = sys.argv[2] if len(sys.argv) > 2 else "d69k"
n = int(sys.argv[3]) if len(sys.argv) > 3 else 33
text = (ROOT / "kernels/cute_dsl/B20p_qsa_padding_rows.py").read_text()


def edit(old, new):
    global text
    assert text.count(old) == 1, f"{old!r} is in the kernel {text.count(old)} times"
    text = text.replace(old, new)


assert form in ("B20p", "offset", "early", "nowait"), form
if form == "offset":
    edit("shfl.sync.idx.b32 mba, $0, 0, 31, -1;", "mov.b32 mba, $0;")
if form == "early":
    edit("        _cp_async_mbar_arrive_noinc(addr)\n", "        _mbar_arrive(addr)\n")
if form == "nowait":
    edit("        _mbar_wait(bar_addr + 8 * s, (b // ns) & 1)\n",
         "        if cutlass.const_expr(s != 1):\n            _mbar_wait(bar_addr + 8 * s, (b // ns) & 1)\n")
path = ROOT / "out/race-controls" / f"B20p_{form}.py"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(text)

import torch  # noqa: E402
import qsa_gate as gate  # noqa: E402

inp = gate.rows(gate.qin.make_inputs(sample, gate.qb.SEEDS[sample]), n)
if sys.argv[4:] == ["padding"]:
    inp["token_to_req"] = inp["token_to_req"].clone()
    inp["token_to_req"][::3] = -1
out = gate.candidate(f"file:{path}")(inp).clone()
torch.cuda.synchronize()
ok = gate.qb.passes(gate.qb.errors(out, gate.run_ref(inp)))
print(form, sample, n, "rows,", int((inp["token_to_req"] < 0).sum()), "padding rows, output within the limits:", ok, flush=True)
