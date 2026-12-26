"""The correctness gate as a pytest. Needs an sm_120 GPU with about 10 GB free.
B20p must pass all 20 cases of bench/qsa_gate.py. A kernel with a deliberate bug (each query loses its last selected
block) must fail bench/qsa_bench.py's check, which shows that the check can catch a real mistake."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sm120 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
pytestmark = pytest.mark.skipif(not sm120, reason="needs an sm_120 GPU")


def run(*args):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    return r, [json.loads(line) for line in r.stdout.splitlines() if line.startswith("{")]


def test_b20p_passes_every_case():
    r, rows = run("bench/qsa_gate.py", "file:kernels/cute_dsl/B20p_qsa_padding_rows.py")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert sum("case" in x for x in rows) == 20 and all(x["pass"] for x in rows if "case" in x)


@pytest.mark.parametrize("control", ["ctl_drop_last_block", "ctl_shift_block"])
def test_deliberate_bug_is_caught(control):
    _, rows = run("bench/qsa_bench.py", "--impl", control, "--samples", "d69k", "--no-time")
    checks = [x for x in rows if x.get("impl") == control]   # the first line only describes the setup
    assert len(checks) == 1 and checks[0]["pass"] is False
