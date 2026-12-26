#!/usr/bin/env python3
"""A few Nsight Compute counters per kernel, as CSV: time, tensor cores, L2, DRAM.

Usage: tools/ncu_counters.py <report.ncu-rep> [...]     needs `ncu` on the PATH, no GPU and no root access
"""
import csv
import subprocess
import sys
from pathlib import Path

COLUMNS = {
    "gpu__time_duration.sum": "time",
    "sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.sum.pct_of_peak_sustained_elapsed": "tensor-core rate, % of peak",
    "lts__t_sectors.avg.pct_of_peak_sustained_elapsed": "L2, % of peak",
    "dram__bytes_op_read.sum.pct_of_peak_sustained_elapsed": "DRAM read rate, % of peak",
    "dram__bytes_op_read.sum": "DRAM read",
}
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(["report", "kernel", *COLUMNS.values()])
for path in sys.argv[1:]:
    text = subprocess.run(["ncu", "--import", path, "--page", "raw", "--csv"], capture_output=True, text=True, check=True).stdout
    rows = list(csv.DictReader(line for line in text.splitlines() if line.startswith('"')))
    units = rows[0]
    for r in rows[1:]:
        kernel = next(k for k in ("UnionPrep", "OrderPerm", "GroupedAttention") if k in r["Kernel Name"])
        out.writerow([Path(path).stem, kernel, *(f"{r[c]} {units[c]}".strip() for c in COLUMNS)])
