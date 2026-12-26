#!/usr/bin/env python3
"""One call of one sparse attention implementation on one sample, for Nsight Compute / Nsight Systems.

The call sits inside the NVTX range "qsa" after warm-up and an L2 flush:
    tools/ncu.sh --nvtx --nvtx-include "qsa/" --set full -o profiles/<name> python bench/qsa_profile_target.py stock d69k
Implementations are qsa_bench.py's (stock, file:<path>).
"""
import sys

import torch

import qsa_bench as qb


def main():
    impl, name = sys.argv[1], sys.argv[2]
    inp = qb.qin.make_inputs(name)
    call = qb.make(impl, inp)
    for _ in range(3):
        call()
    torch.empty(512 << 20, dtype=torch.uint8, device="cuda").sum(dtype=torch.int32)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push("qsa")
    call()
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
