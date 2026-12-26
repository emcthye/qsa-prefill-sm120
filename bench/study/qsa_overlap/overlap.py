"""Sparse-attention overlap test, step 2: how many distinct KV blocks do neighbouring queries select?

Reads out/qsa_dump/step<S>_layer<L>.pt (from run.sh). Each query row holds its 512 selected compressed blocks
(4 tokens each, -1 = unused). For tiles of T consecutive queries it counts the union U of their blocks, then
compares two designs per layer and chunk:
  today  - every query loads its own 2051 KV rows (2048 selected + 3 open-tail), 2048 B per row (2 KV heads x 256
           dims x K,V x bf16), from L2. Compute = 7616 q x 16 heads x 2051 keys x 256 dims x 4 FLOP per chunk.
  tile T - a tile loads the union once: 4U + T + 3 rows; each query scores every row of its tile's union (masked),
           so compute grows by (4U + T + 3) / 2051.
Floor of a design = max(compute at the measured 431.9 TFLOP/s mma peak, L2 bytes at the measured ~7.1 TB/s re-read
rate, the chunk's distinct blocks read once from DRAM at 1537 GB/s).
Usage: python bench/study/qsa_overlap/overlap.py [dump_dir=out/qsa_dump] > results/study/qsa-overlap/overlap.jsonl
"""
import glob, json, os, re, sys
import torch

D = sys.argv[1] if len(sys.argv) > 1 else "out/qsa_dump"
ROW_B, ROWS_Q, HEADS, HDIM = 2048, 2051, 16, 256
MMA, L2BW, DRAM = 431.9e12, 7.1e12, 1537e9
TILES = (16, 32, 64, 128, 256)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def union_sizes(sel, T):
    """Distinct non-negative blocks per tile of T consecutive rows (sel: [n, k] int32 on dev)."""
    n, k = sel.shape
    nt = (n + T - 1) // T
    pad = torch.full((nt * T - n, k), -1, dtype=sel.dtype, device=sel.device)
    s = torch.cat([sel, pad]).view(nt, T * k)
    s, _ = torch.sort(s, dim=1)
    new = torch.ones_like(s, dtype=torch.bool)
    new[:, 1:] = s[:, 1:] != s[:, :-1]
    return ((s >= 0) & new).sum(1), torch.tensor([min(T, n - i * T) for i in range(nt)], device=sel.device)


for f in sorted(glob.glob(os.path.join(D, "step*_layer*.pt")), key=lambda p: tuple(map(int, re.findall(r"\d+", os.path.basename(p))))):
    step, layer = map(int, re.findall(r"\d+", os.path.basename(f)))
    d = torch.load(f)
    sel, pos = d["selected"].to(dev), d["positions"]
    n = sel.shape[0]
    valid = (sel >= 0).sum(1).float()
    chunk_u = int(torch.unique(sel[sel >= 0]).numel())
    flop_today = n * HEADS * ROWS_Q * HDIM * 4
    t_compute = flop_today / MMA
    t_l2_today = n * ROWS_Q * ROW_B / L2BW
    t_dram = chunk_u * 4 * ROW_B / DRAM
    row = {"step": step, "layer": layer, "n": n, "pos_first": int(pos[0]), "pos_last": int(pos[-1]),
           "blocks_per_query_mean": round(valid.mean().item(), 1), "chunk_distinct_blocks": chunk_u,
           "today_floor_ms": round(max(t_compute, t_l2_today, t_dram) * 1e3, 3),
           "today_l2_ms": round(t_l2_today * 1e3, 3), "compute_ms": round(t_compute * 1e3, 3),
           "dram_once_ms": round(t_dram * 1e3, 3), "tiles": {}}
    for T in TILES:
        u, tq = union_sizes(sel, T)
        rows = (4 * u + tq + 3).double()
        l2 = rows.sum().item() * ROW_B / L2BW
        comp = (rows * tq).sum().item() / ROWS_Q * HEADS * ROWS_Q * HDIM * 4 / MMA  # every query x its tile's rows
        row["tiles"][T] = {"union_mean": round(u.float().mean().item(), 1),
                           "union_over_512": round(u.float().mean().item() / 512, 3),
                           "l2_ms": round(l2 * 1e3, 3), "compute_ms": round(comp * 1e3, 3),
                           "floor_ms": round(max(l2, comp, t_dram) * 1e3, 3)}
    print(json.dumps(row), flush=True)
