"""Qwen4 QSA prefill sparse attention -- step B9c: B8r's membership-aware row -> warp
assignment ported onto B7c (B6z's cp.async zero fill + B6s's membership-sparse MMA skipping on the
B5m mbarrier ring; B4p: persistent longest-first CTA scheduling).

Contract: see reference.py (the spec).  Four custom CuTe DSL kernels, launched back to back
on the current stream (UnionPrep, ItemOrder, RowPerm (B8r), GroupedAttention):

1. ``_UnionPrep`` (grid = groups, 512 threads): for every group of 16 consecutive query rows it
   builds the union of the rows' tokens as a sorted list of distinct 4-token blocks plus, per
   union entry, a 64-bit token-membership mask (bit 4*row + j = "row uses token j of the block")
   and the kv row of the block's first token.  ``slot`` separates rows of different requests in
   one group (slot = first row of the group with the same token_to_req); an entry's value is
   ``slot << 23 | block`` (= the seed's sort key >> 4), and entries are in ascending value order.
   B2p method (replaces the seed's 8192-key bitonic sort, 91 barrier-separated passes): per window
   of 32768 entry values (one window covers every value of a 128K-token context; larger ranges
   take further windows starting at the smallest remaining value, found with an atomic min):
     C1 one bit per selected value and per open tail block in a shared-memory bitmap
        (red.shared.or: order-independent, so deterministic);
     C2 popcount of the bitmap words + block exclusive scan -> rank of every union entry
        (= its position in the ascending union, identical to the seed's sort + tail merge);
     C3 every selection ORs its row bit and the entry's window offset into a per-entry word
        found by rank (the open tail blocks OR a tail flag instead);
     C4 one thread per entry (coalesced stores): kv row of token 0 and the 64-bit mask
        (15 per selecting row, (1 << tail) - 1 per row whose open block it is).
   5 block barriers per window instead of 91 + 21; ~41 KB shared memory.  Outputs unchanged in
   B4p; block 0 thread 0 additionally zeroes the attention kernel's work counter (``mCtr``), which
   is safe because the attention kernel follows in stream order (also under CUDA-graph replay).

2. ``_ItemOrder`` (B4p, grid = ceil(groups / 256), 256 threads): work item = (group, KV head).
   Each group's rank in (union count desc, group asc) is computed by comparison against all keys
   staged through shared memory (deterministic, no atomics, ~6-8 us); layout "head" (selected)
   writes order[rank] = (g, head 0) and order[groups + rank] = (g, head 1): KV head 0 of every group
   longest-first, then KV head 1 longest-first.  Keeping one head's K/V working set (~70-80 MiB at
   the deep shapes) resident in the 128 MiB L2 measured 2-3 % faster than pure LPT (layout "pair",
   heads adjacent) on d23k-d114k.

3. ``_GroupedAttention`` (B4p: persistent, grid = SM count (188), 256 threads = 8 warps, 1 CTA/SM;
   was grid = (groups, 2 KV heads) = 952 CTAs for 476 groups).  Each CTA takes work items from a
   global atomic counter (thread 0, atom.global.add, broadcast through shared memory) in the
   ``_ItemOrder`` sequence until the counter passes groups * 2; Q tile, accumulators and softmax
   state are re-initialised per item, everything inside an item is the seed's code.  Item (g, h)
   computes the 16 rows x 8 query heads = 128 MMA rows of KV head h over the group's union in
   tiles of 64 tokens (16 union blocks); S = Q K^T and O += P V with mma.sync m16n8k16 bf16 ->
   fp32, fp32 online softmax, membership-mask -inf, epilogue O / sum -> bf16 -> * sigmoid(gate)
   in fp32 -> bf16; empty rows -> 0.  MMA loop bodies, softmax and epilogue are B1's.
   B3k (one lever: gather latency hiding): the 32 KB K/V buffer is the seed's 64 x 256 tile, stored
   as four 8 KB 64-column swizzle atoms.  S k-steps 4a..4a+3 read only atom a and P V chunk c reads
   only atom c, so the buffer is used as a ring of NSLOT column units (unit = 256 / NSLOT columns of
   the 64-token K or V tile; K unit j and V unit j both live in slot j).  The gather stream per tile
   is K unit 0..NSLOT-1, V unit 0..NSLOT-1; before consuming a unit every thread waits for its own
   cp.async group and the block passes ONE barrier, which also frees the slot consumed just before;
   that slot immediately receives the gather NSLOT - 1 units ahead (crossing into the next tile).
   So NSLOT - 1 units of K/V are in flight during every MMA phase and the softmax.  The per-tile
   metadata (kv row of token 0, membership mask of the 16 union entries) is double-buffered and
   fetched by cp.async (threads 0-15, one entry each, zero-filled past the union) together with
   the next tile's first K unit.  NSLOT = 2 (16 KB units, 4 barriers per tile vs the seed's 5,
   255 registers, no spill); NSLOT = 4 measured slower (8 barriers per tile) and spills 4 B.
   MMA order per accumulator element is unchanged, so the output is bitwise equal to B2p's.
   B4p measured (probe, graph replay after L2 flush, us, seed -> B4p): d0k 1549 -> 1290,
   d23k 3473 -> 3247, d46k 4022 -> 3645, d69k 3703 -> 3537, d91k 3397 -> 3215, d114k 4434 -> 4008;
   output bitwise equal to B3k.  Alternatives kept selectable (``Model(sched=..., layout=...)``):
   sched "launch" (persistent, counter in launch order), "static" (snake assignment of the ordered
   list, no counter; 8 B stack frame) -- both slower.  254 registers, no spill.
   B5m (one lever: ring synchronisation): the 4 per-tile block barriers are replaced by two
   mbarriers per ring slot (64 B of shared memory).  FULL[s] (count 256 + 8) completes when the
   unit placed in slot s has landed: every thread issues cp.async.mbarrier.arrive.noinc after its
   gathers ("async" form: the hardware arrives when the thread's earlier cp.async have completed),
   then one elected lane per warp arrives (release) after __syncwarp, which orders the lanes'
   zero-fill st.shared.  EMPTY[s] (count 8) gets one elected arrive per warp after the warp's last
   ldmatrix of the unit.  Issuers wait EMPTY (parity of the slot's previous use), consumers wait
   FULL (parity (b // NSLOT) & 1; every slot is used twice per tile, so parities are static).
   The refill of slot s is issued inside the MMA loop of the unit consumed before it, after
   ISSUE = "i42" (MMA step 4 of 8 of a K unit, step 2 of 8 of a V unit) instead of at the unit
   start: warps then drift by up to ~half a unit without stalling each other.  Q and tile metadata
   (cp.async) are covered by the FULL arrive of the next unit; the metadata slot's reuse (tile
   t + 2 into slot t & 1) is ordered by the EMPTY wait that precedes it.  Block barriers left: 2
   per item (tile-0 metadata, item hand-out), 0 per tile (B4p: 4 per tile + 2 per item).  250
   registers, no spill.  Gathers, MMA order, softmax and epilogue are B4p's: output bitwise equal.
   Measured (probe, graph replay after 512 MiB flush, unlocked clocks, attention main time,
   B4p -> B5m): d0k 1226 -> 1138, d23k 3204 -> 3018, d46k 3605 -> 3403, d69k 3497 -> 3304,
   d91k 3171 -> 3002, d114k 3964 -> 3742 us (-5.9 % geomean); issuing at unit start costs +3 %,
   the "wait" FULL form (cp.async.wait_group + per-warp arrive) +13 %, NSLOT = 4 +4..18 %.
   B6s (one lever: membership-sparse MMA skipping; ring form, issue point, gathers, item order,
   softmax, P bf16, epilogue and both prep kernels unchanged).  Warp w's MMA rows are query rows
   2w, 2w + 1, i.e. membership-mask byte w.  Once per tile and warp, one vote.ballot over the
   tile's 16 entries gives the 4-bit set of used 16-token pairs (pair j = entries 4j..4j+3); lanes
   l and l + 16 read entry l & 15.  The tile's metadata slot is valid there: it was cp.async'd with
   K unit 0 of tile t - 1 and covered by that unit's FULL phase (tile 0: the item's block barrier),
   and is overwritten only after the EMPTY phase of tile t's V unit 0, which needs this warp's
   release after the read.  Selected form (S_FORM = PV_FORM = "two", DTHR = VTHR = 3): a warp that
   uses >= 3 pairs runs the seed's dense k-outer unit (S) / chunk-outer unit (P V); a warp using
   <= 2 pairs runs the used pairs only: S pair-major (Q ldmatrix per pair, 8 k-steps of the pair's
   2 MMAs), P V slice-outer (per used k16 slice all of the unit's O chunks).  Every skip block is a
   warp-uniform once-loop (while go: body; go = again, `again` a runtime-false ballot identity) so
   ptxas keeps branches instead of predicated HMMA.  The ring refill (issue_unit) is at a static
   position outside the skip blocks, once in each of the two complementary paths: every warp issues
   every unit exactly once and the FULL wait / EMPTY release stay where B5m has them (dense path:
   after k-step 4 of 8 / P V step 2 of 8; skip path: before pair 2 of 4 / slice 1 of 4).
   Exactness: a skipped S pair stays 0 and is then masked to -inf for both of the warp's rows (as a
   computed one); a skipped slice has P == 0 in all of the warp's rows; the per-element k order is
   unchanged -> output bitwise equal to B5m (all shapes and gate cases checked).
   Measured (probe, graph replay after 512 MiB flush, full call, us, B5m ->
   B6s): d0k 1176 -> 1165, d23k 3062 -> 2938, d46k 3449 -> 3307, d69k 3345 -> 3207, d91k 3045 ->
   2902, d114k 3786 -> 3628 (-3.7 % geomean); prep (UnionPrep + ItemOrder) unchanged (42-47 us).
   232 registers (B5m 250), no spill; SASS HMMA 256 -> 512, LDSM 144 -> 336 (two code paths).
   Forms measured (geomean vs B5m): "pair"/"kc" (B4s form, DTHR = VTHR = 4) +1.0 %; "pairq"/"kc"
   -0.6 %; "two"/"kc" -1.6 %; "two"/"two" -1.9 % (DTHR 4) / -3.7 % (3) / -3.3 % (2, VTHR 3);
   S-only "two"/"dense" +0.6 %; P V-only "dense"/"two" -2.1 % (VTHR 4) / -1.1 % (3); "kp" (k-outer,
   per-(k, pair) branch) +33 %; "twokp" +23 %; "twoq" -1.6 %; "cmp" (compacted slots) -2.2 / -2.5 %.
   The executed-MMA cut (thr 4: 31-35 % at depth) turns into little time because the tile pace is
   set by the most loaded SMSP (warps k, k + 4): its per-tile share falls only to 0.82-0.86, and the
   pair-major S path has 2 dependent 8-MMA accumulator chains per pair (2 warps per SMSP cannot
   hide the latency), so 3-pair warps run slower than the dense unit; with DTHR = 3 the executed
   share is 0.72-0.76 and the SMSP tile maximum 0.90-0.92 at depth.
   B7c (combine step, no new lever: B6z's zero fill ported onto B6s; persistent CTAs, work counter,
   item order, _UnionPrep / _ItemOrder (byte-identical), skip forms and thresholds (S = PV = "two",
   DTHR = VTHR = 3), EMPTY form, unit and gather order, Q in shared memory, MMA, softmax, P bf16
   and epilogue unchanged).  ZFILL = "select": every lane issues one cp.async.cg per 16 B of each
   of its gather rows with src-size = used ? 16 : 0; the source is the kv row when the token is
   used, else kv row 0 (in bounds) at the lane's own column of the same K / V part (never read:
   src-size 0 zero-fills).  The unused rows thus land through the async proxy like the used ones,
   so FULL[s] needs only the 256 cp.async.mbarrier.arrive.noinc (count 256 + 8 -> 256) and the
   per-warp bar.warp.sync + elected release arrive is gone.  The lane's destination / row base
   (z_dst, z_tok, kv_src) is computed once per kernel.  Q's st.shared fill is still ordered by the
   tile-0 block barrier.  Attention kernel SASS (B6s -> B7c): 232 -> 232 registers, 0 stack, no
   spill (B6z alone: 255 + 8 B stack, 1 STL / 1 LDL); BAR 3 -> 3; SYNCS 43 -> 34 (ARRIVE 13 -> 4,
   PHASECHK 26, EXCH 4); STS 59 -> 23 (STS.128 52 -> 16: the K/V zero-fill stores are gone, Q's remain);
   LDGSTS 58 -> 58 (44 predicated + 8 -> 16 predicated + 36 unpredicated .128: src-size in a
   register); HMMA 512, LDSM 336, ARRIVES.LDGSTSBAR 9 unchanged; 7245 -> 7181 instructions.
   The dense issue point was re-measured with the zero fill: ISSUE "i44" (K unit: after MMA step
   4 of 8 as before; V unit: after step 4 of 8 = between the two O chunks, was step 2), and the
   pair-major S skip path refills before pair 1 of 4 (PIS = 1, B6s: 2); P V skip slice KIS = 1.
   Output bitwise equal to B6s on all six shapes and every gate case (n = 1, 2, 7, 127, 128, 129,
   1000, 4097, 7616, 8192, chunk at position 0, permuted block table, two requests, q x 8,
   determinism, CUDA-graph replay with new indices / positions in the same buffers).
   Measured (probe, graph replay after 512 MiB flush, unlocked clocks,
   full call, us, B6s -> B7c): d0k 1165 -> 1115, d23k 2937 -> 2802, d46k 3306 -> 3156, d69k 3205
   -> 3065, d91k 2897 -> 2778, d114k 3623 -> 3467 (-4.4 % geomean; main = full - prep -4.4 %);
   prep 39-43 us, unchanged.  Configurations (zero fill / issue / PIS / KIS, geomean vs B6s):
   B6z alone +0.6 %; select i42 -1.5..-1.8 % (i41 +2.1 %, i41 KIS 0 +2.5 %, i32 -0.6 %, i52
   +1.0 %, i43 -3.2 %, i44 -4.0..-4.1 %, i45 -0.6 %, i46 +3.2 %); "branch" (CuTe copy + src-size 0
   cp.async for unused rows only, 236 registers) i42 +0.6 %; select i42 KIS 2 -1.5 %, i43 KIS 0
   -3.3 % / KIS 2 -2.8 %, i44 KIS 0 -4.2 % / KIS 2 -3.5 %, i44 PIS 1 -4.4 % / PIS 3 -3.4 %; the
   seed's st.shared fill at i42 +0.0 % (port control) and at i44 -2.2 %.  So the zero fill alone
   is worth ~-1.8 % on top of B6s at the seed's issue point, and the later V issue point ~-2.2 %
   on its own (with the st.shared fill); together -4.1 % (PIS 1: -4.4 %), i.e. the two add.  B6z
   (B5m + zero fill, no MMA skipping: HMMA 256, 255 registers + 8 B stack) measured +0.6 % vs
   B6s, so the combination beats both parents: -4.4 % vs B6s, -5.0 % vs B6z.
   B8r (one lever on B6s: work balance across warps / SMSPs by a per-group permutation of the 16
   query rows).  ``_RowPerm`` (kernel 1c, grid = groups, 256 threads, after ``_ItemOrder``) writes
   perm[g] (int64): nibble s = group-local query row computed in MMA rows 8s .. 8s + 7, so warp w
   holds rows nibble(2w), nibble(2w + 1) and SMSP k holds warps k, k + 4.  Rule "full": cost model =
   the B6s skip forms (a warp using n of a tile's 4 pairs executes n if n < 3 else 4 pairs, for S
   and for P V); C[a][b] = sum over tiles of the cost of rows a, b in one warp; rows -> 8 units by
   greedy min-cost matching + 2 passes of partner exchange; units -> SMSPs by all 105 pairings,
   minimising the sum over tiles of the maximum SMSP cost (ties -> lowest index; integer work, no
   atomics: deterministic).  Applied in the attention kernel per item: the Q tile stays in shared
   memory in original row order and the warp's ldmatrix row addresses select rows nibble(2w) /
   nibble(2w + 1) (same swizzle class, row & 7 = lane & 7); the ballot reads the two rows' mask
   nibbles, the -inf masking each accumulator row's own nibble, softmax state follows the row, and
   the epilogue writes MMA row m to query row r0 + nibble(m >> 3) with that row's gate.  A row's bits
   do not depend on which warp / path computes it (fixed per-element k order; skipped S pairs are
   masked to -inf as computed ones are; skipped P V slices have P == 0), so the output is unchanged.
   B9c (combine step, no new lever: B8r's _RowPerm and its use in _GroupedAttention ported exactly
   (rule "full", 2 exchange passes) onto B7c; ring, gathers, zero fill, issue code, item order,
   _UnionPrep / _ItemOrder (byte-identical), skip forms, DTHR = VTHR = 3, softmax, P bf16 and
   epilogue arithmetic unchanged).  Probe (graph replay after a 512 MiB
   flush, unlocked clocks, median of 30-40, paired/interleaved with the seed in one process):
   Output bitwise equal to B7c on all six shapes and every gate case (n = 1, 2, 7, 127, 128, 129,
   1000, 4097, 7616, 8192, chunk at position 0, permuted block table (= identity table bits), two
   requests with a straddling group, q x 8, repeat determinism, CUDA-graph replay with new q /
   indices / positions / gate in the captured buffers); every perm[g] is a permutation of 0..15.
   Registers (cuobjdump): attention 232 -> 244 (B8r on B6s: 232 -> 240), 0 stack / STL / LDL; RowPerm
   40, UnionPrep 44, ItemOrder 26, no spill; HMMA 512, LDSM 336, LDGSTS 58, BAR 3, SYNCS 34 unchanged.
   Shares (dense = 1; d0k / d23k / d46k / d69k / d91k / d114k), B7c -> B9c: max-SMSP 0.990 / 0.917 /
   0.903 / 0.898 / 0.904 / 0.903 -> 0.986 / 0.859 / 0.851 / 0.826 / 0.838 / 0.850; executed 0.965 /
   0.757 / 0.726 / 0.729 / 0.731 / 0.716 -> 0.957 / 0.702 / 0.684 / 0.661 / 0.669 / 0.676; max-warp
   0.994 / 0.997 x 5 unchanged (same as B8r: the permutation depends only on the selections).
   Issue positions with the permutation (full-call geomean vs B7c in the same probe): ISSUE i42
   +1.23 %, i43 -0.17 %, i44 -1.08 %, i45 +2.05 % (PIS = KIS = 1); at i44: PIS 0 -0.77 %, 1 -1.04 %,
   2 -0.62 %, 3 +0.31 %; KIS 0 -1.27 % / -1.29 % / -1.25 % (two probes, duplicated instance), 1
   -1.04 % / -1.05 % / -1.04 %, 2 -0.59 %.  Selected: ISSUE i44, PIS 1 (seed's), KIS 0 (seed: 1).
   Selected config, us, B7c -> B9c (full call): d0k 1117.2 -> 1127.4, d23k 2804.7 -> 2766.8, d46k
   3154.2 -> 3111.9, d69k 3065.0 -> 2991.1, d91k 2776.1 -> 2717.7, d114k 3466.2 -> 3418.1 (+0.9 /
   -1.4 / -1.3 / -2.4 / -2.1 / -1.4 %, geomean -1.3 %); main (full - prep) 1075.2 -> 1075.2,
   2760.7 -> 2702.3, 3106.1 -> 3041.3, 3020.4 -> 2922.5, 2732.0 -> 2653.2, 3420.2 -> 3344.4 (0.0 /
   -2.1 / -2.1 / -3.2 / -2.9 / -2.2 %, geomean -2.1 %); prep 42.0 / 44.0 / 48.1 / 44.5 / 44.0 / 46.1
   -> 52.2 / 64.5 / 70.7 / 68.6 / 64.5 / 73.7 us, of which RowPerm 10.3 / 20.5 / 24.6 / 22.5 / 20.5 /
   27.6 (UnionPrep + ItemOrder unchanged).  B8r on B6s: main -0.7 / -2.4 / -2.4 / -3.4 / -3.2 /
   -2.3 % (geomean -2.4 %), full -1.5 %: the main-time gain carries over to B7c nearly unchanged
   (about 40 % of the max-SMSP cut, as on B6s); the full-call gain is a little smaller because the
   fixed RowPerm cost is a larger share of the shorter B7c call, and d0k (max-SMSP 0.990 -> 0.986)
   only pays the RowPerm cost.

Domain notes: selected block IDs are assumed distinct within a row's valid prefix (top-k output)
and < 2^23, positions < 2^25 (kv buffers are < 2^31 elements, so any addressable block satisfies
this).  Inside that domain the prep output (order, masks, kv rows, counts) equals the seed's.
"""
import math

import torch
import torch.nn as nn

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

HQ, HKV, D, PAGE, RATIO, TOPK = 16, 2, 256, 1088, 4, 512
GROUP = 16                       # query rows per group
UMAX = GROUP * (TOPK + 1)        # 8208 = max union entries per group (selections + tails)
BLOCKS_PER_PAGE = PAGE // RATIO  # 272 (a 4-token block never straddles a page)
INT_MAX = 0x7FFFFFFF
TOKEN_REP = 0x1111111111111111   # bit j of every row nibble
SCALE_LOG2 = math.log2(math.e) / 16.0   # softmax scale 1/sqrt(256) folded into exp2
NEG_LOG2E = -math.log2(math.e)
PREP_THREADS = 512
WIN_BITS = 32768                 # entry values per bitmap window (15-bit offsets)
WIN_WORDS = WIN_BITS // 32       # 1024 bitmap words (64-bit slots: word | rank prefix << 32)
WORDS_PER_THREAD = WIN_WORDS // PREP_THREADS
TAIL_FLAG = -(1 << 31)           # bit 31 of an entry word: some row's open (tail) block
ROW_BIT = [1 << k for k in range(GROUP)] + [TAIL_FLAG]
ATTN_THREADS = 256
BLOCK_N = 64                     # tokens per tile = 16 union blocks
MMA_M = GROUP * (HQ // HKV)      # 128 MMA rows per CTA
O_CHUNK = 64                     # O columns per accumulator chunk (B1: register budget)
N_OCHUNK = D // O_CHUNK          # 4 chunks of the 256-wide O accumulator
NSLOT = 2                        # B3k: K/V ring units per 64-token tile (column slices of the 32 KB buffer)


def _rmem(layout_or_shape, dtype):
    fn = getattr(cute, "make_rmem_tensor", None) or getattr(cute, "make_fragment")
    return fn(layout_or_shape, dtype)


def _rmem_like(t, dtype):
    fn = getattr(cute, "make_rmem_tensor_like", None) or getattr(cute, "make_fragment_like")
    return fn(t, dtype)


def _acc_mn_view(acc):
    """View an mma.sync accumulator ((2,2), M, N) as ((2, M), (2, N)) = (rows, cols) per thread."""
    lay = cute.make_layout(acc.layout.shape)
    mn = cute.make_layout(
        ((lay.shape[0][1], lay.shape[1]), (lay.shape[0][0], lay.shape[2])),
        stride=((lay.stride[0][1], lay.stride[1]), (lay.stride[0][0], lay.stride[2])),
    )
    return cute.make_tensor(acc.iterator, cute.composition(acc.layout, mn))


# B6s: straight-line MMA emitters (plain Python, traced inline; no dynamic control flow inside), the
# B4s helpers.  The skip once-loops in the kernel call only these, so their bodies assign no Python
# values (the ring's issue_unit is called OUTSIDE the once-loops, at static positions).
def _load_q(stc_Q, sQ_p, offQ, lay_q, tSrQ_v, n_m, k):
    """Q ldmatrix.x4 of k16 step k (folded per-thread swizzle-class base + constant)."""
    for m in range(n_m):
        cute.copy(stc_Q, cute.make_tensor(
            sQ_p[None, offQ[k % 4] + m * 128 + (k // 4) * (MMA_M * 8)].iterator, lay_q),
            tSrQ_v[None, m, k])


def _load_k(stc_K, sKV_p, offK, lay_k, tSrK_v, k, j):
    """K ldmatrix.x4 of 16-token pair j at k16 step k."""
    cute.copy(stc_K, cute.make_tensor(
        sKV_p[None, offK[k % 4] + j * 128 + (k // 4) * (BLOCK_N * 8)].iterator, lay_k),
        tSrK_v[None, j, k])


def _pair_split(t, mode):
    """View t with its N mode (8 fragments of 8 tokens) split as (2, 4): fragment 2j+i -> (i, j)."""
    tiler = [None, None, None]
    tiler[mode] = 2
    return cute.make_tensor(t.iterator, cute.logical_divide(t.layout, tuple(tiler)))


def _s_pair(tiled_mma, accS_p, tSrQ, tSrK_p, k, j):
    """The 2 m16n8k16 MMAs of pair j (8-token fragments 2j, 2j+1) at k16 step k."""
    acc_j = accS_p[None, None, (None, j)]
    cute.gemm(tiled_mma, acc_j, tSrQ[None, None, k], tSrK_p[None, (None, j), k], acc_j)


def _pv_step(tiled_mma, stc_V, sKV_p, offV, lay_v, n_nn, tOrVt_v, tOrVt, tOrS, acc_Oc, c, k):
    """V ldmatrix.x4 (transposed) of chunk c, k16 slice k, then O[c] += P[:, k] V[k, c]."""
    for nn in range(n_nn):
        cute.copy(stc_V, cute.make_tensor(
            sKV_p[None, offV[nn] + k * 128 + c * (BLOCK_N * 8)].iterator, lay_v),
            tOrVt_v[None, nn, k])
    cute.gemm(tiled_mma, acc_Oc, tOrS[None, None, k], tOrVt[None, None, k], acc_Oc)


class _MmaIssue:
    """B6s: operands of the S / P V emitters (a plain Python record, read-only inside the kernel)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _mi_load_q(mi, k):
    _load_q(mi.stc_Q, mi.sQ_p, mi.offQ, mi.lay_q, mi.tSrQ_v, mi.n_qm, k)


def _mi_load_k(mi, k, js):
    _load_k(mi.stc_K, mi.sKV_p, mi.offK, mi.lay_k, mi.tSrK_v, k, js)


def _mi_load_k_slot(mi, k, slot, joff):
    """K ldmatrix.x4 of the pair at dynamic 16-B-unit offset joff (= pair * 128) at k16 step k into
    the register fragment of pair position `slot` (static)."""
    cute.copy(mi.stc_K, cute.make_tensor(
        mi.sKV_p[None, mi.offK[k % 4] + joff + (k // 4) * (BLOCK_N * 8)].iterator, mi.lay_k),
        mi.tSrK_v[None, slot, k])


def _mi_s_dense_step(mi, acc_S, k):
    """The seed's k-outer S step k: Q ldmatrix, the 4 pairs' K ldmatrix, 8 MMAs."""
    _mi_load_q(mi, k)
    for js in range(mi.n_pair):
        _mi_load_k(mi, k, js)
    cute.gemm(mi.tiled_mma, acc_S, mi.tSrQ[None, None, k], mi.tSrK[None, None, k], acc_S)


def _mi_s_pair_unit(mi, accS_p, u, js):
    """Pair js over unit u's k-steps (Q ldmatrix re-issued per pair)."""
    for kq in range(mi.kpu):
        k = u * mi.kpu + kq
        _mi_load_q(mi, k)
        _mi_load_k(mi, k, js)
        _s_pair(mi.tiled_mma, accS_p, mi.tSrQ, mi.tSrK_p, k, js)


def _mi_load_q_unit(mi, u):
    for kq in range(mi.kpu):
        _mi_load_q(mi, u * mi.kpu + kq)


def _mi_s_pair_unit_noq(mi, accS_p, u, js):
    """Pair js over unit u's k-steps (the unit's Q fragments already loaded)."""
    for kq in range(mi.kpu):
        k = u * mi.kpu + kq
        _mi_load_k(mi, k, js)
        _s_pair(mi.tiled_mma, accS_p, mi.tSrQ, mi.tSrK_p, k, js)


def _mi_pv(mi, acc_O, tOrS, u, cqs, k):
    """O[c] += P[:, k] V[k, c] for the unit's chunks c = u * cpu + cq, cq in cqs."""
    for cq in cqs:
        c = u * mi.cpu + cq
        _pv_step(mi.tiled_mma, mi.stc_V, mi.sKV_p, mi.offV, mi.lay_v, mi.n_nn, mi.tOrVt_v, mi.tOrVt, tOrS,
                 acc_O[c], c, k)


# ----------------------------------------------------------------------------------------------
# Kernel 1: per-group union of blocks + per-row token membership masks (B2p: bitmap union build)
# ----------------------------------------------------------------------------------------------
@dsl_user_op
def _popc(x, *, loc=None, ip=None):
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [cutlass.Int32(x).ir_value(loc=loc, ip=ip)], "popc.b32 $0, $1;", "=r,r",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _shfl_up(x, s: int, *, loc=None, ip=None):
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [cutlass.Int32(x).ir_value(loc=loc, ip=ip)],
        "shfl.sync.up.b32 $0, $1, " + str(s) + ", 0, 0xffffffff;", "=r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _red_or_shared(addr, val, *, loc=None, ip=None):
    # order-independent shared-memory OR (result is the same for any arrival order)
    llvm.inline_asm(
        None, [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "red.shared.or.b32 [$0], $1;", "r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _red_min_shared(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "red.shared.min.s32 [$0], $1;", "r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


def _spread16(x):
    """16-bit row set -> 64-bit word with bit 4*r set for every row r in the set."""
    v = cutlass.Int64(x) & cutlass.Int64(0xFFFF)
    v = (v | (v << 24)) & cutlass.Int64(0x000000FF000000FF)
    v = (v | (v << 12)) & cutlass.Int64(0x000F000F000F000F)
    v = (v | (v << 6)) & cutlass.Int64(0x0303030303030303)
    v = (v | (v << 3)) & cutlass.Int64(0x1111111111111111)
    return v


class _UnionPrep:
    @cute.jit
    def __call__(self, mIdx: cute.Tensor, mPos: cute.Tensor, mBT: cute.Tensor, mReq: cute.Tensor,
                 mCount: cute.Tensor, mURow: cute.Tensor, mUMask: cute.Tensor, mCtr: cute.Tensor,
                 stream: cuda.CUstream):
        @cute.struct
        class SharedStorage:
            # window bitmap: 64-bit slot per 32 IDs, low half = bitmap word, high half = rank prefix
            bits: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, WIN_WORDS], 16]
            # per union entry of the window: rows (bits 0-15) | offset in window << 16 | tail flag (bit 31)
            mem: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, UMAX], 16]
            wsum: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, PREP_THREADS // 32], 16]
            ctl: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
            req: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]
            nsel: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]
            kbase: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]
            tins: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]
            tmatch: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]
            tbits: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, GROUP], 16]

        num_groups = (mIdx.shape[0] + GROUP - 1) // GROUP
        self.kernel(mIdx, mPos, mBT, mReq, mCount, mURow, mUMask, mCtr, SharedStorage).launch(
            grid=[num_groups, 1, 1], block=[PREP_THREADS, 1, 1],
            smem=SharedStorage.size_in_bytes(), stream=stream)

    @cute.kernel
    def kernel(self, mIdx: cute.Tensor, mPos: cute.Tensor, mBT: cute.Tensor, mReq: cute.Tensor,
               mCount: cute.Tensor, mURow: cute.Tensor, mUMask: cute.Tensor, mCtr: cute.Tensor,
               SharedStorage: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        g, _, _ = cute.arch.block_idx()
        n = mIdx.shape[0]
        r0 = g * GROUP
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = cutlass_utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        sBits = st.bits.get_tensor(cute.make_layout(WIN_WORDS))
        sMem = st.mem.get_tensor(cute.make_layout(UMAX))
        sWsum = st.wsum.get_tensor(cute.make_layout(PREP_THREADS // 32))
        sCtl = st.ctl.get_tensor(cute.make_layout(4))
        sReq = st.req.get_tensor(cute.make_layout(GROUP))
        sNsel = st.nsel.get_tensor(cute.make_layout(GROUP))
        sKb = st.kbase.get_tensor(cute.make_layout(GROUP))
        sTins = st.tins.get_tensor(cute.make_layout(GROUP))
        sTm = st.tmatch.get_tensor(cute.make_layout(GROUP))
        sTb = st.tbits.get_tensor(cute.make_layout(GROUP))
        bits_addr = sBits.iterator.toint()
        mem_addr = sMem.iterator.toint()
        ctl_addr = sCtl.iterator.toint()

        # ---- A: selection loads (row k, column tid) issued first; bitmap clear; row metadata --
        braw = []
        for k in cutlass.range_constexpr(GROUP):
            bv = cutlass.Int32(-1)
            if r0 + k < n:
                bv = mIdx[r0 + k, tid]
            braw.append(bv)
        for wj in cutlass.range_constexpr(WORDS_PER_THREAD):
            sBits[tid * WORDS_PER_THREAD + wj] = cutlass.Int64(0)
        if tid == 0:
            sCtl[0] = cutlass.Int32(INT_MAX)
            if g == 0:
                # B4p: reset the attention kernel's work counter (runs before it in stream order)
                mCtr[0] = cutlass.Int32(0)
        if tid < GROUP:
            r = r0 + tid
            vis = cutlass.Int32(0)
            tl = cutlass.Int32(0)
            rq = cutlass.Int32(-1)
            if r < n:
                seq = mPos[r] + 1
                if seq < 0:
                    seq = cutlass.Int64(0)
                vis = cutlass.Int32(seq >> 2)
                tl = cutlass.Int32(seq & 3)
                rq = mReq[r]
            # slot = first row of the group with the same request (rows past n have request -1)
            sl = tid
            for jx in cutlass.range_constexpr(GROUP):
                jj = GROUP - 1 - jx
                rqj = cutlass.Int32(-1)
                if r0 + jj < n:
                    rqj = mReq[r0 + jj]
                if rqj == rq:
                    if jj <= tid:
                        sl = cutlass.Int32(jj)
            nsel = vis
            if nsel > TOPK:
                nsel = cutlass.Int32(TOPK)
            et = (sl << 23) | vis
            tins = cutlass.Int32(-1)       # open block inserted into the union (0-3 tail tokens)
            tm = cutlass.Int32(-2)         # entry value that receives this row's tail bits
            if tl > 0:
                if et != INT_MAX:
                    tins = et
                if (vis >> 23) == 0:
                    tm = et
            sReq[tid] = rq
            sNsel[tid] = nsel
            sKb[tid] = (sl << 27) | tid
            sTins[tid] = tins
            sTm[tid] = tm
            sTb[tid] = cutlass.Int64((cutlass.Int32(1) << tl) - 1) << cutlass.Int64(4 * tid)
        cute.arch.barrier()

        # ---- B: entry value per selection: (slot << 23 | block) = key >> 4 of the sort key ------
        ents = []
        for k in cutlass.range_constexpr(GROUP):
            e = cutlass.Int32(-1)
            if tid < sNsel[k]:
                bb = braw[k]
                if bb >= 0:
                    key = sKb[k] | (bb << 4)
                    if key != INT_MAX:
                        e = key >> 4
            ents.append(e)
        te = cutlass.Int32(-1)
        if tid < GROUP:
            te = sTins[tid]
        ents.append(te)                    # value GROUP: this thread's row tail (threads < 16)

        # ---- C: windows of WIN_BITS entry values, ascending; one window covers 128K contexts ---
        base = cutlass.Int32(0)
        total = cutlass.Int32(0)
        while base != INT_MAX:
            # C1: set one bit per selected value in the window (atomic OR: order-independent);
            # values past the window give the next window's base (atomic min)
            nxt = cutlass.Int32(INT_MAX)
            for wk in cutlass.range_constexpr(GROUP + 1):
                w_e = ents[wk]
                if w_e >= base:
                    w_d = w_e - base
                    if w_d < WIN_BITS:
                        _red_or_shared(bits_addr + ((w_d >> 5) << 3), cutlass.Int32(1) << (w_d & 31))
                    else:
                        if w_e < nxt:
                            nxt = w_e
            for ws in cutlass.range_constexpr(5):
                w_o = cute.arch.shuffle_sync_bfly(nxt, offset=16 >> ws, mask=-1, mask_and_clamp=31)
                if w_o < nxt:
                    nxt = w_o
            if lane == 0:
                if nxt != INT_MAX:
                    _red_min_shared(ctl_addr, nxt)
            cute.arch.barrier()
            nbase = sCtl[0]

            # C2: popcount prefix over the bitmap words -> rank of every union entry
            w_b0 = cutlass.Int32(sBits[tid * WORDS_PER_THREAD])
            w_b1 = cutlass.Int32(sBits[tid * WORDS_PER_THREAD + 1])
            w_c0 = _popc(w_b0)
            w_cnt = w_c0 + _popc(w_b1)
            w_inc = w_cnt
            for ws in cutlass.range_constexpr(5):
                w_v = _shfl_up(w_inc, 1 << ws)
                if lane >= (1 << ws):
                    w_inc = w_inc + w_v
            if lane == 31:
                sWsum[warp] = w_inc
            cute.arch.barrier()
            if tid == 0:
                sCtl[0] = cutlass.Int32(INT_MAX)
            w_off = cutlass.Int32(0)
            wcnt = cutlass.Int32(0)
            for wj in cutlass.range_constexpr(PREP_THREADS // 32):
                w_t = sWsum[wj]
                wcnt = wcnt + w_t
                if wj < warp:
                    w_off = w_off + w_t
            w_pre = w_off + w_inc - w_cnt
            sBits[tid * WORDS_PER_THREAD] = ((cutlass.Int64(w_b0) & cutlass.Int64(0xFFFFFFFF))
                                             | (cutlass.Int64(w_pre) << cutlass.Int64(32)))
            sBits[tid * WORDS_PER_THREAD + 1] = ((cutlass.Int64(w_b1) & cutlass.Int64(0xFFFFFFFF))
                                                 | (cutlass.Int64(w_pre + w_c0) << cutlass.Int64(32)))
            for wi in range((wcnt + PREP_THREADS - 1) // PREP_THREADS):
                w_u = wi * PREP_THREADS + tid
                if w_u < wcnt:
                    sMem[w_u] = cutlass.Int32(0)
            cute.arch.barrier()

            # C3: membership: each selection ORs its row bit (and the entry's window offset, the
            # same value for every contributor) into the entry found by rank
            for wk in cutlass.range_constexpr(GROUP + 1):
                w_e = ents[wk]
                if w_e >= base:
                    w_d = w_e - base
                    if w_d < WIN_BITS:
                        w_wv = sBits[w_d >> 5]
                        w_wb = cutlass.Int32(w_wv)
                        w_below = w_wb & ((cutlass.Int32(-1) << (w_d & 31)) ^ cutlass.Int32(-1))
                        w_rank = cutlass.Int32(w_wv >> cutlass.Int64(32)) + _popc(w_below)
                        _red_or_shared(mem_addr + (w_rank << 2), (w_d << 16) | ROW_BIT[wk])
            cute.arch.barrier()

            # C4: one thread per union entry (coalesced): kv row of token 0 + 64-bit token mask
            for wi in range((wcnt + PREP_THREADS - 1) // PREP_THREADS):
                w_u = wi * PREP_THREADS + tid
                if w_u < wcnt:
                    w_word = sMem[w_u]
                    w_ent = base + ((w_word >> 16) & 0x7FFF)
                    w_m64 = _spread16(w_word & 0xFFFF) * 15
                    if w_word < 0:
                        # open (tail) block of some row: tokens 4*vis .. p (0-3 tokens)
                        for wr in cutlass.range_constexpr(GROUP):
                            if sTm[wr] == w_ent:
                                w_m64 = w_m64 | sTb[wr]
                    w_blk = w_ent & 0x7FFFFF
                    w_rq = sReq[(w_ent >> 23) & (GROUP - 1)]
                    w_page = w_blk // BLOCKS_PER_PAGE
                    w_pc = w_page
                    if w_pc > mBT.shape[1] - 1:
                        w_pc = mBT.shape[1] - 1
                    mURow[g, total + w_u] = mBT[w_rq, w_pc] * PAGE + (w_blk - w_page * BLOCKS_PER_PAGE) * RATIO
                    mUMask[g, total + w_u] = w_m64
            for wj in cutlass.range_constexpr(WORDS_PER_THREAD):
                sBits[tid * WORDS_PER_THREAD + wj] = cutlass.Int64(0)
            total = total + wcnt
            base = nbase
            cute.arch.barrier()

        if tid == 0:
            mCount[g] = total


# ----------------------------------------------------------------------------------------------
# Kernel 1b (B4p): longest-first work list of (group, KV head) items, built on the device
# ----------------------------------------------------------------------------------------------
ORDER_THREADS = 256
ORDER_CHUNK = 1024               # keys staged in shared memory per pass (any number of groups)


class _ItemOrder:
    """Rank every group by the unique key (union count desc, group asc) -- deterministic, no
    atomics -- and write the work list mOrder[0 .. 2G) of items (g << 1 | kvh).
    layout "pair": the two KV heads of the rank-r group are items 2r, 2r + 1 (pure LPT order);
    layout "head": KV head 0 of every group longest-first, then KV head 1 longest-first."""

    def __init__(self, layout: str = "head"):
        assert layout in ("pair", "head")
        self.layout = layout

    @cute.jit
    def __call__(self, mCount: cute.Tensor, mOrder: cute.Tensor, stream: cuda.CUstream):
        @cute.struct
        class SharedStorage:
            keys: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, ORDER_CHUNK], 16]

        num_groups = mCount.shape[0]
        self.kernel(mCount, mOrder, SharedStorage).launch(
            grid=[(num_groups + ORDER_THREADS - 1) // ORDER_THREADS, 1, 1], block=[ORDER_THREADS, 1, 1],
            smem=SharedStorage.size_in_bytes(), stream=stream)

    @cute.kernel
    def kernel(self, mCount: cute.Tensor, mOrder: cute.Tensor, SharedStorage: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        num_groups = mCount.shape[0]
        smem = cutlass_utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        sKey = st.keys.get_tensor(cute.make_layout(ORDER_CHUNK))
        g = b * ORDER_THREADS + tid
        mine = cutlass.Int64(-1)
        if g < num_groups:
            mine = (cutlass.Int64(mCount[g]) << cutlass.Int64(32)) | cutlass.Int64(INT_MAX - g)
        rank = cutlass.Int32(0)
        for base in range(0, num_groups, ORDER_CHUNK):
            for k in cutlass.range_constexpr(ORDER_CHUNK // ORDER_THREADS):
                j = base + k * ORDER_THREADS + tid
                key = cutlass.Int64(-1)          # padding: never greater than a real key
                if j < num_groups:
                    key = (cutlass.Int64(mCount[j]) << cutlass.Int64(32)) | cutlass.Int64(INT_MAX - j)
                sKey[k * ORDER_THREADS + tid] = key
            cute.arch.barrier()
            for jj in range(ORDER_CHUNK):
                if sKey[jj] > mine:
                    rank = rank + 1
            cute.arch.barrier()
        if g < num_groups:
            if cutlass.const_expr(self.layout == "pair"):
                mOrder[2 * rank] = g * 2
                mOrder[2 * rank + 1] = g * 2 + 1
            else:
                mOrder[rank] = g * 2
                mOrder[num_groups + rank] = g * 2 + 1


# ----------------------------------------------------------------------------------------------
# Kernel 1c (B8r): membership-aware assignment of a group's 16 query rows to the 8 warps / 4 SMSPs
# ----------------------------------------------------------------------------------------------
PERM_THREADS = 256
MAX_TILES = (UMAX + 15) // 16    # 513 tiles of 16 union entries
N_ROWPAIRS = GROUP * (GROUP - 1) // 2   # 120 unordered row pairs
N_PAIRINGS = 105                 # pairings of 8 warps (units) into 4 SMSPs: 7 * 5 * 3
PERM_RULES = ("full", "greedy", "idpairs", "match")
PERM_RULE = "full"               # B8r default: greedy matching + 2-opt + exhaustive SMSP pairing
PERM_TWO_OPT = 2


# (branch-free helpers: traced inline from the kernels, plain integer arithmetic only)
def _ge(x, c):
    """1 if x >= c else 0 (|x|, |c| < 2^30)."""
    return ((c - 1 - x) >> 31) & 1


def _decode_rowpair(p):
    """Row pair index p in [0, 120) -> (a, b), a < b, in (0,1), (0,2) .. (0,15), (1,2) .. order."""
    a = cutlass.Int32(0)
    for x in range(1, GROUP - 1):
        a = a + _ge(p, 15 * x - (x * (x - 1)) // 2)
    b = a + 1 + p - (15 * a - ((a * (a - 1)) >> 1))
    return a, b


def _kth_bit(rem, k):
    """Index of the k-th (0-based) set bit of the 8-bit set rem (runtime k < popcount(rem))."""
    sel = cutlass.Int32(0)
    cnt = cutlass.Int32(0)
    for bb in range(8):
        bit = (rem >> bb) & 1
        z = cnt ^ k
        eq = ((z - 1) >> 31) & 1          # z == 0 (z >= 0)
        sel = sel + bb * (bit & eq)
        cnt = cnt + bit
    return sel


def _decode_pairing(p):
    """Pairing p in [0, 105) of the 8 units into 4 SMSP pairs (u1[k], u2[k]): the lowest remaining unit
    is paired with the i-th other remaining unit, i = p % 7, (p // 7) % 5, p // 35, 0."""
    rem = cutlass.Int32(0xFF)
    u1 = []
    u2 = []
    for k, ik in enumerate([p % 7, (p // 7) % 5, p // 35, cutlass.Int32(0)]):
        lo = _popc((rem & (0 - rem)) - 1)
        rem = rem ^ (cutlass.Int32(1) << lo)
        hi = _kth_bit(rem, ik)
        rem = rem ^ (cutlass.Int32(1) << hi)
        u1.append(lo)
        u2.append(hi)
    return u1, u2


def _pair_cost(n, dthr, vthr):
    """Executed 16-token pairs (S + P V) of a warp that uses n of a tile's 4 pairs (B6s "two" forms:
    the dense unit when n >= DTHR / VTHR, else the n used pairs)."""
    return n + (4 - n) * _ge(n, dthr) + n + (4 - n) * _ge(n, vthr)


class _RowPerm:
    """B8r (one lever: membership-aware row -> warp assignment).  One CTA per group writes mPerm[g]:
    nibble s (s = 0..15) = the group-local query row computed in MMA rows 8s .. 8s + 7, i.e. warp
    s >> 1 holds rows nibble(2w), nibble(2w + 1) and SMSP k holds warps k and k + 4.  Cost model = the
    B6s skip forms: per tile and warp, n used 16-token pairs (pair j = entries 4j..4j+3) execute
    (n if n < DTHR else 4) S pairs + (n if n < VTHR else 4) P V pairs.
      R1  per tile, per row: the 4-bit set of used pairs (64-bit word, nibble = row; entries past
          the union count are empty, as the attention kernel zero-fills them).
      R2  C[a][b] = sum over tiles of the cost of a warp holding rows a and b (120 pairs).
      R3  rows -> 8 units: greedy minimum-cost matching (smallest (C, pair index) among free rows,
          one warp-wide argmin per round), then `two_opt` passes of partner exchange between two
          units when it lowers C (fixed unit order: deterministic).
      R4  units -> SMSPs: all 105 pairings of the 8 units into 4 SMSPs (unit u1 -> warp k, u2 -> warp
          k + 4); objective sum over tiles of the maximum SMSP cost; argmin with ties to the lowest
          pairing index (block reduction on (objective << 7 | index)).
    rule "full" (R1-R4), "greedy" (R3 without the 2-opt passes, R4), "idpairs" (units = the seed's
    row pairs (2u, 2u + 1), R4 only), "match" (R3 only, unit u -> warp u).  Pure integer work, no
    atomics: deterministic.  The permutation only decides WHICH warp computes a row (the attention
    kernel's per-row arithmetic does not depend on it), so any rule gives the same output bits."""

    def __init__(self, rule: str = "full", two_opt: int = 2, dthr: int = -1, vthr: int = -1):
        assert rule in PERM_RULES
        self.rule = rule
        self.two_opt = two_opt if rule in ("full", "match") else 0
        self.dthr = dthr if dthr > 0 else DTHR
        self.vthr = vthr if vthr > 0 else VTHR

    @cute.jit
    def __call__(self, mCount: cute.Tensor, mUMask: cute.Tensor, mPerm: cute.Tensor, stream: cuda.CUstream):
        @cute.struct
        class SharedStorage:
            tr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, MAX_TILES], 16]
            tw: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, MAX_TILES], 16]
            pc: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP * GROUP], 16]
            unit: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]
            red: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, PERM_THREADS // 32], 16]

        num_groups = mCount.shape[0]
        self.kernel(mCount, mUMask, mPerm, SharedStorage).launch(
            grid=[num_groups, 1, 1], block=[PERM_THREADS, 1, 1],
            smem=SharedStorage.size_in_bytes(), stream=stream)

    @cute.kernel
    def kernel(self, mCount: cute.Tensor, mUMask: cute.Tensor, mPerm: cute.Tensor,
               SharedStorage: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        g, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        smem = cutlass_utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        sTR = st.tr.get_tensor(cute.make_layout(MAX_TILES))
        sTW = st.tw.get_tensor(cute.make_layout(MAX_TILES))
        sPC = st.pc.get_tensor(cute.make_layout(GROUP * GROUP))
        sUnit = st.unit.get_tensor(cute.make_layout(GROUP))
        sRed = st.red.get_tensor(cute.make_layout(PERM_THREADS // 32))
        count = mCount[g]
        ntiles = (count + 15) >> 4

        # ---- R1: per tile, nibble r = row r's used pairs (bit j = pair j) ----------------------
        for ti in range((ntiles + PERM_THREADS - 1) // PERM_THREADS):
            t = ti * PERM_THREADS + tid
            if t < ntiles:
                rw = cutlass.Int64(0)
                for j in cutlass.range_constexpr(4):
                    po = cutlass.Int64(0)
                    for i in cutlass.range_constexpr(4):
                        e = t * 16 + 4 * j + i
                        if e < count:
                            po = po | mUMask[g, e]
                    nz = (po | (po >> cutlass.Int64(1)) | (po >> cutlass.Int64(2)) | (po >> cutlass.Int64(3))) \
                        & cutlass.Int64(TOKEN_REP)
                    rw = rw | (nz << cutlass.Int64(j))
                sTR[t] = rw
        cute.arch.barrier()

        if cutlass.const_expr(self.rule != "idpairs"):
            # ---- R2: pair cost matrix (threads 0 .. 119, one row pair each) ---------------------
            if tid < N_ROWPAIRS:
                ra, rb = _decode_rowpair(tid)
                sha = cutlass.Int64(4 * ra)
                shb = cutlass.Int64(4 * rb)
                acc = cutlass.Int32(0)
                for t in range(ntiles):
                    rw = sTR[t]
                    x = cutlass.Int32(((rw >> sha) | (rw >> shb)) & cutlass.Int64(0xF))
                    acc = acc + _pair_cost(_popc(x), self.dthr, self.vthr)
                sPC[ra * GROUP + rb] = acc
                sPC[rb * GROUP + ra] = acc
            cute.arch.barrier()

            # ---- R3: greedy matching (warp 0, warp-uniform result), then 2-opt -------------------
            if warp == 0:
                cand = []
                for q in cutlass.range_constexpr(4):
                    p = lane + 32 * q
                    ca, cb = _decode_rowpair(p)
                    cand.append((p, ca, cb))
                used = cutlass.Int32(0)
                ua = []
                ub = []
                for m in cutlass.range_constexpr(GROUP // 2):
                    best = cutlass.Int32(INT_MAX)
                    for q in cutlass.range_constexpr(4):
                        p, ca, cb = cand[q]
                        if p < N_ROWPAIRS:
                            if ((used >> ca) & 1) == 0:
                                if ((used >> cb) & 1) == 0:
                                    key = (sPC[ca * GROUP + cb] << 7) | p
                                    if key < best:
                                        best = key
                    for ws in cutlass.range_constexpr(5):
                        o = cute.arch.shuffle_sync_bfly(best, offset=16 >> ws, mask=-1, mask_and_clamp=31)
                        if o < best:
                            best = o
                    pa, pb = _decode_rowpair(best & 127)
                    used = used | (cutlass.Int32(1) << pa) | (cutlass.Int32(1) << pb)
                    ua.append(pa)
                    ub.append(pb)
                for ps in cutlass.range_constexpr(self.two_opt):
                    for x in cutlass.range_constexpr(GROUP // 2):
                        for y in cutlass.range_constexpr(x + 1, GROUP // 2):
                            a = ua[x]
                            b = ub[x]
                            c = ua[y]
                            d = ub[y]
                            cur = sPC[a * GROUP + b] + sPC[c * GROUP + d]
                            o1 = sPC[a * GROUP + c] + sPC[b * GROUP + d]
                            o2 = sPC[a * GROUP + d] + sPC[b * GROUP + c]
                            nbx = b
                            nay = c
                            nby = d
                            if o1 < cur:
                                if o1 <= o2:
                                    nbx = c
                                    nay = b
                                    nby = d
                            if o2 < cur:
                                if o2 < o1:
                                    nbx = d
                                    nay = b
                                    nby = c
                            ub[x] = nbx
                            ua[y] = nay
                            ub[y] = nby
                if lane == 0:
                    for m in cutlass.range_constexpr(GROUP // 2):
                        sUnit[m] = ua[m]
                        sUnit[GROUP // 2 + m] = ub[m]
        else:
            if tid < GROUP:
                sUnit[tid] = ((tid & 7) << 1) + (tid >> 3)    # unit u = rows (2u, 2u + 1)
        cute.arch.barrier()

        if cutlass.const_expr(self.rule == "match"):
            if tid == 0:
                pw = cutlass.Int64(0)
                for u in cutlass.range_constexpr(GROUP // 2):
                    pw = pw | (cutlass.Int64(sUnit[u]) << cutlass.Int64(8 * u)) \
                        | (cutlass.Int64(sUnit[GROUP // 2 + u]) << cutlass.Int64(8 * u + 4))
                mPerm[g] = pw
        else:
            # ---- R4a: per tile, nibble u = cost of unit u ----------------------------------------
            ush = []
            for u in cutlass.range_constexpr(GROUP // 2):
                ush.append((cutlass.Int64(4 * sUnit[u]), cutlass.Int64(4 * sUnit[GROUP // 2 + u])))
            for ti in range((ntiles + PERM_THREADS - 1) // PERM_THREADS):
                t = ti * PERM_THREADS + tid
                if t < ntiles:
                    rw = sTR[t]
                    wc = cutlass.Int32(0)
                    for u in cutlass.range_constexpr(GROUP // 2):
                        sa, sb = ush[u]
                        x = cutlass.Int32(((rw >> sa) | (rw >> sb)) & cutlass.Int64(0xF))
                        wc = wc | (_pair_cost(_popc(x), self.dthr, self.vthr) << (4 * u))
                    sTW[t] = wc
            cute.arch.barrier()

            # ---- R4b: every pairing of the units into SMSPs (threads 0 .. 104) -------------------
            key = cutlass.Int32(INT_MAX)
            if tid < N_PAIRINGS:
                u1, u2 = _decode_pairing(tid)
                s1 = []
                s2 = []
                for k in cutlass.range_constexpr(4):
                    s1.append(4 * u1[k])
                    s2.append(4 * u2[k])
                obj = cutlass.Int32(0)
                for t in range(ntiles):
                    wc = sTW[t]
                    mx = cutlass.Int32(0)
                    for k in cutlass.range_constexpr(4):
                        v = ((wc >> s1[k]) & 15) + ((wc >> s2[k]) & 15)
                        if v > mx:
                            mx = v
                    obj = obj + mx
                key = (obj << 7) | tid
            for ws in cutlass.range_constexpr(5):
                o = cute.arch.shuffle_sync_bfly(key, offset=16 >> ws, mask=-1, mask_and_clamp=31)
                if o < key:
                    key = o
            if lane == 0:
                sRed[warp] = key
            cute.arch.barrier()
            if tid == 0:
                bk = sRed[0]
                for wj in cutlass.range_constexpr(1, PERM_THREADS // 32):
                    if sRed[wj] < bk:
                        bk = sRed[wj]
                u1, u2 = _decode_pairing(bk & 127)
                pw = cutlass.Int64(0)
                for k in cutlass.range_constexpr(4):
                    # SMSP k: unit u1[k] -> warp k (slots 2k, 2k+1), unit u2[k] -> warp k + 4
                    pw = pw | (cutlass.Int64(sUnit[u1[k]]) << cutlass.Int64(8 * k)) \
                        | (cutlass.Int64(sUnit[GROUP // 2 + u1[k]]) << cutlass.Int64(8 * k + 4)) \
                        | (cutlass.Int64(sUnit[u2[k]]) << cutlass.Int64(8 * (k + 4))) \
                        | (cutlass.Int64(sUnit[GROUP // 2 + u2[k]]) << cutlass.Int64(8 * (k + 4) + 4))
                mPerm[g] = pw


# ----------------------------------------------------------------------------------------------
# Kernel 2: grouped attention over the union
# ----------------------------------------------------------------------------------------------
@dsl_user_op
def _cp_async_zfill(smem_addr, gmem_addr, src_bytes, size: int, *, loc=None, ip=None):
    # `size`-byte cp.async (4 / 8: .ca, 16: .cg); bytes past src_bytes (0..size) are written as zeros
    cache = "cg" if size == 16 else "ca"
    llvm.inline_asm(
        None, [cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
               cutlass.Int64(gmem_addr).ir_value(loc=loc, ip=ip),
               cutlass.Int32(src_bytes).ir_value(loc=loc, ip=ip)],
        f"cp.async.{cache}.shared.global [$0], [$1], {size}, $2;", "r,l,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _atom_add_global(addr, val, *, loc=None, ip=None):
    # relaxed gpu-scope fetch-and-add on a global int32; returns the old value
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "atom.global.add.u32 $0, [$1], $2;", "=r,l,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


# ---- B5m: K/V ring synchronisation by per-slot mbarriers (PTX; CTA-local, phase parity) ------
@dsl_user_op
def _mbar_init(addr, count: int, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)],
        f"mbarrier.init.shared::cta.b64 [$0], {count};", "r,~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _mbar_init_fence(*, loc=None, ip=None):
    llvm.inline_asm(
        None, [], "fence.mbarrier_init.release.cluster;", "~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _mbar_arrive(addr, *, loc=None, ip=None):
    # arrive (default .release.cta): this thread's earlier shared-memory accesses are ordered before it
    llvm.inline_asm(
        None, [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b64 mbst;\n\tmbarrier.arrive.shared::cta.b64 mbst, [$0];\n\t}", "r,~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _cp_async_mbar_arrive_noinc(addr, *, loc=None, ip=None):
    # arrive-on triggered by the hardware once all of this thread's earlier cp.async have landed
    llvm.inline_asm(
        None, [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)],
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];", "r,~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _mbar_wait(addr, parity: int, *, loc=None, ip=None):
    # spin until the phase with the given parity has completed (default .acquire.cta)
    llvm.inline_asm(
        None, [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .pred mbp;\n\tMBW_WAIT:\n\t"
        f"mbarrier.try_wait.parity.shared::cta.b64 mbp, [$0], {parity};\n\t"
        "@mbp bra MBW_DONE;\n\tbra MBW_WAIT;\n\tMBW_DONE:\n\t}", "r,~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _syncwarp(*, loc=None, ip=None):
    # warp barrier with memory ordering among the warp's lanes
    llvm.inline_asm(
        None, [], "bar.warp.sync -1;", "~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


SCHEDS = ("launch", "dynamic", "static")
FULL_MODES = ("async", "wait")
ISSUE_MODES = ("start", "mid")   # or "i<S><P>": issue before MMA step S of a K unit / step P of a V unit
ISSUE = "i44"                    # B7c: re-measured with the cp.async zero fill (B5m / B6s: "i42"); dense V
                                 # unit refill between the two O chunks (P V step 4 of 8)
# B7c: the skip paths' refill positions are explicit constants instead of being derived from ISSUE, so
# the dense issue point can be re-measured with the skip paths fixed (B6s: pair 2 of 4 / slice 1 of 4).
# PIS = 1 measured -0.3 % vs 2 on every shape in two probes (p5, p6); KIS 0 vs 1 tie, 2 worse
# B9c: re-measured with the B8r row permutation: PIS 1 kept (0 / 2 / 3 slower); KIS 0 -0.24 % vs 1
# (faster on d23k..d114k in two probes, tie on d0k), so KIS = 0 (seed: 1)
PIS = 1
KIS = 0
ZFILL_MODES = ("store", "branch", "select")   # B7c (B6z's lever): zero fill of unused gather rows
#   "store":  the seed's (B5m / B6s) st.shared zero fill; FULL = 256 noinc + 8 elected release arrives
#   "branch": used rows keep the CuTe copy, unused rows one cp.async src-size 0 per 16 B; FULL = 256 noinc
#   "select": one cp.async per 16 B for every row, src-size = used ? 16 : 0; FULL = 256 noinc (B6z)
ZFILL = "select"
# B6s: membership-sparse MMA skipping (warp-uniform, per 16-token pair of the 64-token tile)
#   S_FORM  "dense": control, the seed's (B5m) k-outer S loop, no skipping
#           "pair":  pair-major over the warp's used pairs (the unit's 8 k-steps each, Q ldmatrix
#                    re-issued per pair); the ring refill is issued between pair PIS - 1 and pair PIS
#           "two":   >= DTHR pairs used -> the seed's dense k-outer unit (refill after k-step
#                    ISSUE[1]); otherwise "pair"
#           "pairq": "pair" with the unit's 8 Q fragments loaded once before the pair blocks
#           "kp":    the seed's k-outer order (Q ldmatrix once per k-step, refill after k-step
#                    ISSUE[1] as in the seed); per k-step each pair's K ldmatrix + 2 MMAs skipped
#                    when the pair is unused
#           "twokp": >= DTHR pairs used -> the seed's dense unit; otherwise "kp"
#           "twoq":  >= DTHR pairs used -> the seed's dense unit; otherwise "pairq"
#           "cmp":   >= DTHR pairs used -> the seed's dense unit; otherwise the m used pairs are
#                    compacted into accumulator slots 0..m-1 (K ldmatrix from the used pair's
#                    address) and run k-outer like the seed (2m independent accumulator chains,
#                    refill after k-step ISSUE[1]); once per tile, after both K units, slot i is
#                    moved to its pair position (slot i -> pair j_i >= i, descending targets)
#   ("two" / "twokp" / "twoq" / "cmp" take the dense unit when >= DTHR pairs are used (DTHR = 4:
#    dense only when nothing can be skipped).  The dense unit's extra MMAs give exactly the seed's
#    values: an unused pair is masked to -inf for both of the warp's rows / has P == 0.)
#   PV "two" takes the dense unit when >= VTHR slices are used.
#   PV_FORM "dense": control, the seed's chunk-outer P V loop, no skipping
#           "kc":    slice-outer within the unit: per k16 slice (entries 4k..4k+3 = pair k) the unit's
#                    O-chunk updates are skipped when the slice is unused; refill before slice KIS
#           "two":   >= VTHR slices used -> the seed's dense chunk-outer unit; otherwise "kc"
S_FORMS = ("dense", "pair", "two", "pairq", "kp", "twokp", "twoq", "cmp")
PV_FORMS = ("dense", "kc", "two")
S_FORM = "two"                   # B6s: measured best (see the module docstring)
PV_FORM = "two"
DTHR = 3                         # S: dense unit when >= 3 of the warp's 4 pairs are used
VTHR = 3                         # P V: dense unit when >= 3 of the 4 slices are used


class _GroupedAttention:
    """B4p: persistent CTAs (grid = num_sms, 1 CTA = 8 warps per SM) loop over (group, KV head)
    work items; the per-item attention is the seed's (B3k) code unchanged.
      sched "launch" : next item from a device atomic counter, seed launch order
                       (item i -> group i % G, KV head i // G, as blockIdx (x, y) of the seed grid)
      sched "dynamic": next item from the atomic counter, item = mOrder[i] (longest-first list)
      sched "static" : CTA b takes list positions j * num_sms + b (j even) / + num_sms - 1 - b (j odd)
    The counter is reset by _UnionPrep inside the call; atomics only decide WHICH CTA computes an
    item, never its values, so the output is bitwise equal to the seed's and deterministic."""

    def __init__(self, nslot: int = NSLOT, sched: str = "dynamic", num_sms: int = 188,
                 full: str = "async", issue: str = ISSUE, s_form: str = S_FORM, pv_form: str = PV_FORM,
                 pis: int = PIS, kis: int = KIS, dthr: int = DTHR, vthr: int = VTHR, zfill: str = ZFILL):
        assert nslot in (2, 4)
        assert zfill in ZFILL_MODES
        self.zfill = zfill
        assert 1 <= dthr <= 4 and 1 <= vthr <= 4
        self.dthr = dthr
        self.vthr = vthr
        assert sched in SCHEDS
        assert full in FULL_MODES
        assert s_form in S_FORMS and pv_form in PV_FORMS
        self.s_form = s_form
        self.pv_form = pv_form
        # B5m issue point: "start" issues the unit NSLOT - 1 ahead before the FULL wait of the current
        # unit; otherwise after MMA step ip_s - 1 of a K unit (kpu k-steps) / ip_p - 1 of a V unit
        # (cpu O chunks x 4 k-steps, chunk-major), i.e. once the warp has done that much work
        steps = (D // 16) // nslot
        if issue == "start":
            ip_s, ip_p = 0, 0
        elif issue == "mid":
            ip_s, ip_p = steps // 2, steps // 2
        else:
            assert issue[0] == "i" and len(issue) == 3, issue
            ip_s, ip_p = int(issue[1]), int(issue[2])
            assert 0 < ip_s < steps and 0 < ip_p < steps, issue
        self.nslot = nslot
        self.sched = sched
        self.num_sms = num_sms
        self.full = full
        self.issue_at = issue
        self.ip_s = ip_s
        self.ip_p = ip_p
        # B6s: refill position in the skipping forms, in units of the static skip blocks: before pair
        # PIS of a K unit (4 pairs x kpu k-steps) / before slice KIS of a V unit (4 slices x cpu
        # chunks).  Default = the same fraction of the unit's MMA work as the dense ISSUE point
        # (i42: pair 2 of 4 = k-step 4 of 8; slice 1 of 4 = step 2 of 8)
        self.pis = pis if pis >= 0 else (ip_s * 4) // steps
        self.kis = kis if kis >= 0 else (ip_p * 4) // steps
        assert 0 <= self.pis <= 4 and 0 <= self.kis <= 4
        if s_form != "dense" or pv_form != "dense":
            assert ip_s > 0 and ip_p > 0, "skipping forms are written for issue inside the unit"
        # B5m FULL arrival count: "async" = one cp.async.mbarrier.arrive.noinc per thread (fires when the
        # thread's copies land) + one release arrive per warp (orders the warp's zero-fill st.shared);
        # "wait" = one release arrive per warp after its lanes' own cp.async.wait_group.
        # B7c (B6z's lever): with a cp.async zero fill ("branch" / "select") every write to the slot is a
        # cp.async covered by the thread's noinc arrive, so the per-warp release arrive is gone: 256
        if full == "async":
            self.full_count = ATTN_THREADS + ATTN_THREADS // 32 if zfill == "store" else ATTN_THREADS
        else:
            self.full_count = ATTN_THREADS // 32

    @cute.jit
    def __call__(self, mQ: cute.Tensor, mKV: cute.Tensor, mGate: cute.Tensor, mOut: cute.Tensor,
                 mCount: cute.Tensor, mURow: cute.Tensor, mUMask: cute.Tensor, mOrder: cute.Tensor,
                 mCtr: cute.Tensor, mPerm: cute.Tensor, stream: cuda.CUstream):
        dt = cutlass.BFloat16
        # 128 B swizzled rows (8 x 64 bf16 atom): conflict-free ldmatrix and 16 B cp.async stores
        atom = cute.make_composed_layout(cute.make_swizzle(3, 3, 3), 0,
                                         cute.make_layout((8, 64), stride=(64, 1)))
        sQ_layout = cute.tile_to_shape(atom, (MMA_M, D), (0, 1))
        # B3k: the four 64-column atoms (8 KB each) of this buffer are the K/V ring's slots
        sKV_layout = cute.tile_to_shape(atom, (BLOCK_N, D), (0, 1))

        @cute.struct
        class SharedStorage:
            sQ: cute.struct.Align[cute.struct.MemRange[dt, cute.cosize(sQ_layout)], 1024]
            sKV: cute.struct.Align[cute.struct.MemRange[dt, cute.cosize(sKV_layout)], 1024]
            # B3k: tile metadata double-buffered (slot = tile & 1), 16 entries per slot
            sRow: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 32], 16]
            sMask: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 32], 16]
            # B4p: work item handed to the CTA by the atomic counter (thread 0 -> all threads)
            sItem: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
            # B5m: ring mbarriers, FULL[s] at 8 * s, EMPTY[s] at 8 * (NSLOT + s) bytes (s < NSLOT <= 4)
            sBar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 8], 16]

        copy_atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), dt, num_bits_per_copy=128)
        gmem_tiled_copy = cute.make_tiled_copy_tv(
            copy_atom, cute.make_layout((ATTN_THREADS // 8, 8), stride=(8, 1)), cute.make_layout((1, 8)))
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(dt, cutlass.Float32, (16, 8, 16)),
            (ATTN_THREADS // 32, 1, 1),
            permutation_mnk=(ATTN_THREADS // 32 * 16, 16, 16))
        # B4p: persistent grid, one CTA per SM (fixed: depends only on the device)
        self.kernel(mQ, mKV, mGate, mOut, mCount, mURow, mUMask, mOrder, mCtr, mPerm, sQ_layout, sKV_layout,
                    gmem_tiled_copy, tiled_mma, SharedStorage).launch(
            grid=[self.num_sms, 1, 1], block=[ATTN_THREADS, 1, 1],
            smem=SharedStorage.size_in_bytes(), stream=stream)

    @cute.jit
    def load_unit(self, mKV: cute.Tensor, which: cutlass.Int32, sRow: cute.Tensor, sMask: cute.Tensor,
                  gmem_tiled_copy: cute.TiledCopy, tKsK: cute.Tensor, tKcK: cute.Tensor,
                  k_lo: cutlass.Constexpr, k_n: cutlass.Constexpr, z_dst: cutlass.Int32,
                  z_tok: cutlass.Int32, kv_src: cutlass.Int64):
        """Gather one ring unit: 64-column atoms k_lo .. k_lo + k_n - 1 of a 64-token K or V tile
        (the seed's load_kv restricted to those atoms) with cp.async.  Tokens no row of the group
        uses (tail padding, entries past the union) are zero-filled.
        B7c (B6z's lever, ported unchanged): the zero fill is a cp.async with src-size 0 (16 zero bytes
        written by the copy engine, tracked by the thread's cp.async.mbarrier.arrive.noinc like the
        real gathers) instead of st.shared.  Its source operand is a fixed in-bounds address that is
        never read: kv row 0 (physical page 0, token 0) at this thread's column of the same K/V part.
          zfill "store":  the seed's CuTe copy for used rows, st.shared zero fill for unused rows.
          zfill "branch": used rows keep the seed's CuTe copy; unused rows cp.async src-size 0.
          zfill "select": one cp.async per 16 B for every row, src-size = used ? 16 : 0 and source
                          row = used ? kv row : 0 (no divergent branch).
        z_dst = this thread's swizzled smem byte address of (token z_tok, 16-B chunk lane & 7) in
        atom 0; token z_tok + 32 m adds 4096 B and atom a adds 8192 B.  kv_src = kv base + this
        thread's 16-B column chunk (lane & 7) * 16 B."""
        for m in cutlass.range_constexpr(cute.size(tKsK, mode=[1])):
            if cutlass.const_expr(self.zfill == "select"):
                tok = z_tok + 32 * m
            else:
                tok = tKcK[0, m, 0][0]
            ent = tok >> 2
            j = tok & 3
            used = (sMask[ent] >> cutlass.Int64(j)) & TOKEN_REP
            if cutlass.const_expr(self.zfill == "select"):
                row = cutlass.Int32(0)
                nb = cutlass.Int32(0)
                if used != 0:
                    row = sRow[ent] + j
                    nb = cutlass.Int32(16)
                src = kv_src + cutlass.Int64(row * (2 * HKV * D) + which * D) * 2
                for kk in cutlass.range_constexpr(k_n):
                    a = k_lo + kk
                    _cp_async_zfill(z_dst + m * 4096 + a * 8192, src + a * 128, nb, 16)
            else:
                if used != 0:
                    row = sRow[ent] + j
                    g_row = cute.tiled_divide(mKV[row, which, None], (8,))
                    for kk in cutlass.range_constexpr(k_n):
                        ki = tKcK[0, 0, k_lo + kk][1] >> 3
                        cute.copy(gmem_tiled_copy, g_row[None, ki], tKsK[None, m, k_lo + kk])
                else:
                    if cutlass.const_expr(self.zfill == "store"):
                        for kk in cutlass.range_constexpr(k_n):
                            tKsK[None, m, k_lo + kk].fill(0)
                    else:
                        for kk in cutlass.range_constexpr(k_n):
                            a = k_lo + kk
                            _cp_async_zfill(z_dst + m * 4096 + a * 8192,
                                            kv_src + cutlass.Int64(which * D) * 2 + a * 128, 0, 16)

    @cute.jit
    def load_meta(self, mURow: cute.Tensor, mUMask: cute.Tensor, g: cutlass.Int32, tile: cutlass.Int32,
                  count: cutlass.Int32, srow_addr: cutlass.Int32, smask_addr: cutlass.Int32,
                  tidx: cutlass.Int32):
        """cp.async the tile's 16 union entries (kv row of token 0: 4 B, 64-bit mask: 8 B) into
        metadata slot tile & 1, one entry per thread 0-15; entries at or past count are zero-filled,
        as the seed's metadata load wrote them.  Both copies share one 32-bit element offset."""
        if tidx < 16:
            e = tile * 16 + tidx
            nb = cutlass.Int32(0)
            if e < count:
                nb = cutlass.Int32(1)
            off = g * UMAX + e
            sl = (tile & 1) * 16 + tidx
            _cp_async_zfill(srow_addr + sl * 4,
                            cutlass.Int64(mURow.iterator.toint()) + cutlass.Int64(off) * 4, nb * 4, 4)
            _cp_async_zfill(smask_addr + sl * 8,
                            cutlass.Int64(mUMask.iterator.toint()) + cutlass.Int64(off) * 8, nb * 8, 8)

    # ---- B5m ring synchronisation ----------------------------------------------------------
    # Slot s holds K unit s and V unit s of every tile, so each slot is used exactly twice per tile
    # and every item uses each slot an even number of times: the k-th use of a slot (counted over
    # the CTA's whole life) is use (b // NSLOT) of the current tile with parity (b // NSLOT) & 1,
    # independent of the tile and item.  FULL[s] phase k completes when the k-th unit placed in
    # slot s has landed; EMPTY[s] phase k completes when all 8 warps have released it.  Unit b
    # waits FULL parity (b // NSLOT) & 1; issuing unit v waits EMPTY parity 1 - ((v // NSLOT) & 1)
    # (release of the slot's previous unit; the very first use passes at once on the initial phase).
    @cute.jit
    def full_arrive_async(self, addr: cutlass.Int32, lane: cutlass.Int32):
        """FULL arrival of this thread for the unit it just issued ("async" form): the hardware
        arrives once all of the thread's earlier cp.async (this unit, Q, metadata) have landed.
        zfill "store" (seed): the warp's elected release arrive orders the lanes' zero-fill st.shared
        before it (count 256 + 8).  B7c ("branch" / "select", B6z's lever): every write to the slot
        (gathers and zero fill) is a cp.async, so the noinc arrive is the only one (count 256)."""
        _cp_async_mbar_arrive_noinc(addr)
        if cutlass.const_expr(self.zfill == "store"):
            _syncwarp()
            if lane == 0:
                _mbar_arrive(addr)

    @cute.jit
    def issue_unit(self, v: cutlass.Constexpr, t: cutlass.Int32, ntiles: cutlass.Int32, count: cutlass.Int32,
                   g: cutlass.Int32, kvh: cutlass.Int32, mKV: cute.Tensor, mURow: cute.Tensor,
                   mUMask: cute.Tensor, sRow_t: cute.Tensor, sMask_t: cute.Tensor, sRow_n: cute.Tensor,
                   sMask_n: cute.Tensor, srow_addr: cutlass.Int32, smask_addr: cutlass.Int32,
                   tidx: cutlass.Int32, lane: cutlass.Int32, bar_addr: cutlass.Int32,
                   gmem_tiled_copy: cute.TiledCopy, tKsK: cute.Tensor, tKcK: cute.Tensor,
                   z_dst: cutlass.Int32, z_tok: cutlass.Int32, kv_src: cutlass.Int64):
        """Issue ring unit v of tile t (v >= 2*NSLOT: unit v - 2*NSLOT of tile t + 1) into slot
        v % NSLOT, after every warp has released that slot's previous unit (EMPTY).  Same gather
        (and unit / gather order) as B3k's advance step, which issued it after a block barrier."""
        ns = self.nslot
        apu = (D // 64) // ns
        if cutlass.const_expr(v < 2 * ns):
            s = v % ns
            _mbar_wait(bar_addr + 8 * (ns + s), 1 - ((v // ns) & 1))
            self.load_unit(mKV, kvh * 2 + v // ns, sRow_t, sMask_t, gmem_tiled_copy, tKsK, tKcK,
                           s * apu, apu, z_dst, z_tok, kv_src)
            if cutlass.const_expr(self.full == "async"):
                self.full_arrive_async(bar_addr + 8 * s, lane)
        else:
            v2 = v - 2 * ns
            s = v2 % ns
            if t + 1 < ntiles:
                _mbar_wait(bar_addr + 8 * (ns + s), 1 - ((v2 // ns) & 1))
                self.load_unit(mKV, kvh * 2 + v2 // ns, sRow_n, sMask_n, gmem_tiled_copy, tKsK, tKcK,
                               s * apu, apu, z_dst, z_tok, kv_src)
                if cutlass.const_expr(v2 == 0):
                    # metadata of tile t + 2 rides with tile t + 1's first unit into tile t's metadata
                    # slot: its last readers (tile t's mask, the gathers of tile t's units, the last
                    # issued before V unit 0's release) precede the EMPTY phase waited on above
                    if t + 2 < ntiles:
                        self.load_meta(mURow, mUMask, g, t + 2, count, srow_addr, smask_addr, tidx)
                if cutlass.const_expr(self.full == "async"):
                    self.full_arrive_async(bar_addr + 8 * s, lane)
        cute.arch.cp_async_commit_group()

    @cute.jit
    def wait_full(self, b: cutlass.Constexpr, lane: cutlass.Int32, bar_addr: cutlass.Int32):
        """Before consuming unit b of the tile: wait until its slot's FULL phase has completed."""
        ns = self.nslot
        s = b % ns
        if cutlass.const_expr(self.full == "wait"):
            # "wait" form: this thread's copies of unit b (all but the newer groups: NSLOT - 1 when
            # the next unit was issued at this unit's start, NSLOT - 2 when issued inside unit b - 1)
            # have landed; the warp's elected lane arrives (release) once every lane has waited
            cute.arch.cp_async_wait_group(ns - 1 if self.ip_s == 0 else ns - 2)
            _syncwarp()
            if lane == 0:
                _mbar_arrive(bar_addr + 8 * s)
        _mbar_wait(bar_addr + 8 * s, (b // ns) & 1)

    @cute.jit
    def release(self, b: cutlass.Constexpr, lane: cutlass.Int32, bar_addr: cutlass.Int32):
        """After the warp's last read (ldmatrix) of unit b: one elected arrive on EMPTY (count 8)."""
        ns = self.nslot
        _syncwarp()
        if lane == 0:
            _mbar_arrive(bar_addr + 8 * (ns + b % ns))

    @cute.kernel
    def kernel(self, mQ: cute.Tensor, mKV: cute.Tensor, mGate: cute.Tensor, mOut: cute.Tensor,
               mCount: cute.Tensor, mURow: cute.Tensor, mUMask: cute.Tensor, mOrder: cute.Tensor,
               mCtr: cute.Tensor, mPerm: cute.Tensor, sQ_layout: cute.ComposedLayout,
               sKV_layout: cute.ComposedLayout,
               gmem_tiled_copy: cute.TiledCopy, tiled_mma: cute.TiledMma,
               SharedStorage: cutlass.Constexpr):
        ns = self.nslot
        kpu = (D // 16) // ns          # S k-steps (16 columns) per ring unit
        cpu = N_OCHUNK // ns           # O chunks (64 columns) per ring unit
        apu = (D // 64) // ns          # 64-column smem atoms per ring unit
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        n = mQ.shape[0]
        ngroups = (n + GROUP - 1) // GROUP
        nitems = ngroups * HKV                 # B4p: (group, KV head) work items

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sQ = storage.sQ.get_tensor(sQ_layout)
        sKV = storage.sKV.get_tensor(sKV_layout)
        sRow2 = storage.sRow.get_tensor(cute.make_layout((16, 2)))
        sMask2 = storage.sMask.get_tensor(cute.make_layout((16, 2)))
        srow_addr = sRow2.iterator.toint()
        smask_addr = sMask2.iterator.toint()
        sVt = cute.composition(sKV, cute.make_layout((D, BLOCK_N), stride=(BLOCK_N, 1)))

        # ---- gmem -> smem partitions -------------------------------------------------------
        gthr = gmem_tiled_copy.get_slice(tidx)
        tQsQ = gthr.partition_D(sQ)
        tQcQ = gthr.partition_S(cute.make_identity_tensor((MMA_M, D)))
        tKsK = gthr.partition_D(sKV)
        tKcK = gthr.partition_S(cute.make_identity_tensor((BLOCK_N, D)))


        # ---- MMA partitions ----------------------------------------------------------------
        thr_mma = tiled_mma.get_slice(tidx)
        tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
        tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sKV))
        # B1: O is kept as N_OCHUNK accumulators of O_CHUNK columns each; P V streams the V
        # fragments one chunk at a time (16 live fragment registers per k-step instead of 64).
        sVt_c = []
        acc_O = []
        for c in cutlass.range_constexpr(N_OCHUNK):
            sVt_c.append(cute.local_tile(sVt, (O_CHUNK, BLOCK_N), (c, 0)))
            a = _rmem(thr_mma.partition_shape_C((MMA_M, O_CHUNK)), cutlass.Float32)
            acc_O.append(a)
        tOrVt = thr_mma.make_fragment_B(thr_mma.partition_B(sVt_c[0]))

        ldm = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16)
        ldm_t = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), cutlass.BFloat16)
        stc_Q = cute.make_tiled_copy_A(ldm, tiled_mma)
        stc_K = cute.make_tiled_copy_B(ldm, tiled_mma)
        stc_V = cute.make_tiled_copy_B(ldm_t, tiled_mma)
        tSsQ = stc_Q.get_slice(tidx).partition_S(sQ)
        tSrQ_v = stc_Q.get_slice(tidx).retile(tSrQ)
        tSsK = stc_K.get_slice(tidx).partition_S(sKV)
        tSrK_v = stc_K.get_slice(tidx).retile(tSrK)
        tOsVt = []
        for c in cutlass.range_constexpr(N_OCHUNK):
            tOsVt.append(stc_V.get_slice(tidx).partition_S(sVt_c[c]))
        tOrVt_v = stc_V.get_slice(tidx).retile(tOrVt)
        # B1: folded ldmatrix addresses. sQ/sKV are 8x64 Swizzle<3,3,3> atoms: element (row, col)
        # lives at (col>>6)*rows*64 + row*64 + ((((col&63)>>3) ^ (row&7))<<3) + (col&7). Steps of
        # 16 rows (1024 elements) and of whole 64-column atoms leave the XOR term unchanged, so each
        # ldmatrix source = one of 4 per-thread class bases (16-B column class within the atom) plus
        # a compile-time constant.
        # unswizzled views in 16-B units (stride 8 keeps the 128-bit alignment ldmatrix needs)
        sQ_p = storage.sQ.get_tensor(cute.make_layout((8, cute.cosize(sQ_layout) // 8), stride=(1, 8)))
        sKV_p = storage.sKV.get_tensor(cute.make_layout((8, cute.cosize(sKV_layout) // 8), stride=(1, 8)))
        # ldmatrix x4 lane -> (row, 16-B chunk) of the copy partitions (measured from CuTe's own
        # stc_Q/stc_K/stc_V coordinate partitions): Q row 16*warp + lane%16, chunk 2*j + lane/16;
        # K token lane%8 + 8*(lane/16), chunk 2*j + (lane/8)%2; V token lane%16, chunk 2*j + lane/16.
        # lane / warp come from cute.arch (not from tidx arithmetic): with tidx-derived bases for both
        # the K and V paths, the bundled ptxas (sm_120) dropped the S2R of %tid.x and read an undefined
        # register (wrong cp.async addresses, error 700/717); the PTX itself was correct.
        # B8r: the Q bases (offQ) are set per work item from the group's row permutation, see below.
        lane = cute.arch.lane_idx()
        l7 = lane & 7
        hi = lane >> 4
        tokk = l7 + (hi << 3)
        midk = (lane >> 3) & 1
        tokv = lane & 15
        offK = []
        offV = []
        for j in cutlass.range_constexpr(4):
            offK.append(tokk * 8 + ((2 * j + midk) ^ l7))
            offV.append(tokv * 8 + ((2 * j + hi) ^ l7))
        lay_q = cute.make_layout(tSsQ[None, 0, 0].shape)
        lay_k = cute.make_layout(tSsK[None, 0, 0].shape)
        lay_v = cute.make_layout(tOsVt[0][None, 0, 0].shape)
        # B7c (B6z): gather / zero-fill addresses of the K/V copy partition (thread layout (32, 8): token
        # z_tok = tidx / 8 = 4 * warp + lane / 8, 16-B column chunk lane % 8), from lane / warp like the
        # ldmatrix bases.  Swizzled smem byte address of (token, chunk c) in atom 0:
        # token * 128 + ((c ^ (token & 7)) << 4); token + 32 m and whole atoms add 4096 m / 8192 a B.
        z_tok = (cute.arch.warp_idx() << 2) + (lane >> 3)
        z_dst = sKV_p.iterator.toint() + z_tok * 128 + (((lane & 7) ^ (z_tok & 7)) << 4)
        kv_src = cutlass.Int64(mKV.iterator.toint()) + cutlass.Int64((lane & 7) * 16)

        tScS_mn = _acc_mn_view(thr_mma.partition_C(cute.make_identity_tensor((MMA_M, BLOCK_N))))
        # B1: mask indexing = per-thread base + static per-value offset (thread 0's coordinates), so the
        # 16 column addresses fold into immediates instead of 16 live registers
        tScS0_mn = _acc_mn_view(tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((MMA_M, BLOCK_N))))
        col0 = tScS_mn[0, 0][1]
        e0 = col0 >> 2
        cl = col0 & 3
        acc_O_mn = []
        for c in cutlass.range_constexpr(N_OCHUNK):
            acc_O_mn.append(_acc_mn_view(acc_O[c]))
        nrows_t = cute.size(acc_O_mn[0], mode=[0])   # 2 MMA rows per thread
        row_max = _rmem(cute.make_layout(nrows_t), cutlass.Float32)
        row_sum = _rmem(cute.make_layout(nrows_t), cutlass.Float32)

        tSrK_p = _pair_split(tSrK, 1)            # K fragments indexed (V, (i, pair), k)
        n_pair = cute.size(tSsK, mode=[1])       # 4 16-token pairs per tile (one K ldmatrix.x4 each)
        n_qm = cute.size(tSsQ, mode=[1])         # 1 Q ldmatrix.x4 per k16 step and warp
        n_nn = cute.size(tOsVt[0], mode=[1])     # 4 V ldmatrix.x4 per (chunk, k16 slice)
        cq_all = list(range(cpu))                # the unit's O chunks (P V "kc": all per used slice)

        sItem = storage.sItem.get_tensor(cute.make_layout(4))
        ctr_addr = cutlass.Int64(mCtr.iterator.toint())
        # B5m: ring mbarriers (initialised once per CTA; published by the first block barrier below)
        sBar = storage.sBar.get_tensor(cute.make_layout(8))
        bar_addr = sBar.iterator.toint()
        if tidx == 0:
            for bs in cutlass.range_constexpr(ns):
                _mbar_init(bar_addr + 8 * bs, self.full_count)
                _mbar_init(bar_addr + 8 * (ns + bs), ATTN_THREADS // 32)
            _mbar_init_fence()

        # ---- B4p: persistent item loop. First work item of this CTA ----------------------
        w_i = bid
        w_round = cutlass.Int32(0)
        if cutlass.const_expr(self.sched == "static"):
            cute.arch.barrier()
        if cutlass.const_expr(self.sched != "static"):
            if tidx == 0:
                sItem[0] = _atom_add_global(ctr_addr, 1)
            cute.arch.barrier()
            w_i = sItem[0]
        while w_i < nitems:
            if cutlass.const_expr(self.sched == "launch"):
                # the seed grid (groups, 2) in blockIdx order: x (group) fastest
                kvh = w_i // ngroups
                g = w_i - kvh * ngroups
            else:
                w_it = mOrder[w_i]
                g = w_it >> 1
                kvh = w_it & 1
            r0 = g * GROUP

            # ---- B8r: membership-aware row assignment.  pw nibble s = the group-local query row
            # computed in MMA rows 8s .. 8s + 7 (_RowPerm): warp w holds rows rowA = nibble(2w) (its
            # MMA rows 16w .. 16w+7) and rowB = nibble(2w + 1) (16w+8 .. 16w+15).  The Q tile in shared
            # memory keeps the seed's layout (smem row 8 * query row + head); the warp's Q ldmatrix
            # addresses select its rows, so lane l reads smem row 8 * (l & 8 ? rowB : rowA) + (l & 7)
            # (same swizzle class: row & 7 = l & 7).  The ballot and the -inf masking read the mask
            # nibbles of rowA / rowB, the epilogue writes MMA row m to query row nibble(m >> 3).
            pw = mPerm[g]
            wq = cute.arch.warp_idx()
            rowA = cutlass.Int32((pw >> cutlass.Int64(wq * 8)) & cutlass.Int64(0xF))
            rowB = cutlass.Int32((pw >> cutlass.Int64(wq * 8 + 4)) & cutlass.Int64(0xF))
            rowq = ((rowA + (rowB - rowA) * ((lane >> 3) & 1)) << 3) + l7
            offQ = []
            for j in cutlass.range_constexpr(4):
                offQ.append(rowq * 8 + ((2 * j + hi) ^ l7))
            shA = cutlass.Int64(rowA * 4)
            shB = cutlass.Int64(rowB * 4)
            qsh_l = []      # mask bit of token 0 of this thread's accumulator row r: 4 * query row
            for r in cutlass.range_constexpr(nrows_t):
                q_slot = tScS_mn[r, 0][0] >> 3
                qsh_l.append(cutlass.Int32((pw >> cutlass.Int64(q_slot * 4)) & cutlass.Int64(0xF)) * 4)
            mm = _MmaIssue(tiled_mma=tiled_mma, stc_Q=stc_Q, sQ_p=sQ_p, offQ=offQ, lay_q=lay_q, tSrQ_v=tSrQ_v,
                           tSrQ=tSrQ, n_qm=n_qm, stc_K=stc_K, sKV_p=sKV_p, offK=offK, lay_k=lay_k, tSrK_v=tSrK_v,
                           tSrK=tSrK, tSrK_p=tSrK_p, n_pair=n_pair, stc_V=stc_V, offV=offV, lay_v=lay_v,
                           tOrVt_v=tOrVt_v, tOrVt=tOrVt, n_nn=n_nn, kpu=kpu, cpu=cpu)

            # Q tile: MMA row m = 8 * (query row) + (head within the KV head's 8)
            for m in cutlass.range_constexpr(cute.size(tQsQ, mode=[1])):
                mrow = tQcQ[0, m, 0][0]
                r = r0 + (mrow >> 3)
                if r < n:
                    g_q = cute.tiled_divide(mQ[r, kvh * 8 + (mrow & 7), None], (8,))
                    for k in cutlass.range_constexpr(cute.size(tQsQ, mode=[2])):
                        ki = tQcQ[0, 0, k][1] >> 3
                        cute.copy(gmem_tiled_copy, g_q[None, ki], tQsQ[None, m, k])
                else:
                    tQsQ[None, m, None].fill(0)
            cute.arch.cp_async_commit_group()

            # per-item state (the seed initialised it once per CTA)
            for c in cutlass.range_constexpr(N_OCHUNK):
                acc_O[c].fill(0.0)
            row_max.fill(-math.inf)
            row_sum.fill(0.0)

            count = mCount[g]
            ntiles = (count + 15) >> 4

            # ---- B3k prologue: tile 0 metadata (slot 0), then ring units 0 .. NSLOT-2 of tile 0 -------
            if tidx < 16:
                rb = cutlass.Int32(0)
                mk = cutlass.Int64(0)
                if tidx < count:
                    rb = mURow[g, tidx]
                    mk = mUMask[g, tidx]
                sRow2[tidx, 0] = rb
                sMask2[tidx, 0] = mk
            cute.arch.barrier()    # tile-0 metadata visible to every gathering thread (1 per item)
            for v in cutlass.range_constexpr(ns - 1):
                if ntiles > 0:
                    # B5m: slot v's previous unit (last item) released by every warp (EMPTY)
                    _mbar_wait(bar_addr + 8 * (ns + v), 1)
                    self.load_unit(mKV, kvh * 2, sRow2[None, 0], sMask2[None, 0], gmem_tiled_copy, tKsK, tKcK,
                                   v * apu, apu, z_dst, z_tok, kv_src)
                    if cutlass.const_expr(v == 0):
                        if ntiles > 1:
                            self.load_meta(mURow, mUMask, g, cutlass.Int32(1), count, srow_addr, smask_addr, tidx)
                    if cutlass.const_expr(self.full == "async"):
                        # the Q tile's cp.async are earlier in program order: covered too (its st.shared
                        # zero fill of rows past n precedes the tile-0 metadata block barrier above)
                        self.full_arrive_async(bar_addr + 8 * v, lane)
                cute.arch.cp_async_commit_group()

            for t in range(ntiles):
                slot = t & 1
                sRow_t = sRow2[None, slot]
                sMask_t = sMask2[None, slot]
                sRow_n = sRow2[None, slot ^ 1]
                sMask_n = sMask2[None, slot ^ 1]

                # B6s: warp-uniform use bits of the tile's 16 entries for this warp's 2 query rows (one
                # vote.ballot; lanes l and l+16 read entry l & 15, so the ballot halves are equal and
                # `again` is a runtime-false guard).  The metadata slot of tile t is visible here: it was
                # cp.async'd with K unit 0 of tile t - 1 and covered by that unit's FULL phase, which this
                # warp has waited on (tile 0/1: the item's block barrier / tile 0's K unit 0 FULL); it is
                # overwritten (tile t + 2's metadata) only after the EMPTY phase of tile t's V unit 0,
                # i.e. after every warp's release that follows this read in program order.  Skipped
                # blocks are once-loops (while go: ...; go = again) so ptxas keeps them as branches
                # instead of predicated HMMA/LDSM.  Ring issue / FULL wait / EMPTY release stay at
                # static positions outside the once-loops: every warp issues each refill exactly once.
                pany = cutlass.Int32(0x1111)
                again = pany != 0x1111
                npair = cutlass.Int32(4)
                if cutlass.const_expr(self.s_form != "dense" or self.pv_form != "dense"):
                    m_t = sMask_t[tokv]     # B8r: this warp's rows rowA, rowB (mask nibbles)
                    mb = ((m_t >> shA) | (m_t >> shB)) & 0xF
                    wb = cute.arch.vote_ballot_sync(mb != 0)
                    wbits = wb & 0xFFFF
                    again = ((wb >> 16) & 0xFFFF) != wbits
                    pany = (wbits | (wbits >> 1) | (wbits >> 2) | (wbits >> 3)) & 0x1111   # bit 4j: pair j used
                    npair = (pany + (pany >> 4) + (pany >> 8) + (pany >> 12)) & 0xF          # used pairs
                # "cmp": pair index j_i of the i-th used pair as a 16-B-unit offset (j_i * 128); slots
                # past the used count get j = 8 (never a move target, never loaded)
                jsl = []
                joff = []
                if cutlass.const_expr(self.s_form == "cmp"):
                    rem = pany
                    for i in cutlass.range_constexpr(3):
                        low = rem & (0 - rem)
                        jv = _popc(low - 1) >> 2
                        jsl.append(jv)
                        joff.append(jv * 128)
                        rem = rem ^ low

                # S = Q K^T, one ring unit (kpu k-steps) at a time; B6s: a skipped pair's fragments stay 0
                # and are masked to -inf below, exactly as computed ones
                acc_S = _rmem(thr_mma.partition_shape_C((MMA_M, BLOCK_N)), cutlass.Float32)
                acc_S.fill(0.0)
                accS_p = _pair_split(acc_S, 2)
                for u in cutlass.range_constexpr(ns):
                    # B5m: issue NSLOT - 1 units ahead (EMPTY wait), then wait for this unit (FULL)
                    if cutlass.const_expr(self.ip_s == 0):
                        self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                        sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                        gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src)
                    self.wait_full(u, lane, bar_addr)
                    if cutlass.const_expr(self.s_form == "dense"):
                        for kq in cutlass.range_constexpr(kpu):
                            _mi_s_dense_step(mm, acc_S, u * kpu + kq)
                            if cutlass.const_expr(self.ip_s > 0 and kq == self.ip_s - 1):
                                self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src)
                    if cutlass.const_expr(self.s_form == "pair" or self.s_form == "pairq"):
                        if cutlass.const_expr(self.s_form == "pairq"):
                            _mi_load_q_unit(mm, u)
                        for js in cutlass.range_constexpr(n_pair):
                            if cutlass.const_expr(js == self.pis):
                                self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src)
                            go_p = (pany & (1 << (4 * js))) != 0
                            while go_p:
                                if cutlass.const_expr(self.s_form == "pairq"):
                                    _mi_s_pair_unit_noq(mm, accS_p, u, js)
                                else:
                                    _mi_s_pair_unit(mm, accS_p, u, js)
                                go_p = again
                        if cutlass.const_expr(self.pis == n_pair):
                            self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                            sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                            gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src)
                    if cutlass.const_expr(self.s_form == "two" or self.s_form == "twoq"):
                        go_f = npair >= self.dthr
                        while go_f:
                            for kq in cutlass.range_constexpr(kpu):
                                _mi_s_dense_step(mm, acc_S, u * kpu + kq)
                                if cutlass.const_expr(kq == self.ip_s - 1):
                                    self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                    sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                    gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src)
                            go_f = again
                        go_h = npair < self.dthr
                        go_p = again
                        while go_h:
                            if cutlass.const_expr(self.s_form == "twoq"):
                                _mi_load_q_unit(mm, u)
                            for js in cutlass.range_constexpr(n_pair):
                                if cutlass.const_expr(js == self.pis):
                                    self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                    sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                    gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src)
                                go_p = (pany & (1 << (4 * js))) != 0
                                while go_p:
                                    if cutlass.const_expr(self.s_form == "twoq"):
                                        _mi_s_pair_unit_noq(mm, accS_p, u, js)
                                    else:
                                        _mi_s_pair_unit(mm, accS_p, u, js)
                                    go_p = again
                            if cutlass.const_expr(self.pis == n_pair):
                                self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src)
                            go_h = again
                    if cutlass.const_expr(self.s_form == "twokp"):
                        go_f = npair >= self.dthr
                        while go_f:
                            for kq in cutlass.range_constexpr(kpu):
                                _mi_s_dense_step(mm, acc_S, u * kpu + kq)
                                if cutlass.const_expr(kq == self.ip_s - 1):
                                    self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                    sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                    gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src)
                            go_f = again
                    if cutlass.const_expr(self.s_form == "kp" or self.s_form == "twokp"):
                        go_h = npair < self.dthr
                        if cutlass.const_expr(self.s_form == "kp"):
                            go_h = pany == pany
                        go_p = again
                        while go_h:
                            for kq in cutlass.range_constexpr(kpu):
                                _mi_load_q(mm, u * kpu + kq)
                                for js in cutlass.range_constexpr(n_pair):
                                    go_p = (pany & (1 << (4 * js))) != 0
                                    while go_p:
                                        _mi_load_k(mm, u * kpu + kq, js)
                                        _s_pair(mm.tiled_mma, accS_p, mm.tSrQ, mm.tSrK_p, u * kpu + kq, js)
                                        go_p = again
                                if cutlass.const_expr(kq == self.ip_s - 1):
                                    self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                    sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                    gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src)
                            go_h = again
                    if cutlass.const_expr(self.s_form == "cmp"):
                        go_f = npair >= self.dthr
                        while go_f:
                            for kq in cutlass.range_constexpr(kpu):
                                _mi_s_dense_step(mm, acc_S, u * kpu + kq)
                                if cutlass.const_expr(kq == self.ip_s - 1):
                                    self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                    sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                    gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src)
                            go_f = again
                        for m in cutlass.range_constexpr(self.dthr):
                            go_m = npair == m
                            while go_m:
                                for kq in cutlass.range_constexpr(kpu):
                                    if cutlass.const_expr(m > 0):
                                        _mi_load_q(mm, u * kpu + kq)
                                    for i in cutlass.range_constexpr(m):
                                        _mi_load_k_slot(mm, u * kpu + kq, i, joff[i])
                                    for i in cutlass.range_constexpr(m):
                                        _s_pair(mm.tiled_mma, accS_p, mm.tSrQ, mm.tSrK_p, u * kpu + kq, i)
                                    if cutlass.const_expr(kq == self.ip_s - 1):
                                        self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t,
                                                        sMask_t, sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                        gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src)
                                go_m = again
                    self.release(u, lane, bar_addr)

                if cutlass.const_expr(self.s_form == "cmp"):
                    go_c = npair < self.dthr
                    while go_c:
                        for jj in cutlass.range_constexpr(3):
                            jt = 3 - jj
                            for i in cutlass.range_constexpr(min(jt, self.dthr - 1)):
                                if jsl[i] == jt:
                                    accS_p[None, None, (None, jt)].store(accS_p[None, None, (None, i)].load())
                        go_c = again

                # membership mask: -inf for tokens this query row does not use
                acc_S_mn = _acc_mn_view(acc_S)
                for r in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[0])):
                    qsh = qsh_l[r]          # B8r: 4 * (query row of accumulator row r)
                    for c in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[1])):
                        off = tScS0_mn[0, c][1]          # column of value c relative to col0
                        lo = cl + (off & 3)
                        ent = e0 + (off >> 2) + (lo >> 2)
                        if ((sMask_t[ent] >> cutlass.Int64(qsh + (lo & 3))) & 1) == 0:
                            acc_S_mn[r, c] = -math.inf

                # online softmax (fp32); fully masked rows stay at max = -inf, sum = 0, no NaN
                for r in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[0])):
                    s_row = acc_S_mn[r, None].load()
                    m_cur = s_row.reduce(cute.ReductionOp.MAX, -math.inf, 0)
                    o1 = cute.arch.shuffle_sync_bfly(m_cur, offset=2, mask=-1, mask_and_clamp=31)
                    if o1 > m_cur:
                        m_cur = o1
                    o2 = cute.arch.shuffle_sync_bfly(m_cur, offset=1, mask=-1, mask_and_clamp=31)
                    if o2 > m_cur:
                        m_cur = o2
                    m_prev = row_max[r]
                    m_new = m_prev
                    if m_cur > m_prev:
                        m_new = m_cur
                    m_safe = m_new
                    if m_new == -math.inf:
                        m_safe = cutlass.Float32(0.0)
                    ms = m_safe * SCALE_LOG2
                    p_row = cute.math.exp2(s_row * SCALE_LOG2 - ms, fastmath=True)
                    corr = cute.math.exp2(m_prev * SCALE_LOG2 - ms, fastmath=True)
                    row_sum[r] = row_sum[r] * corr + p_row.reduce(cute.ReductionOp.ADD, 0.0, 0)
                    row_max[r] = m_new
                    acc_S_mn[r, None].store(p_row)
                    for c in cutlass.range_constexpr(N_OCHUNK):
                        acc_O_mn[c][r, None].store(acc_O_mn[c][r, None].load() * corr)

                # P (bf16) in the A-operand layout
                rP = _rmem_like(acc_S, cutlass.BFloat16)
                rP.store(acc_S.load().to(cutlass.BFloat16))
                rP_div = cute.logical_divide(rP.layout, (None, None, 2))
                rP_view = cute.make_layout(
                    ((rP_div.shape[0], rP_div.shape[2][0]), rP_div.shape[1], rP_div.shape[2][1]),
                    stride=((rP_div.stride[0], rP_div.stride[2][0]), rP_div.stride[1], rP_div.stride[2][1]))
                tOrS = cute.make_tensor(rP.iterator, rP_view)

                # O += P V, one O_CHUNK-column accumulator at a time (same k order per element); one ring
                # unit (cpu chunks) at a time.  B6s: used k16 slices only (slice k = entries 4k..4k+3 =
                # pair k); a skipped slice has P == 0 in every element of this warp's rows, so omitting it
                # adds nothing; per accumulator element the k order is unchanged
                n_pv = cute.size(tOrS, mode=[2])
                for u in cutlass.range_constexpr(ns):
                    if cutlass.const_expr(self.ip_p == 0):
                        self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t,
                                        sMask_t, sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                        gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src)
                    self.wait_full(ns + u, lane, bar_addr)
                    if cutlass.const_expr(self.pv_form == "dense"):
                        for cq in cutlass.range_constexpr(cpu):
                            for k in cutlass.range_constexpr(n_pv):
                                _mi_pv(mm, acc_O, tOrS, u, [cq], k)
                                if cutlass.const_expr(self.ip_p > 0 and cq * n_pv + k == self.ip_p - 1):
                                    self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t,
                                                    sMask_t, sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                    gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src)
                    if cutlass.const_expr(self.pv_form == "kc"):
                        for k in cutlass.range_constexpr(n_pv):
                            if cutlass.const_expr(k == self.kis):
                                self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t,
                                                sMask_t, sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src)
                            go_v = (pany & (1 << (4 * k))) != 0
                            while go_v:
                                _mi_pv(mm, acc_O, tOrS, u, cq_all, k)
                                go_v = again
                        if cutlass.const_expr(self.kis == n_pv):
                            self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t,
                                            sMask_t, sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                            gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src)
                    if cutlass.const_expr(self.pv_form == "two"):
                        go_fv = npair >= self.vthr
                        while go_fv:
                            for cq in cutlass.range_constexpr(cpu):
                                for k in cutlass.range_constexpr(n_pv):
                                    _mi_pv(mm, acc_O, tOrS, u, [cq], k)
                                    if cutlass.const_expr(cq * n_pv + k == self.ip_p - 1):
                                        self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t,
                                                        sMask_t, sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                        gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src)
                            go_fv = again
                        go_hv = npair < self.vthr
                        go_v = again
                        while go_hv:
                            for k in cutlass.range_constexpr(n_pv):
                                if cutlass.const_expr(k == self.kis):
                                    self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t,
                                                    sMask_t, sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                    gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src)
                                go_v = (pany & (1 << (4 * k))) != 0
                                while go_v:
                                    _mi_pv(mm, acc_O, tOrS, u, cq_all, k)
                                    go_v = again
                            if cutlass.const_expr(self.kis == n_pv):
                                self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t,
                                                sMask_t, sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src)
                            go_hv = again
                    self.release(ns + u, lane, bar_addr)
            cute.arch.cp_async_wait_group(0)

            # ---- epilogue: O / sum -> bf16 -> * sigmoid(gate) (fp32) -> bf16 --------------------
            inv_sum = _rmem(cute.make_layout(nrows_t), cutlass.Float32)
            for r in cutlass.range_constexpr(nrows_t):
                s = row_sum[r]
                s = s + cute.arch.shuffle_sync_bfly(s, offset=2, mask=-1, mask_and_clamp=31)
                s = s + cute.arch.shuffle_sync_bfly(s, offset=1, mask=-1, mask_and_clamp=31)
                inv = cutlass.Float32(0.0)
                if s > 0.0:
                    inv = 1.0 / s
                inv_sum[r] = inv
            cO = cute.make_identity_tensor((MMA_M, D))
            pwe = mPerm[g]     # B8r: MMA row m holds query row r0 + nibble(m >> 3) of the permutation
            for c in cutlass.range_constexpr(N_OCHUNK):   # one O_CHUNK-column accumulator at a time
                for r in cutlass.range_constexpr(nrows_t):
                    acc_O_mn[c][r, None].store(acc_O_mn[c][r, None].load() * inv_sum[r])
                rO = _rmem_like(acc_O[c], cutlass.BFloat16)
                rO.store(acc_O[c].load().to(cutlass.BFloat16))
                tOcO = thr_mma.partition_C(cute.local_tile(cO, (MMA_M, O_CHUNK), (0, c)))
                rG = _rmem_like(acc_O[c], cutlass.BFloat16)
                rG.fill(0.0)
                for i in cutlass.range_constexpr(cute.size(rG)):
                    crd = tOcO[i]
                    r = r0 + cutlass.Int32((pwe >> cutlass.Int64((crd[0] >> 3) * 4)) & cutlass.Int64(0xF))
                    if r < n:
                        rG[i] = mGate[r, kvh * 8 + (crd[0] & 7), crd[1]]
                o_f = rO.load().to(cutlass.Float32)
                e_g = cute.math.exp2(rG.load().to(cutlass.Float32) * NEG_LOG2E, fastmath=True)
                rRes = _rmem_like(acc_O[c], cutlass.BFloat16)
                rRes.store((o_f / (e_g + 1.0)).to(cutlass.BFloat16))
                for i in cutlass.range_constexpr(cute.size(rRes)):
                    crd = tOcO[i]
                    r = r0 + cutlass.Int32((pwe >> cutlass.Int64((crd[0] >> 3) * 4)) & cutlass.Int64(0xF))
                    if r < n:
                        mOut[r, kvh * 8 + (crd[0] & 7), crd[1]] = rRes[i]

            # ---- B4p: next work item ------------------------------------------------------
            if cutlass.const_expr(self.sched == "static"):
                w_round = w_round + 1
                w_b = bid
                if (w_round & 1) == 1:
                    w_b = self.num_sms - 1 - bid
                w_i = w_round * self.num_sms + w_b
            else:
                # every thread is past the item's barriers, so sItem is free; the barrier
                # publishes the new ticket
                if tidx == 0:
                    sItem[0] = _atom_add_global(ctr_addr, 1)
                cute.arch.barrier()
                w_i = sItem[0]


# ----------------------------------------------------------------------------------------------
# Host wrapper (allocation, views, launch plumbing only)
# ----------------------------------------------------------------------------------------------
def _cute_tensor(t, dyn_modes, align=None):
    ct = from_dlpack(t, assumed_align=align) if align is not None else from_dlpack(t)
    for m in dyn_modes:
        ct = ct.mark_compact_shape_dynamic(mode=m, stride_order=t.dim_order(), divisibility=1)
    return ct


class Model(nn.Module):
    def __init__(self, chunk: int = 128, sched: str = "dynamic", layout: str = "head", nslot: int = NSLOT,
                 full: str = "async", issue: str = ISSUE, s_form: str = S_FORM, pv_form: str = PV_FORM,
                 pis: int = PIS, kis: int = KIS, dthr: int = DTHR, vthr: int = VTHR, zfill: str = ZFILL,
                 perm_rule: str = PERM_RULE, two_opt: int = PERM_TWO_OPT) -> None:
        super().__init__()
        assert perm_rule in PERM_RULES
        assert zfill in ZFILL_MODES
        self._zfill = zfill
        assert sched in SCHEDS
        assert s_form in S_FORMS and pv_form in PV_FORMS
        self._s_form = s_form
        self._pv_form = pv_form
        self._pis = pis
        self._kis = kis
        self._dthr = dthr
        self._vthr = vthr
        self._sched = sched
        self._layout = layout
        self._nslot = nslot
        self._full = full
        self._issue = issue
        self._prep = _UnionPrep()
        self._order = _ItemOrder(layout)
        self._rowperm = _RowPerm(perm_rule, two_opt=two_opt, dthr=dthr, vthr=vthr)   # B8r
        self._compiled = {}

    def forward(self, q, kv, indices, positions, block_table, token_to_req, output_gate):
        n = q.shape[0]
        out = torch.empty((n, HQ, D), dtype=torch.bfloat16, device=q.device)
        if n == 0:
            return out
        q = q.contiguous()
        gate = output_gate.contiguous()
        idx = indices.contiguous()
        pos = positions.contiguous()
        bt = block_table.contiguous()
        req = token_to_req.contiguous()
        kv4 = kv.reshape(-1, 2 * HKV, D)  # one 1024-element row per token: [K0 | V0 | K1 | V1]
        if kv4.numel() >= 2 ** 31:
            raise ValueError("kv buffer must have < 2^31 elements (32-bit row offsets)")
        groups = (n + GROUP - 1) // GROUP
        count = torch.empty((groups,), dtype=torch.int32, device=q.device)
        urow = torch.empty((groups, UMAX), dtype=torch.int32, device=q.device)
        umask = torch.empty((groups, UMAX), dtype=torch.int64, device=q.device)
        order = torch.empty((groups * HKV,), dtype=torch.int32, device=q.device)  # B4p work list
        ctr = torch.empty((1,), dtype=torch.int32, device=q.device)               # B4p work counter
        perm = torch.empty((groups,), dtype=torch.int64, device=q.device)         # B8r row->warp slots

        c_q = _cute_tensor(q, (0,), 16)
        c_kv = _cute_tensor(kv4, (0,), 16)
        c_gate = _cute_tensor(gate, (0,))
        c_out = _cute_tensor(out, (0,))
        c_idx = _cute_tensor(idx, (0,))
        c_pos = _cute_tensor(pos, (0,))
        c_bt = _cute_tensor(bt, (0, 1))
        c_req = _cute_tensor(req, (0,))
        c_count = _cute_tensor(count, (0,))
        c_urow = _cute_tensor(urow, (0,))
        c_umask = _cute_tensor(umask, (0,))
        c_order = _cute_tensor(order, (0,))
        c_ctr = _cute_tensor(ctr, ())
        c_perm = _cute_tensor(perm, (0,))
        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)

        key = (q.device.index,)
        if key not in self._compiled:
            num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
            attn_op = _GroupedAttention(nslot=self._nslot, sched=self._sched, num_sms=num_sms,
                                        full=self._full, issue=self._issue, s_form=self._s_form,
                                        pv_form=self._pv_form, pis=self._pis, kis=self._kis, dthr=self._dthr,
                                        vthr=self._vthr, zfill=self._zfill)
            prep = cute.compile(self._prep, c_idx, c_pos, c_bt, c_req, c_count, c_urow, c_umask, c_ctr, stream)
            order_k = cute.compile(self._order, c_count, c_order, stream)
            rowperm = cute.compile(self._rowperm, c_count, c_umask, c_perm, stream)
            attn = cute.compile(attn_op, c_q, c_kv, c_gate, c_out, c_count, c_urow, c_umask, c_order, c_ctr,
                                c_perm, stream)
            self._compiled[key] = (prep, order_k, rowperm, attn)
        prep, order_k, rowperm, attn = self._compiled[key]
        prep(c_idx, c_pos, c_bt, c_req, c_count, c_urow, c_umask, c_ctr, stream)
        if self._sched != "launch":
            order_k(c_count, c_order, stream)
        rowperm(c_count, c_umask, c_perm, stream)
        attn(c_q, c_kv, c_gate, c_out, c_count, c_urow, c_umask, c_order, c_ctr, c_perm, stream)
        return out
