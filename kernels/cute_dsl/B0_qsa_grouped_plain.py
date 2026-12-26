"""Qwen4 QSA prefill sparse attention -- step B0: grouped queries in plain CuTe DSL.

Contract: see reference.py (the spec).  Two custom CuTe DSL kernels, launched back to back
on the current stream:

1. ``_UnionPrep`` (grid = groups, 512 threads): for every group of 16 consecutive query rows it
   builds the union of the rows' tokens as a sorted list of distinct 4-token blocks plus, per
   union entry, a 64-bit token-membership mask (bit 4*row + j = "row uses token j of the block")
   and the kv row of the block's first token.  Method: per-group bitonic sort in shared memory of
   the 16 x 512 selection keys ``slot<<27 | block<<4 | row``, run-length dedup, then a rank merge
   of the (at most 16) open tail blocks.  ``slot`` separates rows of different requests in one
   group (slot = first row of the group with the same token_to_req), so a mixed group is correct.

2. ``_GroupedAttention`` (grid = (groups, 2 KV heads), 256 threads = 8 warps): block (g, h)
   computes the 16 rows x 8 query heads = 128 MMA rows of KV head h over the group's union in
   tiles of 64 tokens (16 union blocks).  Warp w owns MMA rows 16w..16w+15 = query rows 2w, 2w+1
   x 8 heads (MMA row m = 8 * row + head).  Q (128 x 256 bf16 = 64 KB) is staged once in shared
   memory; ONE 32 KB K/V buffer is reused: gather K (cp.async) -> S = Q K^T (mma.sync
   m16n8k16 bf16 -> fp32) -> gather V into the same buffer while the membership mask and the
   fp32 online softmax run -> O += P V.  Shared memory = 64 KB + 32 KB + 192 B < 99 KB.
   Epilogue as the reference: O / sum -> bf16 -> * sigmoid(gate) in fp32 -> bf16; empty rows -> 0.

Domain notes: selected block IDs are assumed distinct within a row's valid prefix (top-k output)
and < 2^23 (kv buffers are < 2^31 elements, so any addressable block satisfies this).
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

HQ, HKV, D, PAGE, RATIO, TOPK = 16, 2, 256, 1088, 4, 512
GROUP = 16                       # query rows per group
SORT_N = GROUP * TOPK            # 8192 selection keys per group (bitonic sort size)
UMAX = GROUP * (TOPK + 1)        # 8208 = max union entries per group (selections + tails)
BLOCKS_PER_PAGE = PAGE // RATIO  # 272 (a 4-token block never straddles a page)
INT_MAX = 0x7FFFFFFF
TOKEN_REP = 0x1111111111111111   # bit j of every row nibble
SCALE_LOG2 = math.log2(math.e) / 16.0   # softmax scale 1/sqrt(256) folded into exp2
NEG_LOG2E = -math.log2(math.e)
PREP_THREADS = 512
ATTN_THREADS = 256
BLOCK_N = 64                     # tokens per tile = 16 union blocks
MMA_M = GROUP * (HQ // HKV)      # 128 MMA rows per CTA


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


# ----------------------------------------------------------------------------------------------
# Kernel 1: per-group union of blocks + per-row token membership masks
# ----------------------------------------------------------------------------------------------
class _UnionPrep:
    def __init__(self):
        stages = []
        k = 2
        while k <= SORT_N:
            j = k // 2
            while j >= 1:
                stages.append((k, j))
                j //= 2
            k *= 2
        self.stages = stages  # 91 bitonic compare-exchange stages

    @cute.jit
    def __call__(self, mIdx: cute.Tensor, mPos: cute.Tensor, mBT: cute.Tensor, mReq: cute.Tensor,
                 mCount: cute.Tensor, mURow: cute.Tensor, mUMask: cute.Tensor, stream: cuda.CUstream):
        @cute.struct
        class SharedStorage:
            keys: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, SORT_N + 32], 16]
            scan: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, PREP_THREADS], 16]
            vis: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]
            tail: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]
            req: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]
            slot: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]
            tailE: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]
            tailRank: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]

        num_groups = (mIdx.shape[0] + GROUP - 1) // GROUP
        self.kernel(mIdx, mPos, mBT, mReq, mCount, mURow, mUMask, SharedStorage).launch(
            grid=[num_groups, 1, 1], block=[PREP_THREADS, 1, 1],
            smem=SharedStorage.size_in_bytes(), stream=stream)

    @cute.jit
    def write_entry(self, mBT: cute.Tensor, mURow: cute.Tensor, mUMask: cute.Tensor,
                    sReq: cute.Tensor, sSlot: cute.Tensor, sVis: cute.Tensor, sTail: cute.Tensor,
                    g: cutlass.Int32, u: cutlass.Int32, ent: cutlass.Int32, anym: cutlass.Int32):
        # ent = slot << 23 | block ; anym = rows (bit r) whose selection contains the block
        slot = ent >> 23
        blk = ent & 0x7FFFFF
        rq = sReq[slot]
        page = blk // BLOCKS_PER_PAGE
        page_c = page
        if page_c > mBT.shape[1] - 1:
            page_c = mBT.shape[1] - 1
        rowbase = mBT[rq, page_c] * PAGE + (blk - page * BLOCKS_PER_PAGE) * RATIO
        m64 = cutlass.Int64(0)
        for r in cutlass.range_constexpr(GROUP):
            bits = cutlass.Int32(0)
            if ((anym >> r) & 1) == 1:
                bits = cutlass.Int32(15)
            else:
                if sSlot[r] == slot:
                    if sVis[r] == blk:
                        # open (tail) block of row r: tokens 4*vis .. p  (0-3 tokens)
                        bits = (cutlass.Int32(1) << sTail[r]) - 1
            m64 = m64 | (cutlass.Int64(bits) << (4 * r))
        mURow[g, u] = rowbase
        mUMask[g, u] = m64

    @cute.kernel
    def kernel(self, mIdx: cute.Tensor, mPos: cute.Tensor, mBT: cute.Tensor, mReq: cute.Tensor,
               mCount: cute.Tensor, mURow: cute.Tensor, mUMask: cute.Tensor,
               SharedStorage: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        g, _, _ = cute.arch.block_idx()
        n = mIdx.shape[0]
        r0 = g * GROUP

        smem = cutlass_utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        sKeys = st.keys.get_tensor(cute.make_layout(SORT_N + 32))
        sScan = st.scan.get_tensor(cute.make_layout(PREP_THREADS))
        sVis = st.vis.get_tensor(cute.make_layout(GROUP))
        sTail = st.tail.get_tensor(cute.make_layout(GROUP))
        sReq = st.req.get_tensor(cute.make_layout(GROUP))
        sSlot = st.slot.get_tensor(cute.make_layout(GROUP))
        sTailE = st.tailE.get_tensor(cute.make_layout(GROUP))
        sTailRank = st.tailRank.get_tensor(cute.make_layout(GROUP))

        # ---- A: per-row metadata: visible blocks, tail length, request ----------------------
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
            sVis[tid] = vis
            sTail[tid] = tl
            sReq[tid] = rq
        cute.arch.barrier()
        if tid < GROUP:
            rq = sReq[tid]
            sl = tid
            for jx in cutlass.range_constexpr(GROUP):
                jj = GROUP - 1 - jx
                if sReq[jj] == rq:
                    if jj <= tid:
                        sl = cutlass.Int32(jj)
            sSlot[tid] = sl
        cute.arch.barrier()

        # ---- B: selection keys (row k, column tid) ------------------------------------------
        for k in cutlass.range_constexpr(GROUP):
            key = cutlass.Int32(INT_MAX)
            nsel = sVis[k]
            if nsel > TOPK:
                nsel = cutlass.Int32(TOPK)
            if tid < nsel:
                b = mIdx[r0 + k, tid]
                if b >= 0:
                    key = (sSlot[k] << 27) | (b << 4) | k
            sKeys[k * PREP_THREADS + tid] = key
        if tid < 32:
            sKeys[SORT_N + tid] = cutlass.Int32(INT_MAX)
        cute.arch.barrier()

        # ---- C: bitonic sort of the 8192 keys (ascending) -----------------------------------
        for s in cutlass.range_constexpr(len(self.stages)):
            kk = self.stages[s][0]
            jj = self.stages[s][1]
            lj = jj.bit_length() - 1
            for t in range(SORT_N // 2 // PREP_THREADS):
                p = tid + t * PREP_THREADS
                lo = ((p >> lj) << (lj + 1)) + (p & (jj - 1))
                hi = lo + jj
                a = sKeys[lo]
                b = sKeys[hi]
                mn = a
                mx = b
                if b < a:
                    mn = b
                    mx = a
                if (lo & kk) == 0:
                    sKeys[lo] = mn
                    sKeys[hi] = mx
                else:
                    sKeys[lo] = mx
                    sKeys[hi] = mn
            cute.arch.barrier()

        # ---- D: run heads (distinct slot|block) and their row masks ------------------------
        cnt = cutlass.Int32(0)
        heads = []
        ents = []
        anys = []
        for q in cutlass.range_constexpr(16):
            e = tid * 16 + q
            key = sKeys[e]
            ent = key >> 4
            prev = cutlass.Int32(-1)
            if e > 0:
                prev = sKeys[e - 1] >> 4
            h = cutlass.Int32(0)
            if key != INT_MAX:
                if ent != prev:
                    h = cutlass.Int32(1)
            am = cutlass.Int32(0)
            if h == 1:
                inrun = cutlass.Int32(1)
                for d in cutlass.range_constexpr(32):
                    k2 = sKeys[e + d]
                    if (k2 >> 4) != ent:
                        inrun = cutlass.Int32(0)
                    if inrun == 1:
                        am = am | (cutlass.Int32(1) << (k2 & 15))
            heads.append(h)
            ents.append(ent)
            anys.append(am)
            cnt = cnt + h

        # ---- E: block-wide exclusive scan of head counts -----------------------------------
        sScan[tid] = cnt
        cute.arch.barrier()
        for s in cutlass.range_constexpr(9):
            off = 1 << s
            v = sScan[tid]
            if tid >= off:
                v = v + sScan[tid - off]
            cute.arch.barrier()
            sScan[tid] = v
            cute.arch.barrier()
        nuniq = sScan[PREP_THREADS - 1]
        pos = sScan[tid] - cnt
        cute.arch.barrier()
        upos = []
        for q in cutlass.range_constexpr(16):
            upos.append(pos)
            if heads[q] == 1:
                sKeys[pos] = ents[q]      # compact sorted unique entries into sKeys[0:nuniq]
                pos = pos + 1
        cute.arch.barrier()

        # ---- F: open tail blocks not already in the union (rank merge) ----------------------
        if tid < GROUP:
            tE = cutlass.Int32(INT_MAX)
            rank = cutlass.Int32(0)
            if sTail[tid] > 0:
                et = (sSlot[tid] << 23) | sVis[tid]
                lo = cutlass.Int32(0)
                hi = nuniq
                for it in cutlass.range_constexpr(14):
                    if lo < hi:
                        mid = (lo + hi) >> 1
                        if sKeys[mid] < et:
                            lo = mid + 1
                        else:
                            hi = mid
                rank = lo
                keep = cutlass.Int32(1)
                if lo < nuniq:
                    if sKeys[lo] == et:
                        keep = cutlass.Int32(0)
                for jx in cutlass.range_constexpr(GROUP):
                    if jx < tid:
                        if sTail[jx] > 0:
                            if ((sSlot[jx] << 23) | sVis[jx]) == et:
                                keep = cutlass.Int32(0)
                if keep == 1:
                    tE = et
            sTailE[tid] = tE
            sTailRank[tid] = rank
        cute.arch.barrier()

        # ---- G: write entries at their merged (sorted) positions ----------------------------
        for q in cutlass.range_constexpr(16):
            if heads[q] == 1:
                nless = cutlass.Int32(0)
                for t2 in cutlass.range_constexpr(GROUP):
                    if sTailE[t2] < ents[q]:
                        nless = nless + 1
                self.write_entry(mBT, mURow, mUMask, sReq, sSlot, sVis, sTail,
                                 g, upos[q] + nless, ents[q], anys[q])
        if tid < GROUP:
            tE = sTailE[tid]
            if tE != INT_MAX:
                nless = cutlass.Int32(0)
                for t2 in cutlass.range_constexpr(GROUP):
                    if sTailE[t2] < tE:
                        nless = nless + 1
                self.write_entry(mBT, mURow, mUMask, sReq, sSlot, sVis, sTail,
                                 g, sTailRank[tid] + nless, tE, cutlass.Int32(0))
        if tid == 0:
            nk = cutlass.Int32(0)
            for t2 in cutlass.range_constexpr(GROUP):
                if sTailE[t2] != INT_MAX:
                    nk = nk + 1
            mCount[g] = nuniq + nk


# ----------------------------------------------------------------------------------------------
# Kernel 2: grouped attention over the union
# ----------------------------------------------------------------------------------------------
class _GroupedAttention:
    @cute.jit
    def __call__(self, mQ: cute.Tensor, mKV: cute.Tensor, mGate: cute.Tensor, mOut: cute.Tensor,
                 mCount: cute.Tensor, mURow: cute.Tensor, mUMask: cute.Tensor, stream: cuda.CUstream):
        dt = cutlass.BFloat16
        # 128 B swizzled rows (8 x 64 bf16 atom): conflict-free ldmatrix and 16 B cp.async stores
        atom = cute.make_composed_layout(cute.make_swizzle(3, 3, 3), 0,
                                         cute.make_layout((8, 64), stride=(64, 1)))
        sQ_layout = cute.tile_to_shape(atom, (MMA_M, D), (0, 1))
        sKV_layout = cute.tile_to_shape(atom, (BLOCK_N, D), (0, 1))

        @cute.struct
        class SharedStorage:
            sQ: cute.struct.Align[cute.struct.MemRange[dt, cute.cosize(sQ_layout)], 1024]
            sKV: cute.struct.Align[cute.struct.MemRange[dt, cute.cosize(sKV_layout)], 1024]
            sRow: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 16], 16]
            sMask: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 16], 16]

        copy_atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), dt, num_bits_per_copy=128)
        gmem_tiled_copy = cute.make_tiled_copy_tv(
            copy_atom, cute.make_layout((ATTN_THREADS // 8, 8), stride=(8, 1)), cute.make_layout((1, 8)))
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(dt, cutlass.Float32, (16, 8, 16)),
            (ATTN_THREADS // 32, 1, 1),
            permutation_mnk=(ATTN_THREADS // 32 * 16, 16, 16))
        num_groups = (mQ.shape[0] + GROUP - 1) // GROUP
        self.kernel(mQ, mKV, mGate, mOut, mCount, mURow, mUMask, sQ_layout, sKV_layout,
                    gmem_tiled_copy, tiled_mma, SharedStorage).launch(
            grid=[num_groups, HKV, 1], block=[ATTN_THREADS, 1, 1],
            smem=SharedStorage.size_in_bytes(), stream=stream)

    @cute.jit
    def load_kv(self, mKV: cute.Tensor, which: cutlass.Int32, sRow: cute.Tensor, sMask: cute.Tensor,
                gmem_tiled_copy: cute.TiledCopy, tKsK: cute.Tensor, tKcK: cute.Tensor):
        """Gather one 64-token K or V tile (512 B per token) into shared memory with cp.async.
        Tokens no row of the group uses (tail padding, entries past the union) are zero-filled."""
        for m in cutlass.range_constexpr(cute.size(tKsK, mode=[1])):
            tok = tKcK[0, m, 0][0]
            ent = tok >> 2
            j = tok & 3
            used = (sMask[ent] >> cutlass.Int64(j)) & TOKEN_REP
            if used != 0:
                row = sRow[ent] + j
                g_row = cute.tiled_divide(mKV[row, which, None], (8,))
                for k in cutlass.range_constexpr(cute.size(tKsK, mode=[2])):
                    ki = tKcK[0, 0, k][1] >> 3
                    cute.copy(gmem_tiled_copy, g_row[None, ki], tKsK[None, m, k])
            else:
                tKsK[None, m, None].fill(0)

    @cute.kernel
    def kernel(self, mQ: cute.Tensor, mKV: cute.Tensor, mGate: cute.Tensor, mOut: cute.Tensor,
               mCount: cute.Tensor, mURow: cute.Tensor, mUMask: cute.Tensor,
               sQ_layout: cute.ComposedLayout, sKV_layout: cute.ComposedLayout,
               gmem_tiled_copy: cute.TiledCopy, tiled_mma: cute.TiledMma,
               SharedStorage: cutlass.Constexpr):
        tidx, _, _ = cute.arch.thread_idx()
        g, kvh, _ = cute.arch.block_idx()
        n = mQ.shape[0]
        r0 = g * GROUP

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sQ = storage.sQ.get_tensor(sQ_layout)
        sKV = storage.sKV.get_tensor(sKV_layout)
        sRow = storage.sRow.get_tensor(cute.make_layout(16))
        sMask = storage.sMask.get_tensor(cute.make_layout(16))
        sVt = cute.composition(sKV, cute.make_layout((D, BLOCK_N), stride=(BLOCK_N, 1)))

        # ---- gmem -> smem partitions -------------------------------------------------------
        gthr = gmem_tiled_copy.get_slice(tidx)
        tQsQ = gthr.partition_D(sQ)
        tQcQ = gthr.partition_S(cute.make_identity_tensor((MMA_M, D)))
        tKsK = gthr.partition_D(sKV)
        tKcK = gthr.partition_S(cute.make_identity_tensor((BLOCK_N, D)))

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

        # ---- MMA partitions ----------------------------------------------------------------
        thr_mma = tiled_mma.get_slice(tidx)
        tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
        tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sKV))
        tOrVt = thr_mma.make_fragment_B(thr_mma.partition_B(sVt))
        acc_O = _rmem(thr_mma.partition_shape_C((MMA_M, D)), cutlass.Float32)
        acc_O.fill(0.0)

        ldm = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16)
        ldm_t = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), cutlass.BFloat16)
        stc_Q = cute.make_tiled_copy_A(ldm, tiled_mma)
        stc_K = cute.make_tiled_copy_B(ldm, tiled_mma)
        stc_V = cute.make_tiled_copy_B(ldm_t, tiled_mma)
        tSsQ = stc_Q.get_slice(tidx).partition_S(sQ)
        tSrQ_v = stc_Q.get_slice(tidx).retile(tSrQ)
        tSsK = stc_K.get_slice(tidx).partition_S(sKV)
        tSrK_v = stc_K.get_slice(tidx).retile(tSrK)
        tOsVt = stc_V.get_slice(tidx).partition_S(sVt)
        tOrVt_v = stc_V.get_slice(tidx).retile(tOrVt)

        tScS_mn = _acc_mn_view(thr_mma.partition_C(cute.make_identity_tensor((MMA_M, BLOCK_N))))
        acc_O_mn = _acc_mn_view(acc_O)
        nrows_t = cute.size(acc_O_mn, mode=[0])   # 2 MMA rows per thread
        row_max = _rmem(cute.make_layout(nrows_t), cutlass.Float32)
        row_sum = _rmem(cute.make_layout(nrows_t), cutlass.Float32)
        row_max.fill(-math.inf)
        row_sum.fill(0.0)

        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        count = mCount[g]
        ntiles = (count + 15) >> 4
        for t in range(ntiles):
            # tile metadata: 16 union entries (kv row of token 0, 64-bit membership mask)
            if tidx < 16:
                e = t * 16 + tidx
                rb = cutlass.Int32(0)
                mk = cutlass.Int64(0)
                if e < count:
                    rb = mURow[g, e]
                    mk = mUMask[g, e]
                sRow[tidx] = rb
                sMask[tidx] = mk
            cute.arch.barrier()

            # K tile
            self.load_kv(mKV, kvh * 2, sRow, sMask, gmem_tiled_copy, tKsK, tKcK)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()

            # S = Q K^T
            acc_S = _rmem(thr_mma.partition_shape_C((MMA_M, BLOCK_N)), cutlass.Float32)
            acc_S.fill(0.0)
            for k in cutlass.range_constexpr(cute.size(tSsQ, mode=[2])):
                cute.copy(stc_Q, tSsQ[None, None, k], tSrQ_v[None, None, k])
                cute.copy(stc_K, tSsK[None, None, k], tSrK_v[None, None, k])
                cute.gemm(tiled_mma, acc_S, tSrQ[None, None, k], tSrK[None, None, k], acc_S)
            cute.arch.barrier()

            # V tile into the same buffer (overlaps the softmax below)
            self.load_kv(mKV, kvh * 2 + 1, sRow, sMask, gmem_tiled_copy, tKsK, tKcK)
            cute.arch.cp_async_commit_group()

            # membership mask: -inf for tokens this query row does not use
            acc_S_mn = _acc_mn_view(acc_S)
            for r in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[0])):
                qrow = tScS_mn[r, 0][0] >> 3
                for c in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[1])):
                    col = tScS_mn[r, c][1]
                    sh = qrow * 4 + (col & 3)
                    if ((sMask[col >> 2] >> cutlass.Int64(sh)) & 1) == 0:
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
                acc_O_mn[r, None].store(acc_O_mn[r, None].load() * corr)

            # P (bf16) in the A-operand layout
            rP = _rmem_like(acc_S, cutlass.BFloat16)
            rP.store(acc_S.load().to(cutlass.BFloat16))
            rP_div = cute.logical_divide(rP.layout, (None, None, 2))
            rP_view = cute.make_layout(
                ((rP_div.shape[0], rP_div.shape[2][0]), rP_div.shape[1], rP_div.shape[2][1]),
                stride=((rP_div.stride[0], rP_div.stride[2][0]), rP_div.stride[1], rP_div.stride[2][1]))
            tOrS = cute.make_tensor(rP.iterator, rP_view)

            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()

            # O += P V
            for k in cutlass.range_constexpr(cute.size(tOrS, mode=[2])):
                cute.copy(stc_V, tOsVt[None, None, k], tOrVt_v[None, None, k])
                cute.gemm(tiled_mma, acc_O, tOrS[None, None, k], tOrVt[None, None, k], acc_O)
            cute.arch.barrier()

        # ---- epilogue: O / sum -> bf16 -> * sigmoid(gate) (fp32) -> bf16 --------------------
        for r in cutlass.range_constexpr(nrows_t):
            s = row_sum[r]
            s = s + cute.arch.shuffle_sync_bfly(s, offset=2, mask=-1, mask_and_clamp=31)
            s = s + cute.arch.shuffle_sync_bfly(s, offset=1, mask=-1, mask_and_clamp=31)
            inv = cutlass.Float32(0.0)
            if s > 0.0:
                inv = 1.0 / s
            acc_O_mn[r, None].store(acc_O_mn[r, None].load() * inv)
        rO = _rmem_like(acc_O, cutlass.BFloat16)
        rO.store(acc_O.load().to(cutlass.BFloat16))

        tOcO = thr_mma.partition_C(cute.make_identity_tensor((MMA_M, D)))
        rG = _rmem_like(acc_O, cutlass.BFloat16)
        rG.fill(0.0)
        for i in cutlass.range_constexpr(cute.size(rG)):
            crd = tOcO[i]
            r = r0 + (crd[0] >> 3)
            if r < n:
                rG[i] = mGate[r, kvh * 8 + (crd[0] & 7), crd[1]]
        o_f = rO.load().to(cutlass.Float32)
        e_g = cute.math.exp2(rG.load().to(cutlass.Float32) * NEG_LOG2E, fastmath=True)
        rRes = _rmem_like(acc_O, cutlass.BFloat16)
        rRes.store((o_f / (e_g + 1.0)).to(cutlass.BFloat16))
        for i in cutlass.range_constexpr(cute.size(rRes)):
            crd = tOcO[i]
            r = r0 + (crd[0] >> 3)
            if r < n:
                mOut[r, kvh * 8 + (crd[0] & 7), crd[1]] = rRes[i]


# ----------------------------------------------------------------------------------------------
# Host wrapper (allocation, views, launch plumbing only)
# ----------------------------------------------------------------------------------------------
def _cute_tensor(t, dyn_modes, align=None):
    ct = from_dlpack(t, assumed_align=align) if align is not None else from_dlpack(t)
    for m in dyn_modes:
        ct = ct.mark_compact_shape_dynamic(mode=m, stride_order=t.dim_order(), divisibility=1)
    return ct


class Model(nn.Module):
    def __init__(self, chunk: int = 128) -> None:
        super().__init__()
        self._prep = _UnionPrep()
        self._attn = _GroupedAttention()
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
        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)

        key = (q.device.index,)
        if key not in self._compiled:
            prep = cute.compile(self._prep, c_idx, c_pos, c_bt, c_req, c_count, c_urow, c_umask, stream)
            attn = cute.compile(self._attn, c_q, c_kv, c_gate, c_out, c_count, c_urow, c_umask, stream)
            self._compiled[key] = (prep, attn)
        prep, attn = self._compiled[key]
        prep(c_idx, c_pos, c_bt, c_req, c_count, c_urow, c_umask, stream)
        attn(c_q, c_kv, c_gate, c_out, c_count, c_urow, c_umask, stream)
        return out
