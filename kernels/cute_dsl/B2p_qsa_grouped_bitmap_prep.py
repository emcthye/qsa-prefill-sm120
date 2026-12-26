"""Qwen4 QSA prefill sparse attention -- step B2p: bitmap-based union build in plain CuTe DSL.

Contract: see reference.py (the spec).  Two custom CuTe DSL kernels, launched back to back
on the current stream:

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
   5 block barriers per window instead of 91 + 21; ~41 KB shared memory.

2. ``_GroupedAttention`` (grid = (groups, 2 KV heads), 256 threads = 8 warps): unchanged from step
   B1 (byte-for-byte).  Block (g, h) computes the 16 rows x 8 query heads = 128 MMA rows of KV
   head h over the group's union in tiles of 64 tokens (16 union blocks); S = Q K^T and O += P V
   with mma.sync m16n8k16 bf16 -> fp32, fp32 online softmax, membership-mask -inf, epilogue
   O / sum -> bf16 -> * sigmoid(gate) in fp32 -> bf16; empty rows -> 0.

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
                 mCount: cute.Tensor, mURow: cute.Tensor, mUMask: cute.Tensor, stream: cuda.CUstream):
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
        self.kernel(mIdx, mPos, mBT, mReq, mCount, mURow, mUMask, SharedStorage).launch(
            grid=[num_groups, 1, 1], block=[PREP_THREADS, 1, 1],
            smem=SharedStorage.size_in_bytes(), stream=stream)

    @cute.kernel
    def kernel(self, mIdx: cute.Tensor, mPos: cute.Tensor, mBT: cute.Tensor, mReq: cute.Tensor,
               mCount: cute.Tensor, mURow: cute.Tensor, mUMask: cute.Tensor,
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
        # B1: O is kept as N_OCHUNK accumulators of O_CHUNK columns each; P V streams the V
        # fragments one chunk at a time (16 live fragment registers per k-step instead of 64).
        sVt_c = []
        acc_O = []
        for c in cutlass.range_constexpr(N_OCHUNK):
            sVt_c.append(cute.local_tile(sVt, (O_CHUNK, BLOCK_N), (c, 0)))
            a = _rmem(thr_mma.partition_shape_C((MMA_M, O_CHUNK)), cutlass.Float32)
            a.fill(0.0)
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
        lane = cute.arch.lane_idx()
        l7 = lane & 7
        hi = lane >> 4
        rowq = (cute.arch.warp_idx() << 4) + (lane & 15)
        tokk = l7 + (hi << 3)
        midk = (lane >> 3) & 1
        tokv = lane & 15
        offQ = []
        offK = []
        offV = []
        for j in cutlass.range_constexpr(4):
            offQ.append(rowq * 8 + ((2 * j + hi) ^ l7))
            offK.append(tokk * 8 + ((2 * j + midk) ^ l7))
            offV.append(tokv * 8 + ((2 * j + hi) ^ l7))
        lay_q = cute.make_layout(tSsQ[None, 0, 0].shape)
        lay_k = cute.make_layout(tSsK[None, 0, 0].shape)
        lay_v = cute.make_layout(tOsVt[0][None, 0, 0].shape)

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
                for m in cutlass.range_constexpr(cute.size(tSsQ, mode=[1])):
                    cute.copy(stc_Q, cute.make_tensor(
                        sQ_p[None, offQ[k % 4] + m * 128 + (k // 4) * (MMA_M * 8)].iterator, lay_q),
                        tSrQ_v[None, m, k])
                for m in cutlass.range_constexpr(cute.size(tSsK, mode=[1])):
                    cute.copy(stc_K, cute.make_tensor(
                        sKV_p[None, offK[k % 4] + m * 128 + (k // 4) * (BLOCK_N * 8)].iterator, lay_k),
                        tSrK_v[None, m, k])
                cute.gemm(tiled_mma, acc_S, tSrQ[None, None, k], tSrK[None, None, k], acc_S)
            cute.arch.barrier()

            # V tile into the same buffer (overlaps the softmax below)
            self.load_kv(mKV, kvh * 2 + 1, sRow, sMask, gmem_tiled_copy, tKsK, tKcK)
            cute.arch.cp_async_commit_group()

            # membership mask: -inf for tokens this query row does not use
            acc_S_mn = _acc_mn_view(acc_S)
            for r in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[0])):
                qsh = (tScS_mn[r, 0][0] >> 3) * 4
                for c in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[1])):
                    off = tScS0_mn[0, c][1]          # column of value c relative to col0
                    lo = cl + (off & 3)
                    ent = e0 + (off >> 2) + (lo >> 2)
                    if ((sMask[ent] >> cutlass.Int64(qsh + (lo & 3))) & 1) == 0:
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

            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()

            # O += P V, one O_CHUNK-column accumulator at a time (same k order per element)
            for c in cutlass.range_constexpr(N_OCHUNK):
                for k in cutlass.range_constexpr(cute.size(tOrS, mode=[2])):
                    for nn in cutlass.range_constexpr(cute.size(tOsVt[c], mode=[1])):
                        cute.copy(stc_V, cute.make_tensor(
                            sKV_p[None, offV[nn] + k * 128 + c * (BLOCK_N * 8)].iterator, lay_v),
                            tOrVt_v[None, nn, k])
                    cute.gemm(tiled_mma, acc_O[c], tOrS[None, None, k], tOrVt[None, None, k], acc_O[c])
            cute.arch.barrier()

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
                r = r0 + (crd[0] >> 3)
                if r < n:
                    rG[i] = mGate[r, kvh * 8 + (crd[0] & 7), crd[1]]
            o_f = rO.load().to(cutlass.Float32)
            e_g = cute.math.exp2(rG.load().to(cutlass.Float32) * NEG_LOG2E, fastmath=True)
            rRes = _rmem_like(acc_O[c], cutlass.BFloat16)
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
