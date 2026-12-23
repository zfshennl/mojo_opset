import math

import torch
import triton
import triton.extension.buffer.language as bl
import triton.language as tl
import triton.language.extra.cann.extension as al

from triton.language.extra.cann.extension import semantic as _cann_semantic
from triton.language.extra.cann.extension.core import builtin as _tl_builtin

from mojo_opset.kernels._npu_triton_utils import get_num_cores

"""
GmmSwigluQuant for NPU A5 (forward only): one fused launch (ops-transformer
gmm/grouped_matmul_swiglu_quant_v2 semantics, 950PR MX path):

    C     = (x . w) with MXFP8 dequant fused into the dot
    act, lin = C[:, :I], C[:, I:]          (weight halves, I = N // 2)
    S     = silu(clamp(act, max=L)) * clamp(lin, +-L),  L=0 disables
    y, y_scale = MX quant of S             (OCP: e = floor(log2 amax) - 8,
                                            32-element groups, e8m0 scales)

I/O (all contiguous; one e8m0 byte per 32 K elements; x/y scales are
row-major, weight_scale is N-major so rhs_scale tiles load in the
[BN, BK // 32] orientation tl.dot_scaled consumes, zero transposes;
K must be a multiple of 32 so the scale k-axis is exact):
    x           [M, K]         float8_e4m3fn
    weight      [E, K, N]      float8_e4m3fn   (N = 2I; first half = act)
    weight_scale[E, N, K/32]   uint8 e8m0
    x_scale     [M, K/32]      uint8 e8m0
    group_list  [E]            int64           (row cumsum, last == M)
    y           [M, I]         float8_e4m3fn
    y_scale     [M, ceil(I/32)]          uint8 e8m0

Rows [cumsum[g-1], cumsum[g]) of x multiply against weight[g]; E=1 is the
dense case.

The Cube and Vector cores are separated with explicit triton-ascend scopes:
the Cube scope runs the dual-dot MXFP8 GEMM and hands the two FP32
accumulators to the Vector cores' UB via fixpipe (ROW_SPLIT, one row half
per vector sub-block); the Vector scope computes SwiGLU + MX quant straight
from UB and writes the quantized outputs to GM. The SwiGLU halves never hit
GM. The single UB slot is reused across tiles of one program: the Cube side
only waits for the previous Vector consumption right before its next
fixpipe, so the next tile's GEMM overlaps the previous tile's epilogue.
"""

# Tile selection, gmm-style; BM/BN/BK are powers of two (non-pow2 scale-tile
# extents fault the AIC cube instruction and non-pow2 M is not fixpipe-legal).
_TILE_BUDGET_BYTES = 512 * 1024 // 2  # L1 / 2
_BK_MAX = 512
_BK_MIN = 32  # one MX scale block: tl.dot_scaled K granularity
_TileBKMaxWide = 256
_BK512_MIN_K = 6144
_WIDE_N_BK_MAX = 512
_DECODE_ROWS = 16
_BM_CAP = 256
_GROUP_BM_CAP = 128
_NUM_B = 2  # dual accumulators (act / lin halves)
_BAND_M = 8

# Cross-core sync flags (0-15). Cube->Vector marks a UB tile filled by
# fixpipe; Vector->Cube releases the UB slot after the epilogue read it.
_UB_READY_FLAG = tl.constexpr(8)
_UB_FREE_FLAG = tl.constexpr(10)


@_tl_builtin
def _fixpipe_f322f32(
    src,
    dst,
    dual_dst_mode=al.FixpipeDualDstMode.NO_DUAL,
    dma_mode=al.FixpipeDMAMode.NZ2ND,
    _semantic=None,
):
    """``al.fixpipe`` without pre-quant (FP32 L0C -> FP32 UB)."""
    return _cann_semantic.fixpipe(
        src,
        dst,
        dma_mode,
        dual_dst_mode,
        al.FixpipePreQuantMode.NO_QUANT,
        al.FixpipePreReluMode.NO_RELU,
        _semantic,
    )


def _align32(value: int) -> int:
    return (value + 31) // 32 * 32


def _pow2_floor(value: int) -> int:
    return 1 << (value.bit_length() - 1)


def _stage_tiles(rows: int, n: int, k: int, cores: int = 28):
    """Deterministic (BM, BN, BK) for the dual-dot MX kernel, gmm-style."""
    if rows <= _DECODE_ROWS:
        block_m, bn_cap = 16, 128
    else:
        block_m = min(rows, _BM_CAP)
        bn_cap = 128
    # Fixpipe ROW_SPLIT hands BLOCK_M / 2 rows to each vector sub-block.
    block_m = max(triton.next_power_of_2(block_m), _DECODE_ROWS)
    block_n = max(min(triton.next_power_of_2(n), bn_cap), 32)

    # L1 holds the fp8 operands plus one e8m0 byte per 32 K elements.
    per_k = ((_align32(block_m) + _NUM_B * _align32(block_n)) * 33) // 32
    block_k = min(_TILE_BUDGET_BYTES // per_k, _BK_MAX, k & ~(_BK_MIN - 1) or _BK_MIN)
    if block_n >= 128:
        block_k = min(block_k, _WIDE_N_BK_MAX if k >= _BK512_MIN_K else _TileBKMaxWide)
    # Keep BLOCK_K a power-of-two divisor of K: the K loop then tiles K
    # exactly, so the kb sweep ends on the k_blocks'th scale column. The AIC
    # dual-dot MX path needs a 64-wide (or wider) K tile.
    block_k = max(_pow2_floor(block_k), 64)
    if k & -k >= 64:
        block_k = min(block_k, k & -k)
    return block_m, block_n, block_k


def _stage_tiles_down(block_m: int, hidden: int, i_pad: int):
    """Deterministic (BN, BK) for the fused down-projection GMM (single dot)."""
    block_n = max(min(triton.next_power_of_2(max(hidden, 1)), 256), 32)
    per_k = ((_align32(block_m) + _align32(block_n)) * 33) // 32
    budget_k = min(_TILE_BUDGET_BYTES // per_k, _BK_MAX)
    block_k = max(_pow2_floor(max(budget_k, 64)), 64)
    lowbit = i_pad & -i_pad
    if lowbit >= 64:
        block_k = min(block_k, lowbit)
    return block_n, block_k


@triton.jit(do_not_specialize=["M", "N", "K", "HALF_N", "NUM_GROUPS"])
def _gmm_swiglu_quant_kernel(
    x, weight, x_scale, weight_scale, y, y_scale, group_list,
    M, N, K, HALF_N, NUM_GROUPS,
    limit,
    HAS_LIMIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CHUNK_M: tl.constexpr,
    VEC_ROWS: tl.constexpr,
):
    """y, y_scale = mxfp8_quant(silu(clamp(x @ W_g[:, :I])) * clamp(x @ W_g[:, I:])).

    Expert g owns rows [cumsum[g-1], cumsum[g]); m-blocks are group-relative
    and tail rows are masked at the group end. The Cube scope owns the GEMM
    and fixpipe; the Vector scope owns the SwiGLU + MX-quant epilogue.
    """
    K_GROUPS: tl.constexpr = BLOCK_K // 32
    N_GROUPS: tl.constexpr = BLOCK_N // 32
    HALF_M: tl.constexpr = BLOCK_M // 2

    pid_n = tl.program_id(axis=0)  # n-block over I (output cols)
    pid_c = tl.program_id(axis=1)  # m-chunk over flat (group, m-block) blocks
    half_n = HALF_N
    i_blocks = tl.cdiv(half_n, 32)
    k_blocks = tl.cdiv(K, 32)
    k_iters = tl.cdiv(K, BLOCK_K)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_kb = tl.arange(0, K_GROUPS)
    n_mask = offs_n < half_n

    # One UB slot per accumulator half; ROW_SPLIT delivers BLOCK_M // 2 rows
    # to each vector sub-block (sub_vec_id() selects the half).
    act_buf = bl.alloc(tl.float32, [HALF_M, BLOCK_N], al.ascend_address_space.UB)
    lin_buf = bl.alloc(tl.float32, [HALF_M, BLOCK_N], al.ascend_address_space.UB)

    # Flat m-block space, group-major: this chunk covers [b_lo, b_hi); the
    # cumsum walk needs no host-side group sizes and stops once covered.
    b_lo = pid_c * CHUNK_M
    b_hi = b_lo + CHUNK_M
    g = 0
    start = 0
    flat = 0
    tiles_done = 0
    while (flat < b_hi) & (g < NUM_GROUPS):
        end = tl.load(group_list + g).to(tl.int32)
        blocks_g = tl.cdiv(end - start, BLOCK_M)
        flat_next = flat + blocks_g
        if flat_next > b_lo:
            # Expert bases in int64: E * K * N can exceed int32.
            w_g = weight + g.to(tl.int64) * K * N
            ws_g = weight_scale + g.to(tl.int64) * N * k_blocks
            for pid_m in range(tl.maximum(b_lo - flat, 0), tl.minimum(b_hi - flat, blocks_g)):
                row_base = start + pid_m * BLOCK_M
                offs_m = row_base + tl.arange(0, BLOCK_M)
                m_mask = offs_m < end

                with al.scope(core_mode="cube", disable_auto_sync=True):
                    acc_act = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                    acc_lin = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                    # No K-axis masks: K % 32 == 0 is input-validated and BLOCK_K
                    # divides K, so the kb sweep stays inside the scale k-axis.
                    for k in range(0, k_iters):
                        k_ofs = k * BLOCK_K
                        kb = k * K_GROUPS + offs_kb
                        x_tile = tl.load(
                            x + offs_m[:, None] * K + (k_ofs + offs_k)[None, :],
                            mask=m_mask[:, None], other=0.0)
                        w1_tile = tl.load(
                            w_g + (k_ofs + offs_k)[:, None] * N + offs_n[None, :],
                            mask=n_mask[None, :], other=0.0)
                        # Second half (lin) at column n + I.
                        w2_tile = tl.load(
                            w_g + (k_ofs + offs_k)[:, None] * N + (half_n + offs_n)[None, :],
                            mask=n_mask[None, :], other=0.0)
                        xs_tile = tl.load(
                            x_scale + offs_m[:, None] * k_blocks + kb[None, :],
                            mask=m_mask[:, None], other=0)
                        ws1_tile = tl.load(
                            ws_g + offs_n[:, None] * k_blocks + kb[None, :],
                            mask=n_mask[:, None], other=0)
                        ws2_tile = tl.load(
                            ws_g + (half_n + offs_n)[:, None] * k_blocks + kb[None, :],
                            mask=n_mask[:, None], other=0)
                        al.compile_hint(x_tile, "dot_pad_only_k")
                        acc_act = tl.dot_scaled(x_tile, xs_tile, "e4m3", w1_tile,
                                                ws1_tile, "e4m3", acc=acc_act)
                        acc_lin = tl.dot_scaled(x_tile, xs_tile, "e4m3", w2_tile,
                                                ws2_tile, "e4m3", acc=acc_lin)
                    # Wait for the previous tile's UB consumption only right
                    # before refilling the single slot; the GEMM above already
                    # ran concurrently with the previous epilogue.
                    if tiles_done > 0:
                        al.sync_block_wait(
                            "vector", "cube", _UB_FREE_FLAG,
                            al.PIPE.PIPE_MTE3, al.PIPE.PIPE_FIX)
                    _fixpipe_f322f32(
                        acc_act, act_buf,
                        dual_dst_mode=al.FixpipeDualDstMode.ROW_SPLIT)
                    _fixpipe_f322f32(
                        acc_lin, lin_buf,
                        dual_dst_mode=al.FixpipeDualDstMode.ROW_SPLIT)
                    al.sync_block_set(
                        "cube", "vector", _UB_READY_FLAG,
                        al.PIPE.PIPE_FIX, al.PIPE.PIPE_V)

                with al.scope(core_mode="vector", disable_auto_sync=True):
                    al.sync_block_wait(
                        "cube", "vector", _UB_READY_FLAG,
                        al.PIPE.PIPE_FIX, al.PIPE.PIPE_V)
                    sub = al.sub_vec_id()
                    for row_chunk in range(0, HALF_M, VEC_ROWS):
                        act = bl.to_tensor(
                            act_buf.subview(
                                [row_chunk, 0], [VEC_ROWS, BLOCK_N], [1, 1]),
                            writable=False)
                        lin = bl.to_tensor(
                            lin_buf.subview(
                                [row_chunk, 0], [VEC_ROWS, BLOCK_N], [1, 1]),
                            writable=False)
                        if HAS_LIMIT:
                            act = tl.minimum(act, limit)
                            lin = tl.minimum(tl.maximum(lin, -limit), limit)
                        s = act * tl.sigmoid(act) * lin
                        s = tl.where(n_mask[None, :], s, 0.0)  # tail cols must not inflate amax
                        # V3 numerics: quantize the BF16-rounded view of S.
                        s = s.to(tl.bfloat16).to(tl.float32)

                        # ---- MX dynamic quant, 32-element groups, OCP scale algorithm ----
                        groups = s.reshape(VEC_ROWS, N_GROUPS, 32)
                        amax = tl.max(tl.abs(groups), axis=2)
                        e = tl.where(amax > 0.0, tl.floor(tl.log2(amax)) - 8.0, -127.0)
                        e = tl.maximum(e, -127.0)  # e8m0 encoding floor
                        q = groups * tl.exp2(-e)[:, :, None]
                        q = tl.minimum(tl.maximum(q, -448.0), 448.0)  # E4M3FN max, satfinite

                        local_rows = sub * HALF_M + row_chunk + tl.arange(0, VEC_ROWS)
                        rows_g = row_base + local_rows
                        m_mask_v = rows_g < end
                        y_ptrs = y + rows_g[:, None] * half_n + offs_n[None, :]
                        tl.store(
                            y_ptrs,
                            q.reshape(VEC_ROWS, BLOCK_N).to(y.dtype.element_ty),
                            mask=m_mask_v[:, None] & n_mask[None, :])
                        offs_gp = tl.arange(0, N_GROUPS)
                        g_col = pid_n * N_GROUPS + offs_gp  # first column of group j is g_col * 32
                        ys_ptrs = y_scale + rows_g[:, None] * i_blocks + g_col[None, :]
                        tl.store(
                            ys_ptrs,
                            (e + 127.0).to(tl.int32).to(tl.uint8),
                            mask=m_mask_v[:, None] & (g_col[None, :] * 32 < half_n))
                    al.sync_block_set(
                        "vector", "cube", _UB_FREE_FLAG,
                        al.PIPE.PIPE_MTE3, al.PIPE.PIPE_FIX)
                tiles_done += 1
        flat = flat_next
        start = end
        g += 1

    # Drain the last Vector release so every event counter is balanced before
    # the Cube core starts the next program on this core.
    if tiles_done > 0:
        with al.scope(core_mode="cube", disable_auto_sync=True):
            al.sync_block_wait(
                "vector", "cube", _UB_FREE_FLAG,
                al.PIPE.PIPE_MTE3, al.PIPE.PIPE_FIX)


@triton.jit
def _locate_block(
    group_list, mb, b_local, cur_g, cur_start, cur_flat, cur_have,
    NUM_GROUPS, BLOCK_M: tl.constexpr,
):
    """Locate flat group-relative block ``mb`` with a sequential group cursor.

    Tasks of one program are contiguous in (n-tile, block) order, so the block
    index advances by one inside a batch; the cursor only walks the cumsum when
    crossing an expert boundary (or resetting at a new n-tile).
    """
    reset = (cur_have == 0) | (b_local == 0) | (mb < cur_flat)
    cur_g = tl.where(reset, 0, cur_g)
    cur_start = tl.where(reset, 0, cur_start)
    cur_flat = tl.where(reset, 0, cur_flat)
    cur_end = tl.load(group_list + cur_g).to(tl.int32)
    cur_blocks = tl.cdiv(cur_end - cur_start, BLOCK_M)
    while (cur_g < NUM_GROUPS) & (cur_flat + cur_blocks <= mb):
        cur_flat = cur_flat + cur_blocks
        cur_start = cur_end
        cur_g = cur_g + 1
        cur_end = tl.load(group_list + tl.minimum(cur_g, NUM_GROUPS - 1)).to(tl.int32)
        cur_blocks = tl.cdiv(cur_end - cur_start, BLOCK_M)
    row_base = cur_start + (mb - cur_flat) * BLOCK_M
    return row_base, cur_end, cur_g, cur_start, cur_flat, 1


@triton.jit
def _gmm_down_batch_cube(
    y, y_scale, down_weight, down_weight_scale, out, group_list,
    b_lo, wcount, H, I_PAD, pid, NUM_GROUPS,
    GRID: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N2: tl.constexpr,
    BLOCK_K2: tl.constexpr,
):
    """One scheduling batch of the down-projection GMM (K=I, N=H) on Cube cores."""
    K2_GROUPS: tl.constexpr = BLOCK_K2 // 32
    i_scale_stride = I_PAD // 32
    num_pid_n2 = tl.cdiv(H, BLOCK_N2)
    total = num_pid_n2 * wcount
    task_start = (pid * total) // GRID
    task_end = ((pid + 1) * total) // GRID
    offs_k2 = tl.arange(0, BLOCK_K2)
    offs_kb2 = tl.arange(0, K2_GROUPS)
    cur_g = 0
    cur_start = 0
    cur_flat = 0
    cur_have = 0
    for task in range(task_start, task_end):
        pid_n2 = task // tl.maximum(wcount, 1)
        b_local = task - pid_n2 * wcount
        mb = b_lo + b_local
        row_base, row_end, cur_g, cur_start, cur_flat, cur_have = _locate_block(
            group_list, mb, b_local, cur_g, cur_start, cur_flat, cur_have,
            NUM_GROUPS, BLOCK_M)
        g = cur_g.to(tl.int64)
        offs_n2 = pid_n2 * BLOCK_N2 + tl.arange(0, BLOCK_N2)
        n_mask = offs_n2 < H
        offs_m = row_base + tl.arange(0, BLOCK_M)
        m_mask = offs_m < row_end
        w_g = down_weight + g * I_PAD * H
        ws_g = down_weight_scale + g * H * i_scale_stride
        acc = tl.zeros((BLOCK_M, BLOCK_N2), dtype=tl.float32)
        for k in range(0, I_PAD // BLOCK_K2):
            k_ofs = k * BLOCK_K2
            kb = k * K2_GROUPS + offs_kb2
            y_tile = tl.load(
                y + offs_m[:, None] * I_PAD + (k_ofs + offs_k2)[None, :],
                mask=m_mask[:, None], other=0.0)
            ys_tile = tl.load(
                y_scale + offs_m[:, None] * i_scale_stride + kb[None, :],
                mask=m_mask[:, None], other=0)
            w_tile = tl.load(
                w_g + (k_ofs + offs_k2)[:, None] * H + offs_n2[None, :],
                mask=n_mask[None, :], other=0.0)
            ws_tile = tl.load(
                ws_g + offs_n2[:, None] * i_scale_stride + kb[None, :],
                mask=n_mask[:, None], other=0)
            al.compile_hint(y_tile, "dot_pad_only_k")
            acc = tl.dot_scaled(y_tile, ys_tile, "e4m3", w_tile, ws_tile, "e4m3", acc=acc)
        tl.store(
            out + offs_m[:, None] * H + offs_n2[None, :],
            acc.to(out.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :])


@triton.jit(do_not_specialize=[
    "M", "N", "K", "HALF_N", "NUM_GROUPS", "H", "I_PAD", "NUM_BATCHES"
])
def _gmm_swiglu_quant_down_kernel(
    x, weight, x_scale, weight_scale,
    down_weight, down_weight_scale,
    y, y_scale, out, group_list,
    M, N, K, HALF_N, NUM_GROUPS, H, I_PAD, NUM_BATCHES,
    limit,
    HAS_LIMIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N2: tl.constexpr,
    BLOCK_K2: tl.constexpr,
    BATCH_BLOCKS: tl.constexpr,
    GRID: tl.constexpr,
    VEC_ROWS: tl.constexpr,
):
    """Fused GMM1+SwiGLU+MX quant and down-projection GMM2 in one launch.

    A persistent cube/vector grid walks group-relative m-blocks in scheduling batches.
    GMM1 uses the dual-dot MX body (gate/up N halves) with its SwiGLU+MX-quant
    epilogue on Vector; GMM2 runs as a separate wide single-dot Cube scope for
    the previous batch.  Separate scopes let the compiler reuse the L0C budget
    across the two GEMMs, so both keep BM=256 tiles.  A global barrier between
    batches publishes y/y_scale for the next batch's GMM2.
    """
    K_GROUPS: tl.constexpr = BLOCK_K // 32
    N_GROUPS: tl.constexpr = BLOCK_N // 32
    HALF_M: tl.constexpr = BLOCK_M // 2

    pid = tl.program_id(axis=0)
    half_n = HALF_N
    k_blocks1 = K // 32
    i_scale_stride = I_PAD // 32
    num_pid_n1 = tl.cdiv(half_n, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_kb = tl.arange(0, K_GROUPS)

    act_buf = bl.alloc(tl.float32, [HALF_M, BLOCK_N], al.ascend_address_space.UB)
    lin_buf = bl.alloc(tl.float32, [HALF_M, BLOCK_N], al.ascend_address_space.UB)

    total_blocks = 0
    start = 0
    for gi in range(0, NUM_GROUPS):
        end = tl.load(group_list + gi).to(tl.int32)
        total_blocks = total_blocks + tl.cdiv(end - start, BLOCK_M)
        start = end

    for batch in range(0, NUM_BATCHES + 1):
        is_g1_batch = batch < NUM_BATCHES
        b_lo1 = batch * BATCH_BLOCKS
        if is_g1_batch:
            wcount1 = tl.minimum(tl.maximum(total_blocks - b_lo1, 0), BATCH_BLOCKS)
        else:
            wcount1 = 0
        total1 = num_pid_n1 * wcount1
        task1_start = (pid * total1) // GRID
        task1_end = ((pid + 1) * total1) // GRID
        cur_g = 0
        cur_start = 0
        cur_flat = 0
        cur_have = 0

        # GMM1(batch): dual-dot Cube GEMM paired with Vector SwiGLU+MX quant.
        for task in range(task1_start, task1_end):
            pid_n = task // tl.maximum(wcount1, 1)
            b_local = task - pid_n * wcount1
            mb = b_lo1 + b_local
            row_base, row_end, cur_g, cur_start, cur_flat, cur_have = _locate_block(
                group_list, mb, b_local, cur_g, cur_start, cur_flat, cur_have,
                NUM_GROUPS, BLOCK_M)
            g = cur_g.to(tl.int64)
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            n_mask = offs_n < half_n
            offs_m = row_base + tl.arange(0, BLOCK_M)
            m_mask = offs_m < row_end

            with al.scope(core_mode="cube", disable_auto_sync=True):
                w_g = weight + g * K * N
                ws_g = weight_scale + g * N * k_blocks1
                acc_act = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                acc_lin = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for k in range(0, K // BLOCK_K):
                    k_ofs = k * BLOCK_K
                    kb = k * K_GROUPS + offs_kb
                    x_tile = tl.load(
                        x + offs_m[:, None] * K + (k_ofs + offs_k)[None, :],
                        mask=m_mask[:, None], other=0.0)
                    w1_tile = tl.load(
                        w_g + (k_ofs + offs_k)[:, None] * N + offs_n[None, :],
                        mask=n_mask[None, :], other=0.0)
                    w2_tile = tl.load(
                        w_g + (k_ofs + offs_k)[:, None] * N + (half_n + offs_n)[None, :],
                        mask=n_mask[None, :], other=0.0)
                    xs_tile = tl.load(
                        x_scale + offs_m[:, None] * k_blocks1 + kb[None, :],
                        mask=m_mask[:, None], other=0)
                    ws1_tile = tl.load(
                        ws_g + offs_n[:, None] * k_blocks1 + kb[None, :],
                        mask=n_mask[:, None], other=0)
                    ws2_tile = tl.load(
                        ws_g + (half_n + offs_n)[:, None] * k_blocks1 + kb[None, :],
                        mask=n_mask[:, None], other=0)
                    al.compile_hint(x_tile, "dot_pad_only_k")
                    acc_act = tl.dot_scaled(x_tile, xs_tile, "e4m3", w1_tile,
                                            ws1_tile, "e4m3", acc=acc_act)
                    acc_lin = tl.dot_scaled(x_tile, xs_tile, "e4m3", w2_tile,
                                            ws2_tile, "e4m3", acc=acc_lin)
                if task > task1_start:
                    al.sync_block_wait(
                        "vector", "cube", _UB_FREE_FLAG,
                        al.PIPE.PIPE_MTE3, al.PIPE.PIPE_FIX)
                _fixpipe_f322f32(
                    acc_act, act_buf,
                    dual_dst_mode=al.FixpipeDualDstMode.ROW_SPLIT)
                _fixpipe_f322f32(
                    acc_lin, lin_buf,
                    dual_dst_mode=al.FixpipeDualDstMode.ROW_SPLIT)
                al.sync_block_set(
                    "cube", "vector", _UB_READY_FLAG,
                    al.PIPE.PIPE_FIX, al.PIPE.PIPE_V)

            with al.scope(core_mode="vector", disable_auto_sync=True):
                al.sync_block_wait(
                    "cube", "vector", _UB_READY_FLAG,
                    al.PIPE.PIPE_FIX, al.PIPE.PIPE_V)
                sub = al.sub_vec_id()
                for row_chunk in range(0, HALF_M, VEC_ROWS):
                    act = bl.to_tensor(
                        act_buf.subview(
                            [row_chunk, 0], [VEC_ROWS, BLOCK_N], [1, 1]),
                        writable=False)
                    lin = bl.to_tensor(
                        lin_buf.subview(
                            [row_chunk, 0], [VEC_ROWS, BLOCK_N], [1, 1]),
                        writable=False)
                    if HAS_LIMIT:
                        act = tl.minimum(act, limit)
                        lin = tl.minimum(tl.maximum(lin, -limit), limit)
                    s = act * tl.sigmoid(act) * lin
                    s = tl.where(n_mask[None, :], s, 0.0)
                    s = s.to(tl.bfloat16).to(tl.float32)
                    groups = s.reshape(VEC_ROWS, N_GROUPS, 32)
                    amax = tl.max(tl.abs(groups), axis=2)
                    e = tl.where(amax > 0.0, tl.floor(tl.log2(amax)) - 8.0, -127.0)
                    e = tl.maximum(e, -127.0)
                    q = groups * tl.exp2(-e)[:, :, None]
                    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
                    local_rows = sub * HALF_M + row_chunk + tl.arange(0, VEC_ROWS)
                    rows_g = row_base + local_rows
                    m_mask_v = rows_g < row_end
                    y_ptrs = y + rows_g[:, None] * I_PAD + offs_n[None, :]
                    tl.store(
                        y_ptrs,
                        q.reshape(VEC_ROWS, BLOCK_N).to(y.dtype.element_ty),
                        mask=m_mask_v[:, None] & n_mask[None, :])
                    offs_gp = tl.arange(0, N_GROUPS)
                    g_col = pid_n * N_GROUPS + offs_gp
                    ys_ptrs = y_scale + rows_g[:, None] * i_scale_stride + g_col[None, :]
                    tl.store(
                        ys_ptrs,
                        (e + 127.0).to(tl.int32).to(tl.uint8),
                        mask=m_mask_v[:, None] & (g_col[None, :] * 32 < half_n))
                al.sync_block_set(
                    "vector", "cube", _UB_FREE_FLAG,
                    al.PIPE.PIPE_MTE3, al.PIPE.PIPE_FIX)

        # GMM2(batch-1): wide single-dot Cube GEMM overlaps the GMM1 epilogue.
        if batch > 0:
            b_lo2 = (batch - 1) * BATCH_BLOCKS
            wcount2 = tl.minimum(tl.maximum(total_blocks - b_lo2, 0), BATCH_BLOCKS)
            with al.scope(core_mode="cube", disable_auto_sync=True):
                _gmm_down_batch_cube(
                    y, y_scale, down_weight, down_weight_scale, out, group_list,
                    b_lo2, wcount2, H, I_PAD, pid, NUM_GROUPS,
                    GRID=GRID, BLOCK_M=BLOCK_M, BLOCK_N2=BLOCK_N2, BLOCK_K2=BLOCK_K2)

        with al.scope(core_mode="cube", disable_auto_sync=True):
            if task1_end > task1_start:
                al.sync_block_wait(
                    "vector", "cube", _UB_FREE_FLAG,
                    al.PIPE.PIPE_MTE3, al.PIPE.PIPE_FIX)
        al.sync_block_all("all", 15)

def _check_gmm_swiglu_quant_inputs(x, weight, weight_scale, x_scale, group_list, swiglu_limit):
    if x.dtype is not torch.float8_e4m3fn:
        raise ValueError("gmm_swiglu_quant x must be float8_e4m3fn.")
    if x.dim() < 1:
        raise ValueError("gmm_swiglu_quant input must have at least one dimension.")
    k = x.shape[-1]
    rows = x.numel() // k if k else 0
    e = weight.shape[0] if weight.dim() == 3 else 0
    if weight.dim() != 3 or weight.shape[1] != k or e < 1:
        raise ValueError(
            f"gmm_swiglu_quant weight must be [E, K, N]=[E>=1, {k}, N], got {list(weight.shape)}."
        )
    n = weight.shape[2]
    if n % 2:
        raise ValueError("gmm_swiglu_quant weight N must be even (two SwiGLU halves).")
    if k % 32:
        raise ValueError(
            f"gmm_swiglu_quant K must be a multiple of 32 (one MX group), got K={k}."
        )
    k_blocks = (k + 31) // 32
    if weight_scale.dim() != 3 or weight_scale.shape != (e, n, k_blocks) \
            or weight_scale.dtype not in (torch.uint8, torch.int8):
        raise ValueError(
            f"gmm_swiglu_quant weight_scale must be uint8/int8 e8m0 of shape [{e}, {n}, {k_blocks}] (N-major), "
            f"got {tuple(weight_scale.shape)} {weight_scale.dtype}."
        )
    if x_scale.dim() != 2 or x_scale.shape != (rows, k_blocks) \
            or x_scale.dtype not in (torch.uint8, torch.int8):
        raise ValueError(
            f"gmm_swiglu_quant x_scale must be uint8/int8 e8m0 of shape [{rows}, {k_blocks}], "
            f"got {tuple(x_scale.shape)} {x_scale.dtype}."
        )
    if group_list.dtype != torch.int64 or group_list.numel() != e:
        raise ValueError(
            f"gmm_swiglu_quant group_list must be int64 [{e}] (per-group row cumsum, "
            f"last == {rows})."
        )
    if not (x.device == weight.device == weight_scale.device == x_scale.device == group_list.device):
        raise ValueError("gmm_swiglu_quant tensors must share device.")
    if swiglu_limit < 0:
        raise ValueError("gmm_swiglu_quant swiglu_limit must be nonnegative.")


def gmm_swiglu_quant_fwd_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x_scale: torch.Tensor,
    group_list: torch.Tensor,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(y, y_scale) = mxfp8_quant(silu(clamp(x@W_left_g)) * clamp(x@W_right_g))."""
    _check_gmm_swiglu_quant_inputs(x, weight, weight_scale, x_scale, group_list, swiglu_limit)
    k = x.shape[-1]
    e = weight.shape[0]
    n = weight.shape[2]
    inter = n // 2
    rows = x.numel() // k
    if rows == 0:
        return (
            x.new_empty((0, inter), dtype=torch.float8_e4m3fn),
            x.new_zeros((0, triton.cdiv(inter, 32)), dtype=torch.uint8),
        )

    x_2d = x.reshape(rows, k).contiguous()
    weight_e = weight.contiguous()
    x_scale = x_scale.contiguous().view(rows, -1)
    group_list = group_list.contiguous()
    if weight_scale.dtype is not torch.uint8:
        weight_scale = weight_scale.view(torch.uint8)
    if x_scale.dtype is not torch.uint8:
        x_scale = x_scale.view(torch.uint8)
    weight_scale = weight_scale.contiguous().view(torch.uint8)

    # The AIC dual-dot MX FP8 path needs K tiles of at least 64 elements.
    # Shapes whose K is an odd multiple of 32 (K % 64 == 32) are zero-padded
    # once here; the padded lanes contribute nothing to the dot.
    k_pad = k
    if k % 64:
        k_pad = (k + 63) // 64 * 64
        k_blocks = k // 32
        k_blocks_pad = k_pad // 32
        x_pad = torch.zeros((rows, k_pad), dtype=torch.uint8, device=x.device)
        x_pad[:, :k] = x_2d.view(torch.uint8)
        x_2d = x_pad.view(torch.float8_e4m3fn)
        xs_pad = torch.zeros((rows, k_blocks_pad), dtype=torch.uint8, device=x.device)
        xs_pad[:, :k_blocks] = x_scale
        xs_pad[:, k_blocks:] = 127
        x_scale = xs_pad
        w_pad = torch.zeros((e, k_pad, n), dtype=torch.uint8, device=x.device)
        w_pad[:, :k, :] = weight_e.view(torch.uint8)
        weight_e = w_pad.view(torch.float8_e4m3fn)
        ws_pad = torch.zeros((e, n, k_blocks_pad), dtype=torch.uint8, device=x.device)
        ws_pad[:, :, :k_blocks] = weight_scale
        ws_pad[:, :, k_blocks:] = 127
        weight_scale = ws_pad
    weight = weight_e.view(e * k_pad, n)
    weight_scale = weight_scale.reshape(-1)

    # Tile by the average per-group row count (rows // e, no host-side group
    # sizes). Grouped dispatch widens BM by one power of two when the average
    # sits close to half a power-of-two block: that avoids splitting nearly
    # every expert into two m-blocks, each re-reading its weight slice.
    cores = get_num_cores("cube")
    avg_rows = max(rows // e, 1)
    if e > 1:
        # K >= 6144 already wants BK=512 at BM<=128; widening to BM=256
        # drops BK to 256 and loses more than the weight re-read saves.
        group_bm_cap = _BM_CAP if k_pad < _BK512_MIN_K else _GROUP_BM_CAP
        if avg_rows <= _DECODE_ROWS:
            tile_rows = _DECODE_ROWS
        else:
            tile_rows = triton.next_power_of_2(min(avg_rows, group_bm_cap))
        if tile_rows < group_bm_cap and tile_rows < avg_rows + math.isqrt(avg_rows):
            tile_rows *= 2
    else:
        tile_rows = rows
        # Widening dense tiles to 256 rows halves weight re-reads, but only
        # when the N dimension / row count keeps enough programs for the cores.
        block_n_hint = max(min(triton.next_power_of_2(inter), 128), 32)
        num_n_hint = triton.cdiv(inter, block_n_hint)
        if rows > _GROUP_BM_CAP:
            dense_bm_cap = _GROUP_BM_CAP
            if num_n_hint >= cores or (
                k_pad < _BK512_MIN_K
                and num_n_hint * triton.cdiv(rows, _BM_CAP) >= 4 * cores
            ):
                dense_bm_cap = _BM_CAP
            tile_rows = min(rows, dense_bm_cap)
    block_m, block_n, block_k = _stage_tiles(tile_rows, inter, k_pad)

    y = x_2d.new_empty((rows, inter), dtype=torch.float8_e4m3fn)
    y_scale = x_2d.new_zeros((rows, triton.cdiv(inter, 32)), dtype=torch.uint8)

    num_pid_n = triton.cdiv(inter, block_n)
    # Tight upper bound on sum_g ceil(count_g / BLOCK_M): k non-empty groups
    # contribute at most k + floor((rows - k) / BLOCK_M) full blocks.
    group_blocks = min(rows, e)
    m_blocks = group_blocks + (rows - group_blocks) // block_m
    chunk_m = _BAND_M if (
        num_pid_n >= cores
        or num_pid_n * triton.cdiv(m_blocks, _BAND_M) >= 8 * cores
    ) else 1
    launch_options = {}
    # Dual FP32 accumulators at BM*BN > 128*128 need the full 256 KiB L0C.
    if block_m * block_n > 128 * 128:
        launch_options["limit_auto_multi_buffer_of_local_buffer"] = "no-l0c"
    _gmm_swiglu_quant_kernel[(num_pid_n, triton.cdiv(m_blocks, chunk_m))](
        x_2d, weight, x_scale, weight_scale, y, y_scale, group_list,
        rows, n, k_pad, inter, e,
        float(swiglu_limit), swiglu_limit > 0.0,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, CHUNK_M=chunk_m,
        VEC_ROWS=min(block_m // 2, 64),
        **launch_options,
    )
    return y, y_scale


@torch.library.custom_op("mojo_npu_triton_a5::gmm_swiglu_quant_fwd", mutates_args=())
def gmm_swiglu_quant_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x_scale: torch.Tensor,
    group_list: torch.Tensor,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return gmm_swiglu_quant_fwd_impl(x, weight, weight_scale, x_scale, group_list, swiglu_limit)


@gmm_swiglu_quant_fwd.register_fake
def _gmm_swiglu_quant_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x_scale: torch.Tensor,
    group_list: torch.Tensor,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = x.numel() // x.shape[-1]
    inter = weight.shape[2] // 2
    blocks = -(-inter // 32)
    return (
        torch.empty((rows, inter), dtype=torch.float8_e4m3fn, device=x.device,
                    memory_format=torch.contiguous_format),
        torch.empty((rows, blocks), dtype=torch.uint8, device=x.device,
                    memory_format=torch.contiguous_format),
    )


def _check_gmm_swiglu_quant_down_inputs(
    x, weight, weight_scale, x_scale, group_list,
    down_weight, down_weight_scale, swiglu_limit,
):
    _check_gmm_swiglu_quant_inputs(x, weight, weight_scale, x_scale, group_list, swiglu_limit)
    hidden = x.shape[-1]
    e = weight.shape[0]
    inter = weight.shape[2] // 2
    i_blocks = (inter + 31) // 32
    if down_weight.dtype is not torch.float8_e4m3fn or down_weight.dim() != 3 \
            or tuple(down_weight.shape) != (e, inter, hidden):
        raise ValueError(
            f"gmm_swiglu_quant down_weight must be float8_e4m3fn [{e}, {inter}, {hidden}], "
            f"got {list(down_weight.shape)} {down_weight.dtype}."
        )
    if down_weight_scale.dtype not in (torch.uint8, torch.int8) or down_weight_scale.dim() != 3 \
            or tuple(down_weight_scale.shape) != (e, hidden, i_blocks):
        raise ValueError(
            f"gmm_swiglu_quant down_weight_scale must be uint8/int8 e8m0 of shape "
            f"[{e}, {hidden}, {i_blocks}] (N-major), "
            f"got {tuple(down_weight_scale.shape)} {down_weight_scale.dtype}."
        )
    if down_weight.device != x.device or down_weight_scale.device != x.device:
        raise ValueError("gmm_swiglu_quant down weights must share x device.")


def _pad_mxfp8_weights(weight, weight_scale, k, k_pad):
    """Zero-pad the K axis of E4M3 weights/scales to ``k_pad``."""
    e = weight.shape[0]
    n = weight.shape[2]
    k_blocks = (k + 31) // 32
    k_blocks_pad = k_pad // 32
    w_pad = torch.zeros((e, k_pad, n), dtype=torch.uint8, device=weight.device)
    w_pad[:, :k, :] = weight.contiguous().view(torch.uint8)
    ws_pad = torch.full(
        (e, n, k_blocks_pad), 127, dtype=torch.uint8, device=weight_scale.device)
    ws_pad[:, :, :k_blocks] = weight_scale.contiguous().view(torch.uint8)
    return w_pad.view(torch.float8_e4m3fn), ws_pad


def gmm_swiglu_quant_down_fwd_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x_scale: torch.Tensor,
    group_list: torch.Tensor,
    down_weight: torch.Tensor,
    down_weight_scale: torch.Tensor,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused GMM1+SwiGLU+MX quant+down GMM2; returns (out, y, y_scale)."""
    _check_gmm_swiglu_quant_down_inputs(
        x, weight, weight_scale, x_scale, group_list,
        down_weight, down_weight_scale, swiglu_limit)
    k = x.shape[-1]
    e = weight.shape[0]
    n = weight.shape[2]
    inter = n // 2
    rows = x.numel() // k
    hidden = k
    i_blocks = triton.cdiv(inter, 32)
    if rows == 0:
        return (
            torch.empty((0, hidden), dtype=torch.bfloat16, device=x.device,
                        memory_format=torch.contiguous_format),
            torch.empty((0, inter), dtype=torch.float8_e4m3fn, device=x.device,
                        memory_format=torch.contiguous_format),
            torch.empty((0, i_blocks), dtype=torch.uint8, device=x.device,
                        memory_format=torch.contiguous_format),
        )

    x_2d = x.reshape(rows, k).contiguous()
    weight_e = weight.contiguous()
    x_scale = x_scale.contiguous().view(rows, -1)
    group_list = group_list.contiguous()
    if weight_scale.dtype is not torch.uint8:
        weight_scale = weight_scale.view(torch.uint8)
    if x_scale.dtype is not torch.uint8:
        x_scale = x_scale.view(torch.uint8)
    weight_scale = weight_scale.contiguous().view(torch.uint8)

    # The AIC dual-dot MX FP8 path needs K tiles of at least 64 elements;
    # odd multiples of 32 are zero-padded once here.
    k_pad = k
    if k % 64:
        k_pad = (k + 63) // 64 * 64
        k_blocks = k // 32
        k_blocks_pad = k_pad // 32
        x_pad = torch.zeros((rows, k_pad), dtype=torch.uint8, device=x.device)
        x_pad[:, :k] = x_2d.view(torch.uint8)
        x_2d = x_pad.view(torch.float8_e4m3fn)
        xs_pad = torch.full((rows, k_blocks_pad), 127, dtype=torch.uint8, device=x.device)
        xs_pad[:, :k_blocks] = x_scale
        x_scale = xs_pad
        weight_e, weight_scale = _pad_mxfp8_weights(weight_e, weight_scale, k, k_pad)
    weight = weight_e.view(e * k_pad, n)
    weight_scale = weight_scale.reshape(-1).contiguous()

    # Down-projection K axis is I; pad to 64 for the same AIC MX dot path.
    i_pad = inter
    y_scale_cols = i_blocks
    if inter % 64:
        i_pad = (inter + 63) // 64 * 64
        y_scale_cols = i_pad // 32
        y_buf = torch.zeros((rows, i_pad), dtype=torch.uint8, device=x.device)
        y_scale_buf = torch.full(
            (rows, y_scale_cols), 127, dtype=torch.uint8, device=x.device)
        down_weight_e, down_weight_scale_e = _pad_mxfp8_weights(
            down_weight, down_weight_scale, inter, i_pad)
    else:
        y_buf = torch.empty((rows, inter), dtype=torch.uint8, device=x.device)
        y_scale_buf = torch.empty(
            (rows, y_scale_cols), dtype=torch.uint8, device=x.device)
        down_weight_e = down_weight.contiguous().view(torch.uint8).view(torch.float8_e4m3fn)
        down_weight_scale_e = (
            down_weight_scale.contiguous().view(torch.uint8)
            if down_weight_scale.dtype is not torch.uint8 else down_weight_scale.contiguous())
    y_out = y_buf.view(torch.float8_e4m3fn)
    down_weight = down_weight_e.contiguous()
    down_weight_scale = down_weight_scale_e.contiguous().reshape(-1)

    cores = get_num_cores("cube")
    avg_rows = max(rows // e, 1)
    if e > 1:
        group_bm_cap = _BM_CAP if k_pad < _BK512_MIN_K else _GROUP_BM_CAP
        if avg_rows <= _DECODE_ROWS:
            tile_rows = _DECODE_ROWS
        else:
            tile_rows = triton.next_power_of_2(min(avg_rows, group_bm_cap))
        if tile_rows < group_bm_cap and tile_rows < avg_rows + math.isqrt(avg_rows):
            tile_rows *= 2
    else:
        tile_rows = rows
        block_n_hint = max(min(triton.next_power_of_2(inter), 128), 32)
        num_n_hint = triton.cdiv(inter, block_n_hint)
        if rows > _GROUP_BM_CAP:
            dense_bm_cap = _GROUP_BM_CAP
            if num_n_hint >= cores or (
                k_pad < _BK512_MIN_K
                and num_n_hint * triton.cdiv(rows, _BM_CAP) >= 4 * cores
            ):
                dense_bm_cap = _BM_CAP
            tile_rows = min(rows, dense_bm_cap)
    block_m, block_n, block_k = _stage_tiles(tile_rows, inter, k_pad)
    block_n2, block_k2 = _stage_tiles_down(block_m, hidden, i_pad)

    out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=x.device,
                      memory_format=torch.contiguous_format)
    group_blocks = min(rows, e)
    m_blocks = group_blocks + (rows - group_blocks) // block_m
    # Dense/shared shapes have few m-blocks and weights; wider batches cut
    # barrier count. Grouped shapes favor narrower batches for GMM1/GMM2 overlap.
    batch_blocks = 32 if e == 1 else 16
    num_batches = triton.cdiv(m_blocks, batch_blocks)
    launch_options = {"disable_auto_inject_block_sync": True}
    if block_m * block_n > 128 * 128 or block_m * block_n2 > 128 * 128:
        launch_options["limit_auto_multi_buffer_of_local_buffer"] = "no-l0c"
    _gmm_swiglu_quant_down_kernel[(cores,)](
        x_2d, weight, x_scale, weight_scale,
        down_weight, down_weight_scale,
        y_out, y_scale_buf, out, group_list,
        rows, n, k_pad, inter, e, hidden, i_pad, num_batches,
        float(swiglu_limit), swiglu_limit > 0.0,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        BLOCK_N2=block_n2, BLOCK_K2=block_k2,
        BATCH_BLOCKS=batch_blocks, GRID=cores,
        VEC_ROWS=min(block_m // 2, 64),
        **launch_options,
    )
    if i_pad != inter:
        y_ret = y_out[:, :inter].contiguous()
        ys_ret = y_scale_buf[:, :i_blocks].contiguous()
    else:
        y_ret = y_out
        ys_ret = y_scale_buf
    return out, y_ret, ys_ret


@torch.library.custom_op("mojo_npu_triton_a5::gmm_swiglu_quant_down_fwd", mutates_args=())
def gmm_swiglu_quant_down_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x_scale: torch.Tensor,
    group_list: torch.Tensor,
    down_weight: torch.Tensor,
    down_weight_scale: torch.Tensor,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return gmm_swiglu_quant_down_fwd_impl(
        x, weight, weight_scale, x_scale, group_list,
        down_weight, down_weight_scale, swiglu_limit)


@gmm_swiglu_quant_down_fwd.register_fake
def _gmm_swiglu_quant_down_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x_scale: torch.Tensor,
    group_list: torch.Tensor,
    down_weight: torch.Tensor,
    down_weight_scale: torch.Tensor,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = x.numel() // x.shape[-1]
    hidden = x.shape[-1]
    inter = weight.shape[2] // 2
    blocks = -(-inter // 32)
    return (
        torch.empty((rows, hidden), dtype=torch.bfloat16, device=x.device,
                    memory_format=torch.contiguous_format),
        torch.empty((rows, inter), dtype=torch.float8_e4m3fn, device=x.device,
                    memory_format=torch.contiguous_format),
        torch.empty((rows, blocks), dtype=torch.uint8, device=x.device,
                    memory_format=torch.contiguous_format),
    )
