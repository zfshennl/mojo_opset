import math

import torch
import triton
import triton.extension.buffer.language as bl
import triton.language as tl
import triton.language.extra.cann.extension as al

from triton.language.extra.cann.extension import semantic as _cann_semantic
from triton.language.extra.cann.extension.core import builtin as _tl_builtin

from mojo_opset.kernels._gmm_w4a8 import infer_w4a8_layout
from mojo_opset.kernels._gmm_w4a8 import normalize_gmm_scale
from mojo_opset.kernels._gmm_w4a8 import normalize_w4a8_weight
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

The packed uint8/int8 weight regime is W4A8 with ``mega_moe_urma`` GMM1
semantics: E2M1 nibbles are expanded by the Vector core to the exact E4M3
W/64 bit pattern used by URMA, reordered to the Cube B operand's zN
fractal layout, and passed to L1 with ``al.copy`` (UB -> L1). The Cube
scope consumes them through ``tl.dot_scaled``; the FP32 accumulator is
scaled by 64 and rounded to BF16 before the same URMA clamp, separate-sigmoid
SwiGLU, and BF16-exponent MX quantization epilogue. Accepted packed layouts:
``nk`` [E,N,K/2], ``kn`` [E,K/2,N], ``k_n`` [E,K,N/2], and CATLASS
``Weight4BitnZ`` ``nz`` [E,K/32,N/16,16,16].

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
def _e2m1_nibble_to_e4m3_w64(nibble):
    """E2M1 code -> E4M3 byte bits storing value/64 (URMA 0x9C expansion)."""
    return (((nibble & 7) << 2) | ((nibble & 8) << 4)).to(tl.uint8)


@triton.jit
def _w4_to_w8_zn_tile(
    packed,
    col_parity,
    WEIGHT_LAYOUT: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Decode a packed W4 E2M1 tile into E4M3(W/64), reordered to Cube B zN.

    ``packed`` is the already-loaded raw byte tile for the selected layout:
      nk/kn: [BLOCK_K/2, BLOCK_N] packed along K;
      k_n:   [BLOCK_K, BLOCK_N]   (duplicated bytes + column parity select);
      nz:    [BLOCK_K/32, BLOCK_N/16, 16, 16] Weight4BitnZ bytes.
    Returns logical ``[BLOCK_K, BLOCK_N]`` E4M3 in the linearized zN fractal
    order ``[N/32, K/32, 32(K), 32(N)]`` consumed by the Cube B operand.
    """
    if WEIGHT_LAYOUT == 2:  # [E, K, N/2] packed along N
        nib = tl.where(col_parity[None, :] != 0, packed >> 4, packed & 0x0F)
        bits = _e2m1_nibble_to_e4m3_w64(nib)
    elif WEIGHT_LAYOUT == 3:  # Weight4BitnZ [K/32, N/16, 16, 16]
        lo = _e2m1_nibble_to_e4m3_w64(packed & 0x0F)
        hi = _e2m1_nibble_to_e4m3_w64(packed >> 4)
        bits = tl.reshape(
            tl.permute(
                tl.reshape(
                    tl.join(lo, hi),
                    (BLOCK_K // 32, BLOCK_N // 16, 16, 32),
                ),
                (0, 3, 1, 2),
            ),
            (BLOCK_K, BLOCK_N),
        ).to(tl.uint8)
    else:  # nk/kn: [E, ..., K/2] packed along K
        lo = _e2m1_nibble_to_e4m3_w64(packed & 0x0F)
        hi = _e2m1_nibble_to_e4m3_w64(packed >> 4)
        bits = tl.reshape(
            tl.permute(tl.join(lo, hi), (0, 2, 1)),
            (BLOCK_K, BLOCK_N),
        ).to(tl.uint8)
    w8 = bits.to(tl.float8e4nv, bitcast=True)
    w4d = tl.reshape(w8, (BLOCK_K // 32, 32, BLOCK_N // 32, 32))
    return tl.reshape(tl.permute(w4d, (2, 0, 1, 3)), (BLOCK_K, BLOCK_N))


@triton.jit(do_not_specialize=["M", "N", "K", "HALF_N", "NUM_GROUPS"])
def _gmm_swiglu_quant_w4a8_kernel(
    x, weight, x_scale, weight_scale, y, y_scale, group_list,
    M, N, K, HALF_N, NUM_GROUPS,
    limit,
    WEIGHT_LAYOUT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CHUNK_M: tl.constexpr,
    VEC_ROWS: tl.constexpr,
):
    """URMA A8W4 GMM1 + SwiGLU + MXFP8 epilogue.

    E2M1 nibbles are expanded in the Vector scope to the exact E4M3 W/64
    bit pattern used by ``mega_moe_urma``, reordered to the Cube B operand's
    zN fractal layout (fractalSizes [32, 32] for A5 FP8), and handed to the
    Cube scope through UB -> L1.  The native e4m3xe4m3 MX dot then matches
    URMA's MmadMx; its FP32 accumulator is scaled by 64 and rounded to BF16
    before URMA's SwiGLU / MxQuant epilogue.
    """
    K_GROUPS: tl.constexpr = BLOCK_K // 32
    N_GROUPS: tl.constexpr = BLOCK_N // 32
    HALF_M: tl.constexpr = BLOCK_M // 2
    BK_HALF: tl.constexpr = BLOCK_K // 2
    W_READY_FLAG: tl.constexpr = 0
    W_FREE_FLAG: tl.constexpr = 1

    pid_n = tl.program_id(axis=0)
    pid_c = tl.program_id(axis=1)
    half_n = HALF_N
    i_blocks = tl.cdiv(half_n, 32)
    k_blocks = tl.cdiv(K, 32)
    k_iters = tl.cdiv(K, BLOCK_K)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_kp = tl.arange(0, BK_HALF)
    offs_kb = tl.arange(0, K_GROUPS)
    offs_k32 = tl.arange(0, BLOCK_K // 32)
    offs_nblk = tl.arange(0, BLOCK_N // 16)
    offs_ni = tl.arange(0, 16)
    offs_kbyte = tl.arange(0, 16)
    n_mask = offs_n < half_n
    col1 = offs_n
    col2 = half_n + offs_n

    act_buf = bl.alloc(tl.float32, [HALF_M, BLOCK_N], al.ascend_address_space.UB)
    lin_buf = bl.alloc(tl.float32, [HALF_M, BLOCK_N], al.ascend_address_space.UB)
    act_l1 = bl.alloc(tl.float8e4nv, [BLOCK_K, BLOCK_N], al.ascend_address_space.L1)
    lin_l1 = bl.alloc(tl.float8e4nv, [BLOCK_K, BLOCK_N], al.ascend_address_space.L1)

    # Initial free-buffer credit so Vector waits unconditionally for every
    # K panel (same handshake as the A8W4 batched MX kernel).
    with al.scope(core_mode="cube"):
        al.sync_block_set("cube", "vector", W_FREE_FLAG,
                          al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3)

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
            # Every packed W4A8 layout stores K*N/2 bytes per expert.
            w_g = weight + g.to(tl.int64) * (K // 2) * N
            ws_g = weight_scale + g.to(tl.int64) * N * k_blocks
            for pid_m in range(tl.maximum(b_lo - flat, 0), tl.minimum(b_hi - flat, blocks_g)):
                row_base = start + pid_m * BLOCK_M
                offs_m = row_base + tl.arange(0, BLOCK_M)
                m_mask = offs_m < end

                with al.scope(core_mode="vector"):
                    for k in range(0, k_iters):
                        al.sync_block_wait(
                            "cube", "vector", W_FREE_FLAG,
                            al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3)
                        if al.sub_vec_id() == 0:
                            k_ofs = k * BLOCK_K
                            if WEIGHT_LAYOUT == 0:  # [E, N, K/2] (URMA raw)
                                kp = (k_ofs // 2) + offs_kp
                                packed1 = tl.load(
                                    w_g + col1[None, :].to(tl.int64) * (K // 2) + kp[:, None].to(tl.int64),
                                    mask=n_mask[None, :], other=0)
                                packed2 = tl.load(
                                    w_g + col2[None, :].to(tl.int64) * (K // 2) + kp[:, None].to(tl.int64),
                                    mask=n_mask[None, :], other=0)
                            elif WEIGHT_LAYOUT == 1:  # [E, K/2, N]
                                kp = (k_ofs // 2) + offs_kp
                                packed1 = tl.load(
                                    w_g + kp[:, None].to(tl.int64) * N + col1[None, :].to(tl.int64),
                                    mask=n_mask[None, :], other=0)
                                packed2 = tl.load(
                                    w_g + kp[:, None].to(tl.int64) * N + col2[None, :].to(tl.int64),
                                    mask=n_mask[None, :], other=0)
                            elif WEIGHT_LAYOUT == 2:  # [E, K, N/2]
                                kk = k_ofs + offs_k
                                packed1 = tl.load(
                                    w_g + kk[:, None].to(tl.int64) * (N // 2) + (col1[None, :] // 2),
                                    mask=n_mask[None, :], other=0)
                                packed2 = tl.load(
                                    w_g + kk[:, None].to(tl.int64) * (N // 2) + (col2[None, :] // 2),
                                    mask=n_mask[None, :], other=0)
                            else:  # Weight4BitnZ [K/32, N/16, 16, 16]
                                kb_nz = (k_ofs // 32) + offs_k32
                                nb_tile = pid_n * BLOCK_N // 16
                                half_blocks = half_n // 16
                                nb1 = nb_tile + offs_nblk
                                nb2 = half_blocks + nb_tile + offs_nblk
                                n_blocks = N // 16
                                kb64 = kb_nz[:, None, None, None].to(tl.int64)
                                packed1 = tl.load(
                                    w_g + kb64 * n_blocks * 256
                                        + nb1[None, :, None, None].to(tl.int64) * 256
                                        + offs_ni[None, None, :, None].to(tl.int64) * 16
                                        + offs_kbyte[None, None, None, :].to(tl.int64),
                                    mask=(nb1 < half_blocks)[None, :, None, None], other=0)
                                packed2 = tl.load(
                                    w_g + kb64 * n_blocks * 256
                                        + nb2[None, :, None, None].to(tl.int64) * 256
                                        + offs_ni[None, None, :, None].to(tl.int64) * 16
                                        + offs_kbyte[None, None, None, :].to(tl.int64),
                                    mask=(nb2 < n_blocks)[None, :, None, None], other=0)
                            w1_frac = _w4_to_w8_zn_tile(
                                packed1, col1 & 1, WEIGHT_LAYOUT, BLOCK_K, BLOCK_N)
                            w2_frac = _w4_to_w8_zn_tile(
                                packed2, col2 & 1, WEIGHT_LAYOUT, BLOCK_K, BLOCK_N)
                            w1_ub = bl.to_buffer(w1_frac, al.ascend_address_space.UB)
                            w2_ub = bl.to_buffer(w2_frac, al.ascend_address_space.UB)
                            al.copy(w1_ub, act_l1)
                            al.copy(w2_ub, lin_l1)
                        al.sync_block_set(
                            "vector", "cube", W_READY_FLAG,
                            al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1)
                with al.scope(core_mode="cube"):
                    acc_act = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                    acc_lin = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                    for k in range(0, k_iters):
                        al.sync_block_wait(
                            "vector", "cube", W_READY_FLAG,
                            al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1)
                        k_ofs = k * BLOCK_K
                        kb = k * K_GROUPS + offs_kb
                        x_tile = tl.load(
                            x + offs_m[:, None] * K + (k_ofs + offs_k)[None, :],
                            mask=m_mask[:, None], other=0.0)
                        xs_tile = tl.load(
                            x_scale + offs_m[:, None] * k_blocks + kb[None, :],
                            mask=m_mask[:, None], other=0)
                        ws1_tile = tl.load(
                            ws_g + offs_n[:, None] * k_blocks + kb[None, :],
                            mask=n_mask[:, None], other=0)
                        ws2_tile = tl.load(
                            ws_g + (half_n + offs_n)[:, None] * k_blocks + kb[None, :],
                            mask=n_mask[:, None], other=0)
                        w1_tile = bl.to_tensor(act_l1, writable=False)
                        w2_tile = bl.to_tensor(lin_l1, writable=False)
                        al.compile_hint(x_tile, "dot_pad_only_k")
                        acc_act = tl.dot_scaled(x_tile, xs_tile, "e4m3", w1_tile,
                                                ws1_tile, "e4m3", acc=acc_act)
                        acc_lin = tl.dot_scaled(x_tile, xs_tile, "e4m3", w2_tile,
                                                ws2_tile, "e4m3", acc=acc_lin)
                        al.sync_block_set(
                            "cube", "vector", W_FREE_FLAG,
                            al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3)
                    # Wait for the previous tile's UB epilogue only right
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

                with al.scope(core_mode="vector"):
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
                        # URMA GMM1 Fixpipe: multiply by 64 and round to BF16.
                        gate = (act * 64.0).to(tl.bfloat16).to(tl.float32)
                        up = (lin * 64.0).to(tl.bfloat16).to(tl.float32)
                        # URMA activationClamp=None -> FLT_MAX still runs Mins/Maxs.
                        gate = tl.minimum(gate, limit)
                        up = tl.minimum(tl.maximum(up, -limit), limit)
                        # URMA SeparateSwiGluSigmoid=true:
                        # sigmoid = 1/(1+exp(-gate)); silu = gate*sigmoid; out=silu*up.
                        sigmoid = 1.0 / (1.0 + tl.exp(-gate))
                        s = (gate * sigmoid) * up
                        s = tl.where(n_mask[None, :], s, 0.0)
                        s = s.to(tl.bfloat16).to(tl.float32)

                        # URMA MxQuant: BF16 exponent max -> E8M0 code;
                        # BF16 multiply by reciprocal; FP8 SAT RINT.
                        groups = s.reshape(VEC_ROWS, N_GROUPS, 32)
                        abs_groups = tl.abs(groups)
                        bad_elem = (groups != groups) | (abs_groups > 3.3895313892515355e38)
                        bad = tl.max(tl.where(bad_elem, 1.0, 0.0), axis=2) > 0.0
                        amax = tl.max(abs_groups, axis=2)
                        safe_amax = tl.where(bad | (amax != amax), 1.0, amax)
                        small = (safe_amax < 1.1754943508222875e-38) & (~bad)
                        exp_field = tl.floor(tl.log2(safe_amax)) + 127.0
                        scale_code = tl.maximum(exp_field - 8.0, 0.0)
                        scale_code = tl.where(small, 0.0, scale_code)
                        scale_code = tl.where(bad, 255.0, scale_code)
                        reciprocal = tl.exp2(127.0 - scale_code)
                        reciprocal = tl.where(small, 0.0, reciprocal)
                        reciprocal = tl.where(bad, 1.0, reciprocal)
                        reciprocal_bf16 = reciprocal.to(tl.bfloat16).to(tl.float32)
                        scaled = (groups * reciprocal_bf16[:, :, None]).to(tl.bfloat16).to(tl.float32)
                        q3 = tl.minimum(tl.maximum(scaled, -448.0), 448.0).to(tl.float8e4nv)
                        nan_bits = tl.full((VEC_ROWS, N_GROUPS, 32), 0x7F, tl.uint8)
                        nan_fp8 = nan_bits.to(tl.float8e4nv, bitcast=True)
                        q3 = tl.where(bad[:, :, None], nan_fp8, q3)

                        local_rows = sub * HALF_M + row_chunk + tl.arange(0, VEC_ROWS)
                        rows_g = row_base + local_rows
                        m_mask_v = rows_g < end
                        y_ptrs = y + rows_g[:, None] * half_n + offs_n[None, :]
                        tl.store(
                            y_ptrs,
                            q3.reshape(VEC_ROWS, BLOCK_N).to(y.dtype.element_ty),
                            mask=m_mask_v[:, None] & n_mask[None, :])
                        offs_gp = tl.arange(0, N_GROUPS)
                        g_col = pid_n * N_GROUPS + offs_gp
                        ys_ptrs = y_scale + rows_g[:, None] * i_blocks + g_col[None, :]
                        tl.store(
                            ys_ptrs,
                            scale_code.to(tl.int32).to(tl.uint8),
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
        with al.scope(core_mode="cube"):
            al.sync_block_wait(
                "vector", "cube", _UB_FREE_FLAG,
                al.PIPE.PIPE_MTE3, al.PIPE.PIPE_FIX)
    with al.scope(core_mode="vector"):
        al.sync_block_wait(
            "cube", "vector", W_FREE_FLAG,
            al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3)


def _check_gmm_swiglu_quant_inputs(x, weight, weight_scale, x_scale, group_list, swiglu_limit, weight_layout="auto"):
    if x.dtype is not torch.float8_e4m3fn:
        raise ValueError("gmm_swiglu_quant x must be float8_e4m3fn.")
    if x.dim() < 1:
        raise ValueError("gmm_swiglu_quant input must have at least one dimension.")
    k = x.shape[-1]
    rows = x.numel() // k if k else 0
    if weight.dtype is torch.float8_e4m3fn:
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
    elif weight.dtype in (torch.uint8, torch.int8):
        if k % 64:
            raise ValueError(
                f"gmm_swiglu_quant W4A8 requires K divisible by 64, got K={k}."
            )
        if weight.dim() not in (3, 5) or weight.shape[0] < 1:
            raise ValueError(
                f"gmm_swiglu_quant W4A8 weight must be 3D packed or 5D Weight4BitnZ with E>=1, "
                f"got {tuple(weight.shape)}."
            )
        e = weight.shape[0]
        k_blocks = k // 32
        if weight_scale.dim() not in (3, 4) or weight_scale.shape[0] != e:
            raise ValueError(
                f"gmm_swiglu_quant weight_scale must be [E, N, K/32] or [E, N, K/64, 2] "
                f"with E={e}, got {tuple(weight_scale.shape)}."
            )
        n = weight_scale.shape[1]
        normalize_gmm_scale(weight_scale, prefix=(e, n), k_blocks=k_blocks, name="weight_scale")
        normalize_gmm_scale(x_scale, prefix=(rows,), k_blocks=k_blocks, name="x_scale")
        infer_w4a8_layout(weight, e=e, n=n, k=k, requested=weight_layout)
    else:
        raise ValueError(
            "gmm_swiglu_quant supports float8_e4m3fn x and float8_e4m3fn or "
            "packed uint8/int8 E2M1 weight."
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


def _cap_w4a8_tiles(block_m: int, block_n: int, block_k: int, layout_code: int):
    """Fit the Vector-side decode temporary UB for each packed weight layout.

    The W4 path expands packed weights into UB before ``al.copy`` to L1; the
    compiler's SIMD temporaries scale with BLOCK_K * BLOCK_N and differ by
    layout (``k_n`` loads the full unpacked extent, ``nz`` loads 4D
    Weight4BitnZ tiles, while ``nk``/``kn`` load half).  These caps keep the
    fused Vector scope inside the 216 KiB A5 UB budget for every tile choice
    produced by :func:`_stage_tiles`.
    """
    if layout_code == 2:  # k_n: [E, K, N/2]
        block_n = min(block_n, 64)
        if block_n <= 32:
            cap = 256 if block_m <= 128 else 64
        else:
            cap = 128 if block_m <= 128 else 64
        block_k = min(block_k, cap)
    elif layout_code == 3:  # nz: Weight4BitnZ [K/32, N/16, 16, 16]
        cap = 128 if block_n >= 128 else 512
        block_k = min(block_k, cap)
    elif layout_code == 1:  # kn: [E, K/2, N]
        if block_n >= 128:
            cap = 64 if block_m >= 256 else 256
        elif block_n <= 32:
            cap = 512
        else:
            cap = 256 if block_m >= 128 else 512
        block_k = min(block_k, cap)
    else:  # nk: [E, N, K/2]
        if block_n >= 128:
            cap = 64 if block_m >= 256 else 256
        else:
            cap = 512
        block_k = min(block_k, cap)
    return block_n, block_k


def _select_tiles(rows: int, e: int, inter: int, k: int, w4_layout_code: int | None = None):
    cores = get_num_cores("cube")
    avg_rows = max(rows // e, 1)
    if e > 1:
        group_bm_cap = _BM_CAP if k < _BK512_MIN_K else _GROUP_BM_CAP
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
                k < _BK512_MIN_K
                and num_n_hint * triton.cdiv(rows, _BM_CAP) >= 4 * cores
            ):
                dense_bm_cap = _BM_CAP
            tile_rows = min(rows, dense_bm_cap)
    # The W4 Vector scope already spends UB on packed-weight decode; keep its
    # dual FP32 fixpipe slot at 128 rows so decode temporaries and epilogue
    # buffers fit together on A5.
    if w4_layout_code is not None:
        tile_rows = min(tile_rows, _GROUP_BM_CAP)
    block_m, block_n, block_k = _stage_tiles(tile_rows, inter, k)
    if w4_layout_code is not None:
        block_n, block_k = _cap_w4a8_tiles(block_m, block_n, block_k, w4_layout_code)
    num_pid_n = triton.cdiv(inter, block_n)
    group_blocks = min(rows, e)
    m_blocks = group_blocks + (rows - group_blocks) // block_m
    chunk_m = _BAND_M if (
        num_pid_n >= cores
        or num_pid_n * triton.cdiv(m_blocks, _BAND_M) >= 8 * cores
    ) else 1
    return block_m, block_n, block_k, num_pid_n, m_blocks, chunk_m


def _gmm_swiglu_quant_w4a8_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x_scale: torch.Tensor,
    group_list: torch.Tensor,
    swiglu_limit: float,
    weight_layout: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    k = x.shape[-1]
    rows = x.numel() // k
    e = weight.shape[0]
    k_blocks = k // 32
    n = weight_scale.shape[1]
    inter = n // 2
    layout, layout_code = infer_w4a8_layout(
        weight, e=e, n=n, k=k, requested=weight_layout
    )
    weight_u8 = normalize_w4a8_weight(weight, layout=layout)
    ws_u8, _ = normalize_gmm_scale(
        weight_scale, prefix=(e, n), k_blocks=k_blocks, name="weight_scale"
    )
    xs_u8, _ = normalize_gmm_scale(
        x_scale, prefix=(rows,), k_blocks=k_blocks, name="x_scale"
    )
    if rows == 0:
        return (
            x.new_empty((0, inter), dtype=torch.float8_e4m3fn),
            x.new_zeros((0, triton.cdiv(inter, 32)), dtype=torch.uint8),
        )

    x_2d = x.reshape(rows, k).contiguous()
    group_list = group_list.contiguous()
    weight_flat = weight_u8.reshape(-1)
    ws_flat = ws_u8.reshape(-1)
    xs_2d = xs_u8.reshape(rows, k_blocks)

    block_m, block_n, block_k, num_pid_n, m_blocks, chunk_m = _select_tiles(
        rows, e, inter, k, layout_code
    )
    y = x_2d.new_empty((rows, inter), dtype=torch.float8_e4m3fn)
    y_scale = x_2d.new_zeros((rows, triton.cdiv(inter, 32)), dtype=torch.uint8)
    limit = float(swiglu_limit) if swiglu_limit > 0 else 3.4028234663852886e38
    # This kernel owns every cross-core L1/UB handshake explicitly with
    # sync_block_set/wait; disable the compiler's automatic block-sync pass so
    # it cannot reorder or stack events against the manual semaphores.
    launch_options = {"disable_auto_inject_block_sync": True}
    if block_m * block_n > 128 * 128:
        launch_options["limit_auto_multi_buffer_of_local_buffer"] = "no-l0c"
    _gmm_swiglu_quant_w4a8_kernel[(num_pid_n, triton.cdiv(m_blocks, chunk_m))](
        x_2d, weight_flat, xs_2d, ws_flat, y, y_scale, group_list,
        rows, n, k, inter, e,
        limit,
        layout_code,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, CHUNK_M=chunk_m,
        VEC_ROWS=min(block_m // 2, 64),
        **launch_options,
    )
    return y, y_scale


def gmm_swiglu_quant_fwd_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x_scale: torch.Tensor,
    group_list: torch.Tensor,
    swiglu_limit: float = 0.0,
    weight_layout: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """(y, y_scale) = mxfp8_quant(silu(clamp(x@W_left_g)) * clamp(x@W_right_g))."""
    _check_gmm_swiglu_quant_inputs(
        x, weight, weight_scale, x_scale, group_list, swiglu_limit, weight_layout
    )
    if weight.dtype in (torch.uint8, torch.int8):
        return _gmm_swiglu_quant_w4a8_impl(
            x, weight, weight_scale, x_scale, group_list, swiglu_limit, weight_layout
        )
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
    weight_layout: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    return gmm_swiglu_quant_fwd_impl(
        x, weight, weight_scale, x_scale, group_list, swiglu_limit, weight_layout
    )


@gmm_swiglu_quant_fwd.register_fake
def _gmm_swiglu_quant_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x_scale: torch.Tensor,
    group_list: torch.Tensor,
    swiglu_limit: float = 0.0,
    weight_layout: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = x.numel() // x.shape[-1]
    if weight.dtype in (torch.uint8, torch.int8):
        inter = weight_scale.shape[1] // 2
    else:
        inter = weight.shape[2] // 2
    blocks = -(-inter // 32)
    return (
        torch.empty((rows, inter), dtype=torch.float8_e4m3fn, device=x.device,
                    memory_format=torch.contiguous_format),
        torch.empty((rows, blocks), dtype=torch.uint8, device=x.device,
                    memory_format=torch.contiguous_format),
    )
