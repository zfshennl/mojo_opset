# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted for Ascend NPU by the mojo_opset contributors.
"""Fused post-wkv Engram gate for A5: RMS/dot gate plus residual injection.

Ported from vLLM-ascend ``vllm_ascend/ops/triton/engram_gate.py`` (native
A5 checkpoints) and ``engram_gate_a3.py`` (QuaRot-rotated checkpoints).
The block32 inverse rotation stays a separate FP32 MatMul, as in vLLM; the
kernel fuses the remaining RMS statistics, the qk dot gate and the residual
value injection, keeping the unfused FP32 operation order (the residual FMA
is not contracted).
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import get_num_cores
from mojo_opset.kernels._npu_triton_utils import libentry

# A5 has a 256KB Unified Buffer (248KB usable after the driver's cut).
# Calibrated on 950PR with the multibuffer pipeline enabled: BF16/FP16
# inputs keep the vLLM whole-row tile of 8192 elements (4 live tiles cost
# 128KB), while FP32 inputs need the 4096 tile (8192 aborts compilation
# with "ub overflow, requires 262240 bits"). The QuaRot path's FP32
# inverse-rotated tile fits the 2-byte budget: the mixed BF16 hidden +
# FP32 original case compiles and runs at 8192. One (token, branch) row
# reduction per task matches vLLM's grid=(tokens, branches) mapping.
_ENGRAM_GATE_BLOCK = {2: 8192, 4: 4096}


def _inverse_rotation(hidden: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """Restore the checkpoint's original basis for the gate statistics."""
    return (hidden.float().unflatten(-1, (-1, rotation.shape[0])) @ rotation.float().T).flatten(-2)


@libentry()
@triton.jit
def _engram_gate_kernel(
    hidden_ptr,
    original_ptr,
    kv_ptr,
    q_ptr,
    k_ptr,
    mask_ptr,
    out_ptr,
    hidden_stride_t,
    hidden_stride_h,
    original_stride_t,
    original_stride_h,
    kv_stride_t,
    q_stride_h,
    q_stride_d,
    k_stride_h,
    k_stride_d,
    mask_stride,
    num_tasks,
    EPS: tl.constexpr,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """out[t, m, d] = hidden[t, m, d] + gate[t, m] * value[t, d].

    Task ``task_id = t * HC + m`` owns one row reduction. Phase one
    accumulates the FP32 gate statistics over row chunks (a single chunk
    whenever BLOCK covers the row); phase two re-reads the residual row and
    writes the gated value injection.
    """
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)
    tasks_per_core = (num_tasks + grid_size - 1) // grid_size
    task_start = pid * tasks_per_core
    task_end = tl.minimum(task_start + tasks_per_core, num_tasks)

    cols = tl.arange(0, BLOCK)

    for task_id in range(task_start, task_end):
        token = (task_id // HC).to(tl.int64)
        branch = task_id % HC

        # Phase one: RMS statistics and the qk dot product in FP32.
        squares_h = tl.zeros((BLOCK,), tl.float32)
        squares_k = tl.zeros((BLOCK,), tl.float32)
        products = tl.zeros((BLOCK,), tl.float32)
        for offset in range(0, DIM, BLOCK):
            col = offset + cols
            valid = col < DIM
            gate_hidden = tl.load(
                original_ptr + token * original_stride_t + branch * original_stride_h + col,
                valid,
                0,
            ).to(tl.float32)
            key = tl.load(kv_ptr + token * kv_stride_t + branch * DIM + col, valid, 0).to(tl.float32)
            qw = tl.load(q_ptr + branch * q_stride_h + col * q_stride_d, valid, 0).to(tl.float32)
            kw = tl.load(k_ptr + branch * k_stride_h + col * k_stride_d, valid, 0).to(tl.float32)
            # Match the unfused FP32 operation order; do not contract the residual FMA.
            squares_h += gate_hidden * gate_hidden
            squares_k += key * key
            products += (gate_hidden * (qw * kw)) * key
        rstd = tl.rsqrt(tl.sum(squares_h, 0) / DIM + EPS)
        rstd *= tl.rsqrt(tl.sum(squares_k, 0) / DIM + EPS)
        dot = tl.sum(products, 0) * rstd * (DIM**-0.5)
        magnitude = tl.sqrt(tl.maximum(tl.abs(dot), 1e-6))
        negative = (dot.to(tl.int32, bitcast=True) & -2147483648) != 0
        gate = tl.sigmoid(tl.where(negative, -magnitude, magnitude))
        gate = tl.where(tl.load(mask_ptr + token * mask_stride) != 0, gate, 0.0)

        # Phase two: inject the gated value into the residual stream.
        for offset in range(0, DIM, BLOCK):
            col = offset + cols
            valid = col < DIM
            residual = tl.load(
                hidden_ptr + token * hidden_stride_t + branch * hidden_stride_h + col,
                valid,
                0,
            ).to(tl.float32)
            value = tl.load(kv_ptr + token * kv_stride_t + HC * DIM + col, valid, 0).to(tl.float32)
            tl.store(out_ptr + (token * HC + branch) * DIM + col, residual + gate * value, valid)


def fused_engram_gate_impl(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    token_mask: torch.Tensor,
    eps: float,
    rotation: Optional[torch.Tensor],
) -> torch.Tensor:
    num_tokens, hc_mult, hidden_size = hidden.shape
    # The kernel indexes hidden/key/value channels with unit stride; q/k
    # carry full strides. Strided token rows stay supported, as in vLLM.
    if hidden.stride(-1) != 1 or kv.stride(-1) != 1:
        raise ValueError("fused_engram_gate requires unit-stride hidden and kv channels")
    original = _inverse_rotation(hidden, rotation) if rotation is not None else hidden

    out = torch.empty(num_tokens, hc_mult, hidden_size, dtype=hidden.dtype, device=hidden.device)
    num_tasks = num_tokens * hc_mult
    if num_tasks == 0:
        return out

    grid = (min(get_num_cores("vector"), num_tasks),)
    _engram_gate_kernel[grid](
        hidden,
        original,
        kv,
        q_weight,
        k_weight,
        token_mask,
        out,
        hidden.stride(0),
        hidden.stride(1),
        original.stride(0),
        original.stride(1),
        kv.stride(0),
        q_weight.stride(0),
        q_weight.stride(1),
        k_weight.stride(0),
        k_weight.stride(1),
        token_mask.stride(0),
        num_tasks,
        EPS=eps,
        DIM=hidden_size,
        HC=hc_mult,
        BLOCK=min(_ENGRAM_GATE_BLOCK[hidden.element_size()], triton.next_power_of_2(hidden_size)),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@torch.library.custom_op("mojo_npu_triton_a5::fused_engram_gate_fwd", mutates_args=())
def fused_engram_gate_fwd(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    token_mask: torch.Tensor,
    eps: float,
    rotation: Optional[torch.Tensor],
) -> torch.Tensor:
    return fused_engram_gate_impl(hidden, kv, q_weight, k_weight, token_mask, eps, rotation)


@fused_engram_gate_fwd.register_fake
def _fused_engram_gate_fwd_fake(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    token_mask: torch.Tensor,
    eps: float,
    rotation: Optional[torch.Tensor],
) -> torch.Tensor:
    del kv, q_weight, k_weight, token_mask, eps, rotation
    return torch.empty(hidden.shape, dtype=hidden.dtype, device=hidden.device)
