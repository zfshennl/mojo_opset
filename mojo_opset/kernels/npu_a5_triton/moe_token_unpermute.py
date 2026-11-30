# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted for Ascend NPU by the mojo_opset contributors.
"""MoE token unpermute: gather Top-K rows and reduce them in FP32."""

from typing import Optional

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import get_num_cores
from mojo_opset.kernels._npu_triton_utils import libentry

# Whole-row tile cap. A5 has a 256KB Unified Buffer. The accumulator is FP32,
# so a 4-byte input halves the tile budget (4096 BF16/FP16 elements but 2048
# FP32). A2 scales every cap down for its 192KB buffer.
_MOE_UNPERMUTE_BLOCK_H_A5 = {2: 4096, 4: 2048}
_MOE_UNPERMUTE_MIN_BLOCK_H = 16
_MOE_UNPERMUTE_TASKS_PER_CORE = 2
# Model Top-K is 8-10. Specializing it lets the compiler unroll the row loop
# and overlap the independent index loads; beyond this threshold the code
# size grows without bound, so larger Top-K uses the dynamic loop.
_MOE_UNPERMUTE_STATIC_TOPK = 32


def _next_power_of_two(value: int) -> int:
    return 1 << (value - 1).bit_length()


def _hidden_block(num_tokens: int, hidden_size: int, num_cores: int, max_block: int) -> int:
    """Choose a power-of-two hidden tile that fills the vector cores.

    Large batches use the whole row (one task per token); decode-sized batches
    split the hidden axis so one token still occupies many cores.
    """
    if num_tokens <= 0 or hidden_size <= 0:
        return 1
    wanted_tasks = _MOE_UNPERMUTE_TASKS_PER_CORE * num_cores
    wanted_blocks = max(1, (wanted_tasks + num_tokens - 1) // num_tokens)
    min_blocks_by_width = (hidden_size + _MOE_UNPERMUTE_MIN_BLOCK_H - 1) // _MOE_UNPERMUTE_MIN_BLOCK_H
    wanted_blocks = min(wanted_blocks, min_blocks_by_width)
    block = _next_power_of_two((hidden_size + wanted_blocks - 1) // wanted_blocks)
    return max(_MOE_UNPERMUTE_MIN_BLOCK_H, min(block, max_block))


@libentry()
@triton.jit
def _moe_token_unpermute_kernel(
    permuted_ptr,
    indices_ptr,
    probs_ptr,
    out_ptr,
    permuted_stride_row,
    permuted_stride_h,
    indices_stride,
    probs_stride_t,
    probs_stride_k,
    num_rows,
    range_start,
    range_end,
    num_tokens,
    hidden_size,
    num_h_blocks,
    HAS_PROBS: tl.constexpr,
    HAS_RANGE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    TOPK: tl.constexpr,
):
    """out[t] = sum_k prob[t, k] * permuted[idx[t * topk + k]] in FP32.

    One task reduces one (token, hidden-block) tile. Each program owns a
    contiguous task range, so the per-core load differs by at most one tile
    and a token's hidden blocks stay together (its index/weight row stays hot
    in L2). Out-of-range indices and zero probabilities contribute nothing,
    matching the AscendC reference. ``TOPK`` is a constant here so the row
    loop unrolls and the independent index loads overlap.
    """
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)
    total_tasks = num_tokens * num_h_blocks
    tasks_per_core = (total_tasks + grid_size - 1) // grid_size
    task_start = pid * tasks_per_core
    task_end = tl.minimum(task_start + tasks_per_core, total_tasks)

    cols = tl.arange(0, BLOCK_H)

    for task_id in range(task_start, task_end):
        token_idx = (task_id // num_h_blocks).to(tl.int64)
        block_idx = task_id % num_h_blocks
        offsets = block_idx * BLOCK_H + cols
        col_mask = offsets < hidden_size

        index_base = token_idx * TOPK
        prob_base = token_idx * probs_stride_t
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in tl.static_range(TOPK):
            row = tl.load(indices_ptr + (index_base + k) * indices_stride)
            local_row = row - range_start
            if HAS_PROBS:
                prob = tl.load(probs_ptr + prob_base + k * probs_stride_k).to(tl.float32)
                valid = (local_row >= 0) & (local_row < num_rows) & (prob != 0)
            else:
                prob = 1.0
                valid = (local_row >= 0) & (local_row < num_rows)
            if HAS_RANGE:
                valid = valid & (row < range_end)
            values = tl.load(
                permuted_ptr + local_row.to(tl.int64) * permuted_stride_row + offsets * permuted_stride_h,
                mask=col_mask & valid,
                other=0.0,
            ).to(tl.float32)
            acc += prob * values

        tl.store(
            out_ptr + token_idx * hidden_size + offsets,
            acc.to(out_ptr.dtype.element_ty),
            mask=col_mask,
        )


@libentry()
@triton.jit
def _moe_token_unpermute_dynamic_kernel(
    permuted_ptr,
    indices_ptr,
    probs_ptr,
    out_ptr,
    permuted_stride_row,
    permuted_stride_h,
    indices_stride,
    probs_stride_t,
    probs_stride_k,
    num_rows,
    range_start,
    range_end,
    num_tokens,
    hidden_size,
    topk,
    num_h_blocks,
    HAS_PROBS: tl.constexpr,
    HAS_RANGE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Dynamic-Top-K fallback for the rare K > 32 case."""
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)
    total_tasks = num_tokens * num_h_blocks
    tasks_per_core = (total_tasks + grid_size - 1) // grid_size
    task_start = pid * tasks_per_core
    task_end = tl.minimum(task_start + tasks_per_core, total_tasks)

    cols = tl.arange(0, BLOCK_H)

    for task_id in range(task_start, task_end):
        token_idx = (task_id // num_h_blocks).to(tl.int64)
        block_idx = task_id % num_h_blocks
        offsets = block_idx * BLOCK_H + cols
        col_mask = offsets < hidden_size

        index_base = token_idx * topk
        prob_base = token_idx * probs_stride_t
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in range(0, topk):
            row = tl.load(indices_ptr + (index_base + k) * indices_stride)
            local_row = row - range_start
            if HAS_PROBS:
                prob = tl.load(probs_ptr + prob_base + k * probs_stride_k).to(tl.float32)
                valid = (local_row >= 0) & (local_row < num_rows) & (prob != 0)
            else:
                prob = 1.0
                valid = (local_row >= 0) & (local_row < num_rows)
            if HAS_RANGE:
                valid = valid & (row < range_end)
            values = tl.load(
                permuted_ptr + local_row.to(tl.int64) * permuted_stride_row + offsets * permuted_stride_h,
                mask=col_mask & valid,
                other=0.0,
            ).to(tl.float32)
            acc += prob * values

        tl.store(
            out_ptr + token_idx * hidden_size + offsets,
            acc.to(out_ptr.dtype.element_ty),
            mask=col_mask,
        )


def moe_token_unpermute_impl(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: Optional[torch.Tensor],
    topk: int,
    range_start: int,
    range_end: int,
) -> torch.Tensor:
    num_rows, hidden_size = permuted_tokens.shape
    num_tokens = sorted_indices.numel() // topk
    out = torch.empty(num_tokens, hidden_size, dtype=permuted_tokens.dtype, device=permuted_tokens.device)
    if num_tokens == 0 or hidden_size == 0:
        return out

    num_cores = get_num_cores("vector")
    max_block = _MOE_UNPERMUTE_BLOCK_H_A5[permuted_tokens.element_size()]
    block_h = _hidden_block(num_tokens, hidden_size, num_cores, max_block)
    num_h_blocks = (hidden_size + block_h - 1) // block_h
    grid = (min(num_cores, num_tokens * num_h_blocks),)

    args = (
        permuted_tokens,
        sorted_indices,
        probs,
        out,
        permuted_tokens.stride(0),
        permuted_tokens.stride(1),
        sorted_indices.stride(0),
        0 if probs is None else probs.stride(0),
        0 if probs is None else probs.stride(1),
        num_rows,
        range_start,
        range_end,
        num_tokens,
        hidden_size,
    )
    if topk <= _MOE_UNPERMUTE_STATIC_TOPK:
        _moe_token_unpermute_kernel[grid](
            *args,
            num_h_blocks,
            HAS_PROBS=probs is not None,
            HAS_RANGE=range_end >= 0,
            BLOCK_H=block_h,
            TOPK=topk,
        )
    else:
        _moe_token_unpermute_dynamic_kernel[grid](
            *args,
            topk,
            num_h_blocks,
            HAS_PROBS=probs is not None,
            HAS_RANGE=range_end >= 0,
            BLOCK_H=block_h,
        )
    return out


@torch.library.custom_op("mojo_npu_triton_a5::moe_token_unpermute_fwd", mutates_args=())
def moe_token_unpermute_fwd(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: Optional[torch.Tensor],
    topk: int,
    range_start: int,
    range_end: int,
) -> torch.Tensor:
    return moe_token_unpermute_impl(permuted_tokens, sorted_indices, probs, topk, range_start, range_end)


@moe_token_unpermute_fwd.register_fake
def _moe_token_unpermute_fwd_fake(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: Optional[torch.Tensor],
    topk: int,
    range_start: int,
    range_end: int,
) -> torch.Tensor:
    return torch.empty(
        sorted_indices.numel() // topk,
        permuted_tokens.shape[1],
        dtype=permuted_tokens.dtype,
        device=permuted_tokens.device,
    )
