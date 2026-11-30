"""MoE token unpermute: gather expert outputs and reduce each token's Top-K routes."""

import operator

from typing import Optional
from typing import Sequence

import torch

from ._checks import _require_inference
from ._dispatch import load_impl

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def moe_token_unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: Optional[torch.Tensor] = None,
    *,
    topk: Optional[int] = None,
    index_range: Optional[Sequence[int]] = None,
    padded_mode: bool = False,
    restore_shape: Optional[Sequence[int]] = None,
    implementation: Optional[str] = None,
) -> torch.Tensor:
    """Gather and reduce the routed-expert rows of every MoE token.

    ``permuted_tokens`` is ``[num_rows, hidden_size]`` (the grouped-GEMM
    output), ``sorted_indices`` is an INT32 ``[num_tokens * topk]`` row map
    and ``probs`` is an optional ``[num_tokens, topk]`` routing table with the
    same floating dtype family as ``permuted_tokens``. Returns a contiguous
    ``[num_tokens, hidden_size]`` tensor with ``permuted_tokens``' dtype::

        out[t] = sum_k probs[t, k] * permuted_tokens[sorted_indices[t * topk + k]]

    ``topk`` is derived from ``probs`` when it is present; with
    ``probs=None`` it defaults to 1 (a pure row gather) and may be set
    explicitly to sum an unweighted Top-K, as in
    ``MoeTokenUnpermuteWithEp``. ``index_range=[start, end)`` is the EP valid
    global-row range: ``permuted_tokens`` holds that rank's compact local
    shard, so global row ``i`` maps to local row ``i - start``. Indices
    outside the range contribute zero, ``None`` disables the filter (the base
    operator, where local row ``i`` is global row ``i``), and an empty range
    yields zeros. The reduction is FP32 and rounds once on store, matching the
    AscendC references. Entries whose index is outside ``[0, num_rows)`` or
    whose probability is zero are skipped. ``padded_mode`` and
    ``restore_shape`` are accepted for API parity but only their default
    values are supported, matching the current AscendC contract. Inference
    only; there is no backward.
    """

    _require_inference("moe_token_unpermute", permuted_tokens, sorted_indices, probs)
    if padded_mode:
        raise NotImplementedError("moe_token_unpermute supports only padded_mode=False")
    if restore_shape is not None:
        raise NotImplementedError("moe_token_unpermute supports only restore_shape=None")
    if topk is not None:
        try:
            topk = operator.index(topk)
        except TypeError:
            raise TypeError(f"topk must be an integer, got {type(topk).__name__}") from None
    if index_range is not None:
        if len(index_range) != 2:
            raise ValueError(f"index_range must contain [start, end), got {index_range!r}")
        try:
            range_start, range_end = (operator.index(value) for value in index_range)
        except TypeError:
            raise TypeError("index_range values must be integers") from None
        if range_start < 0 or range_end < range_start:
            raise ValueError(f"index_range must satisfy 0 <= start <= end, got {index_range!r}")
    else:
        range_start, range_end = 0, -1
    if not isinstance(permuted_tokens, torch.Tensor) or not isinstance(sorted_indices, torch.Tensor):
        raise TypeError("permuted_tokens and sorted_indices must be torch.Tensor")
    if permuted_tokens.ndim != 2:
        raise ValueError(f"permuted_tokens must be 2D, got {tuple(permuted_tokens.shape)}")
    if sorted_indices.ndim != 1:
        raise ValueError(f"sorted_indices must be 1D, got {tuple(sorted_indices.shape)}")
    if sorted_indices.dtype != torch.int32:
        raise TypeError(f"sorted_indices must be int32, got {sorted_indices.dtype}")
    if sorted_indices.device != permuted_tokens.device:
        raise ValueError("sorted_indices must be on the permuted_tokens device")
    if permuted_tokens.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"permuted_tokens must be FP16, BF16 or FP32, got {permuted_tokens.dtype}")

    num_rows, hidden_size = permuted_tokens.shape
    if probs is None:
        topk = 1 if topk is None else topk
        if not 1 <= topk <= 512:
            raise ValueError(f"topk must be in [1, 512], got {topk}")
        if sorted_indices.numel() % topk:
            raise ValueError(
                f"sorted_indices length {sorted_indices.numel()} must be divisible by topk({topk})"
            )
        num_tokens = sorted_indices.numel() // topk
    else:
        if not isinstance(probs, torch.Tensor):
            raise TypeError("probs must be a torch.Tensor or None")
        if probs.ndim != 2:
            raise ValueError(f"probs must be 2D, got {tuple(probs.shape)}")
        if probs.device != permuted_tokens.device:
            raise ValueError("probs must be on the permuted_tokens device")
        if probs.dtype not in _SUPPORTED_DTYPES:
            raise TypeError(f"probs must be FP16, BF16 or FP32, got {probs.dtype}")
        num_tokens, prob_topk = probs.shape
        if topk is not None and topk != prob_topk:
            raise ValueError(f"topk({topk}) must equal probs.shape[1]({prob_topk})")
        topk = prob_topk
        if not 1 <= topk <= 512:
            raise ValueError(f"topk must be in [1, 512], got {topk}")
        if sorted_indices.numel() != num_tokens * topk:
            raise ValueError(
                f"sorted_indices length {sorted_indices.numel()} must equal "
                f"num_tokens * topk = {num_tokens * topk}"
            )
    if num_tokens and not num_rows:
        raise ValueError("permuted_tokens must have at least one row when num_tokens > 0")

    forward, _ = load_impl("moe_token_unpermute", implementation)
    return forward(permuted_tokens, sorted_indices, probs, topk, range_start, range_end)
