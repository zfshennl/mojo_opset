"""FP32 reference math for MoE token unpermute."""

import torch


def moe_token_unpermute_fwd(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor | None,
    topk: int,
    range_start: int,
    range_end: int,
) -> torch.Tensor:
    num_rows, hidden_size = permuted_tokens.shape
    num_tokens = sorted_indices.numel() // topk
    out = torch.empty(num_tokens, hidden_size, dtype=permuted_tokens.dtype, device=permuted_tokens.device)
    if num_tokens == 0 or hidden_size == 0:
        return out

    indices = sorted_indices.to(torch.int64)
    local_indices = indices - range_start
    valid = (local_indices >= 0) & (local_indices < num_rows)
    if range_end >= 0:
        valid &= indices < range_end
    safe_indices = local_indices.clamp_(0, num_rows - 1)
    gathered = permuted_tokens.index_select(0, safe_indices).float()
    if probs is not None:
        weights = probs.reshape(-1).float()
        gathered.mul_(weights[:, None])
        valid &= weights != 0
    # Select rather than multiply by the mask: a zero weight must also skip a
    # non-finite row instead of turning 0 * NaN/Inf into NaN.
    gathered = torch.where(valid[:, None], gathered, torch.zeros_like(gathered))
    return gathered.view(num_tokens, topk, hidden_size).sum(dim=1).to(permuted_tokens.dtype)
