"""GmmSwigluQuant (grouped matmul + SwiGLU + MX quant, forward only) dispatched to one exact provider."""

from typing import Optional

import torch

from ._dispatch import load_impl


def _check_gmm_swiglu_quant(x, weight, weight_scale, x_scale, group_list, swiglu_limit):
    if x.dtype is not torch.float8_e4m3fn or weight.dtype is not torch.float8_e4m3fn:
        raise ValueError("gmm_swiglu_quant supports float8_e4m3fn x/weight only.")
    if x.dim() < 1:
        raise ValueError("gmm_swiglu_quant input must have at least one dimension.")
    hidden_size = x.shape[-1]
    rows = x.numel() // hidden_size if hidden_size else 0
    e = weight.shape[0] if weight.dim() == 3 else 0
    if weight.dim() != 3 or weight.shape[1] != hidden_size or e < 1:
        raise ValueError(
            f"gmm_swiglu_quant weight must be [E, K, N]=[E>=1, {hidden_size}, N], "
            f"got {list(weight.shape)}."
        )
    n = weight.shape[2]
    if n % 2:
        raise ValueError("gmm_swiglu_quant weight N must be even (two SwiGLU halves).")
    k_blocks = (hidden_size + 31) // 32
    if weight_scale.dtype not in (torch.uint8, torch.int8) or weight_scale.dim() != 3 \
            or weight_scale.shape != (e, n, k_blocks):
        raise ValueError(
            f"gmm_swiglu_quant weight_scale must be uint8/int8 e8m0 of shape [{e}, {n}, {k_blocks}] (N-major), "
            f"got {tuple(weight_scale.shape)} {weight_scale.dtype}."
        )
    if x_scale.dtype not in (torch.uint8, torch.int8) or x_scale.dim() != 2 \
            or x_scale.shape != (rows, k_blocks):
        raise ValueError(
            f"gmm_swiglu_quant x_scale must be uint8/int8 e8m0 of shape [{rows}, {k_blocks}], "
            f"got {tuple(x_scale.shape)} {x_scale.dtype}."
        )
    if group_list.dtype != torch.int64 or group_list.numel() != e:
        raise ValueError(
            f"gmm_swiglu_quant group_list must be int64 [{e}] (per-group row cumsum, last == {rows})."
        )
    if not (x.device == weight.device == weight_scale.device == x_scale.device == group_list.device):
        raise ValueError("gmm_swiglu_quant tensors must share device.")
    if swiglu_limit < 0:
        raise ValueError("gmm_swiglu_quant swiglu_limit must be nonnegative.")


def _check_gmm_swiglu_quant_down(
    x, weight, weight_scale, x_scale, group_list, down_weight, down_weight_scale, swiglu_limit
):
    _check_gmm_swiglu_quant(x, weight, weight_scale, x_scale, group_list, swiglu_limit)
    hidden_size = x.shape[-1]
    e = weight.shape[0]
    inter = weight.shape[2] // 2
    i_blocks = (inter + 31) // 32
    if down_weight.dtype is not torch.float8_e4m3fn or down_weight.dim() != 3 \
            or tuple(down_weight.shape) != (e, inter, hidden_size):
        raise ValueError(
            f"gmm_swiglu_quant down_weight must be float8_e4m3fn [{e}, {inter}, {hidden_size}], "
            f"got {list(down_weight.shape)} {down_weight.dtype}."
        )
    if down_weight_scale.dtype not in (torch.uint8, torch.int8) or down_weight_scale.dim() != 3 \
            or tuple(down_weight_scale.shape) != (e, hidden_size, i_blocks):
        raise ValueError(
            f"gmm_swiglu_quant down_weight_scale must be uint8/int8 e8m0 of shape "
            f"[{e}, {hidden_size}, {i_blocks}] (N-major), "
            f"got {tuple(down_weight_scale.shape)} {down_weight_scale.dtype}."
        )
    if down_weight.device != x.device or down_weight_scale.device != x.device:
        raise ValueError("gmm_swiglu_quant down weights must share x device.")


def mxfp8_quantize(values: torch.Tensor):
    """Quantize ``[..., K]`` activations to MXFP8 (OCP scales): e4m3 data + e8m0 scales.

    Reference OCP numerics, target independent: one e8m0 byte per 32 trailing
    elements, K-groups innermost. Companion data-prep helper for
    :func:`gmm_swiglu_quant` (``gmm_swiglu_quant`` consumes pre-quantized
    ``(x, x_scale)``).
    """
    from mojo_opset.kernels.torch.gmm_swiglu_quant import mxfp8_quantize as _reference

    return _reference(values)


def mxfp8_quantize_weight(values: torch.Tensor):
    """MXFP8-quantize a ``[K, N]`` weight with 32-element groups along K.

    Returns ``(data [K, N], scale_bytes [N, ceil(K/32)])`` N-major, the
    orientation ``gmm_swiglu_quant`` consumes. Reference OCP numerics,
    target independent.
    """
    from mojo_opset.kernels.torch.gmm_swiglu_quant import mxfp8_quantize_weight as _reference

    return _reference(values)


def gmm_swiglu_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x_scale: torch.Tensor,
    group_list: torch.Tensor,
    *,
    swiglu_limit: float = 0.0,
    down_weight: Optional[torch.Tensor] = None,
    down_weight_scale: Optional[torch.Tensor] = None,
    return_intermediate: bool = False,
    implementation: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MXFP8 grouped matmul + SwiGLU + output quantization, forward only.

    Follows ops-transformer ``grouped_matmul_swiglu_quant_v2`` (950PR MX
    path) with the ``swiglu_limit`` clamp kept from the glm-5.3 lineage
    (``GlmMoeDsaMLP`` / ``Glm5NextTextMLP``; ``swiglu_limit=0`` disables it,
    glm-5.3-flash uses 10.0):

    ``C = (x . weight) with MXFP8 dequant fused into the dot;``
    ``S = silu(clamp(C[:, :I], max=L)) * clamp(C[:, I:], +-L);``
    ``(y, y_scale) = MX quant of S`` (32-element groups, e8m0 scales,
    OCP algorithm ``e = floor(log2 amax) - 8``, E4M3FN output).

    Inputs: ``x`` ``[M, K]`` float8_e4m3fn; ``weight`` ``[E, K, N]``
    float8_e4m3fn with the two SwiGLU halves along N (first half feeds the
    sigmoid branch, ``I = N/2``); ``x_scale`` ``[M, ceil(K/32)]`` and
    ``weight_scale`` ``[E, N, ceil(K/32)]`` (N-major) uint8/int8-carried
    e8m0 scales (one per 32 K elements); ``group_list`` int64 ``[E]``
    per-group row cumsum with ``last == M`` — rows
    ``[group_list[g-1], group_list[g])`` use ``weight[g]`` (E=1 is dense).

    When ``down_weight`` and ``down_weight_scale`` are omitted, returns
    ``(y [M, I] float8_e4m3fn, y_scale [M, ceil(I/32)] uint8 e8m0)`` ready
    for the next quantized GEMM.

    When ``down_weight [E, I, H]`` and its N-major ``down_weight_scale
    [E, H, ceil(I/32)]`` are supplied, the downstream quantized grouped GMM
    (down projection, ``K=I, N=H`` with H == K of ``x``) is fused into the same
    launch and consumes ``(y, y_scale)`` without a second kernel launch.  The
    default return is then ``out [M, H] bfloat16``.  ``return_intermediate``
    additionally returns the quantized intermediate as
    ``(out, y, y_scale)`` for diagnostics.
    """
    if (down_weight is None) != (down_weight_scale is None):
        raise ValueError("gmm_swiglu_quant down_weight and down_weight_scale must be given together.")
    if down_weight is None:
        if return_intermediate:
            raise ValueError("return_intermediate requires down_weight/down_weight_scale.")
        _check_gmm_swiglu_quant(x, weight, weight_scale, x_scale, group_list, swiglu_limit)
        forward, _ = load_impl("gmm_swiglu_quant", implementation)
        return forward(x, weight, weight_scale, x_scale, group_list, float(swiglu_limit))

    _check_gmm_swiglu_quant_down(
        x, weight, weight_scale, x_scale, group_list, down_weight, down_weight_scale, swiglu_limit
    )
    forward, _ = load_impl("gmm_swiglu_quant_down", implementation)
    out, y, y_scale = forward(
        x, weight, weight_scale, x_scale, group_list,
        down_weight, down_weight_scale, float(swiglu_limit),
    )
    if return_intermediate:
        return out, y, y_scale
    return out
