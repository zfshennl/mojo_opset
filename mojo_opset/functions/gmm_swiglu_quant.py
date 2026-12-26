"""GmmSwigluQuant (grouped matmul + SwiGLU + MX quant, forward only) dispatched to one exact provider."""

import torch

from mojo_opset.kernels._gmm_w4a8 import infer_w4a8_layout
from mojo_opset.kernels._gmm_w4a8 import normalize_gmm_scale

from ._dispatch import load_impl


def _check_gmm_swiglu_quant(
    x, weight, weight_scale, x_scale, group_list, swiglu_limit, weight_layout="auto"
):
    if x.dtype is not torch.float8_e4m3fn:
        raise ValueError("gmm_swiglu_quant supports float8_e4m3fn x only.")
    if x.dim() < 1:
        raise ValueError("gmm_swiglu_quant input must have at least one dimension.")
    hidden_size = x.shape[-1]
    rows = x.numel() // hidden_size if hidden_size else 0
    if weight.dtype is torch.float8_e4m3fn:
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
    elif weight.dtype in (torch.uint8, torch.int8):
        # W4A8: packed E2M1 weight + E8M0 scales, matching URMA GMM1.
        if hidden_size % 64:
            raise ValueError(
                f"gmm_swiglu_quant W4A8 requires K divisible by 64, got K={hidden_size}."
            )
        if weight.dim() not in (3, 5) or weight.shape[0] < 1:
            raise ValueError(
                f"gmm_swiglu_quant W4A8 weight must be 3D packed or 5D Weight4BitnZ with E>=1, "
                f"got {tuple(weight.shape)}."
            )
        e = weight.shape[0]
        k_blocks = hidden_size // 32
        if weight_scale.dim() not in (3, 4) or weight_scale.shape[0] != e:
            raise ValueError(
                f"gmm_swiglu_quant weight_scale must be [E, N, K/32] or [E, N, K/64, 2] "
                f"with E={e}, got {tuple(weight_scale.shape)}."
            )
        n = weight_scale.shape[1]
        normalize_gmm_scale(weight_scale, prefix=(e, n), k_blocks=k_blocks, name="weight_scale")
        normalize_gmm_scale(x_scale, prefix=(rows,), k_blocks=k_blocks, name="x_scale")
        infer_w4a8_layout(weight, e=e, n=n, k=hidden_size, requested=weight_layout)
    else:
        raise ValueError(
            "gmm_swiglu_quant supports float8_e4m3fn x and float8_e4m3fn or "
            "packed uint8/int8 E2M1 weight."
        )
    if group_list.dtype != torch.int64 or group_list.numel() != e:
        raise ValueError(
            f"gmm_swiglu_quant group_list must be int64 [{e}] (per-group row cumsum, last == {rows})."
        )
    if not (x.device == weight.device == weight_scale.device == x_scale.device == group_list.device):
        raise ValueError("gmm_swiglu_quant tensors must share device.")
    if swiglu_limit < 0:
        raise ValueError("gmm_swiglu_quant swiglu_limit must be nonnegative.")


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
    implementation: str | None = None,
    weight_layout: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Grouped matmul + SwiGLU + output quantization, forward only.

    Supports two weight regimes under the same public function:

    * **MXFP8 / W8A8** (ops-transformer ``grouped_matmul_swiglu_quant_v2``):
      ``weight`` ``[E, K, N]`` float8_e4m3fn, ``weight_scale``
      ``[E, N, ceil(K/32)]``.
    * **W4A8** (``mega_moe_urma`` A8W4 GMM1 semantics): ``weight`` is packed
      E2M1 in uint8/int8, low nibble first.  The default URMA/DeepEP raw
      layout is ``weight`` ``[E, N, K/2]`` with ``weight_scale``
      ``[E, N, K/32]`` or ``[E, N, K/64, 2]``; K-major packed variants
      ``[E, K/2, N]`` and ``[E, K, N/2]`` are also accepted (use
      ``weight_layout="nk"|"kn"|"k_n"`` to disambiguate).  CATLASS
      ``Weight4BitnZ`` byte storage is accepted as
      ``weight`` ``[E, K/32, N/16, 16, 16]`` with ``weight_layout="nz"``
      (auto-detected for 5D weights; requires N divisible by 32).  URMA
      GMM1's Fixpipe BF16 rounding (``PER_TENSOR *64``), clamp (``None ->
      FLT_MAX``; ``swiglu_limit=0`` here maps to that), separate-sigmoid
      SwiGLU, BF16-exponent MX scale, and BF16 multiply before E4M3 quant are
      reproduced exactly.

    Common contract: ``x`` ``[M, K]`` float8_e4m3fn; ``x_scale``
    ``[M, K/32]`` (W4A8 also accepts ``[M, K/64, 2]``) e8m0 bytes;
    ``group_list`` int64 ``[E]`` per-group row cumsum (``last == M``); rows
    ``[group_list[g-1], group_list[g])`` use expert ``g`` (E=1 is dense).  N is
    the fused gate/up width (first half is the sigmoid branch, second half the
    linear branch), and the function returns ``(y [M, N/2] float8_e4m3fn,
    y_scale [M, ceil((N/2)/32)] uint8 e8m0)``.
    """
    _check_gmm_swiglu_quant(
        x, weight, weight_scale, x_scale, group_list, swiglu_limit, weight_layout
    )
    forward, _ = load_impl("gmm_swiglu_quant", implementation)
    return forward(
        x, weight, weight_scale, x_scale, group_list, float(swiglu_limit), weight_layout
    )
