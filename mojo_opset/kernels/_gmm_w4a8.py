"""Shared validation/layout helpers for the W4A8 gmm_swiglu_quant path."""

from __future__ import annotations

import torch

# Packed E2M1 weight layouts accepted by the public operator:
#   nk:  [E, N, K/2]                  URMA / DeepEP raw layout, nibbles packed along K
#   kn:  [E, K/2, N]                  K-major layout, nibbles packed along K
#   k_n: [E, K, N/2]                  K-major layout, nibbles packed along N
#   nz:  [E, K/32, N/16, 16, 16]      CATLASS Weight4BitnZ byte storage
W4A8_LAYOUT_CODES = {"nk": 0, "kn": 1, "k_n": 2, "nz": 3}
_W4A8_LAYOUT_ALIASES = {
    "auto": "auto",
    None: "auto",
    "nk": "nk",
    "urma": "nk",
    "n_major": "nk",
    "kn": "kn",
    "k_major": "kn",
    "k_n": "k_n",
    "kn_n_packed": "k_n",
    "n_packed": "k_n",
    "nz": "nz",
    "weight4bitnz": "nz",
    "nz5d": "nz",
}


def is_e8m0_carrier(dtype: torch.dtype) -> bool:
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    return dtype in (torch.uint8, torch.int8) or (e8m0 is not None and dtype == e8m0)


def normalize_gmm_scale(scale, *, prefix, k_blocks: int, name: str):
    """Return ``(uint8_scale, normalized_shape)`` without numeric conversion.

    Accepted storage shapes mirror the two formats used in this repository:
    a flat ``[*prefix, K/32]`` uint8/int8 view, or the URMA E8M0 pair view
    ``[*prefix, K/64, 2]``.
    """
    if not isinstance(scale, torch.Tensor):
        raise ValueError(f"gmm_swiglu_quant {name} must be a torch.Tensor.")
    if not is_e8m0_carrier(scale.dtype):
        raise ValueError(
            f"gmm_swiglu_quant {name} must be uint8/int8 E8M0 bytes, got {scale.dtype}."
        )
    if k_blocks % 2:
        raise ValueError(
            f"gmm_swiglu_quant {name} requires K divisible by 64 for E8M0 pairs, "
            f"got K/32={k_blocks}."
        )
    flat_shape = (*prefix, k_blocks)
    pair_shape = (*prefix, k_blocks // 2, 2)
    if tuple(scale.shape) == flat_shape:
        out = scale
    elif tuple(scale.shape) == pair_shape:
        out = scale.reshape(flat_shape)
    else:
        raise ValueError(
            f"gmm_swiglu_quant {name} must have shape {flat_shape} or {pair_shape}, "
            f"got {tuple(scale.shape)}."
        )
    return out.contiguous().view(torch.uint8), flat_shape


def infer_w4a8_layout(weight, *, e: int, n: int, k: int, requested: str | None = "auto") -> tuple[str, int]:
    """Resolve the packed E2M1 weight layout from its shape and the scale N axis."""
    if not isinstance(weight, torch.Tensor):
        raise ValueError("gmm_swiglu_quant weight must be a torch.Tensor.")
    if weight.dim() not in (3, 5) or weight.shape[0] != e:
        raise ValueError(
            f"gmm_swiglu_quant W4A8 weight must be 3D packed or 5D Weight4BitnZ with E={e}, "
            f"got {tuple(weight.shape)}."
        )
    if k % 64:
        raise ValueError(
            f"gmm_swiglu_quant W4A8 K must be a multiple of 64 (URMA MX scale groups), got K={k}."
        )
    if n % 2:
        raise ValueError("gmm_swiglu_quant weight N must be even (two SwiGLU halves).")
    key = requested if requested is not None else "auto"
    if key not in _W4A8_LAYOUT_ALIASES:
        raise ValueError(
            f"gmm_swiglu_quant unsupported weight_layout {requested!r}; "
            "expected 'auto', 'nk', 'kn', 'k_n', or 'nz'."
        )
    layout = _W4A8_LAYOUT_ALIASES[key]
    shape = tuple(weight.shape)
    expected = {
        "nk": (e, n, k // 2),
        "kn": (e, k // 2, n),
        "k_n": (e, k, n // 2),
        "nz": (e, k // 32, n // 16, 16, 16),
    }
    if layout == "nz":
        if n % 32:
            raise ValueError(
                "gmm_swiglu_quant W4A8 Weight4BitnZ layout requires N divisible by 32 "
                f"(both 16-column SwiGLU halves aligned), got N={n}."
            )
        if shape != expected["nz"]:
            raise ValueError(
                f"gmm_swiglu_quant W4A8 weight_layout='nz' expects shape "
                f"{expected['nz']}, got {shape}."
            )
        return layout, W4A8_LAYOUT_CODES[layout]
    if layout != "auto":
        if weight.dim() != 3 or shape != expected[layout]:
            raise ValueError(
                f"gmm_swiglu_quant W4A8 weight_layout={layout!r} expects shape "
                f"{expected[layout]}, got {shape}."
            )
        return layout, W4A8_LAYOUT_CODES[layout]
    if weight.dim() == 5:
        if shape != expected["nz"]:
            raise ValueError(
                f"gmm_swiglu_quant W4A8 5D weight shape {shape} does not match Weight4BitnZ "
                f"{expected['nz']} for E={e}, N={n}, K={k}."
            )
        if n % 32:
            raise ValueError(
                "gmm_swiglu_quant W4A8 Weight4BitnZ layout requires N divisible by 32, "
                f"got N={n}."
            )
        return "nz", W4A8_LAYOUT_CODES["nz"]
    candidates = [name for name in ("nk", "kn", "k_n") if shape == expected[name]]
    if not candidates:
        raise ValueError(
            f"gmm_swiglu_quant W4A8 weight shape {shape} does not match any packed layout "
            f"for E={e}, N={n}, K={k}: nk={expected['nk']}, kn={expected['kn']}, "
            f"k_n={expected['k_n']}, nz={expected['nz']}."
        )
    # Prefer the URMA/DeepEP raw layout when a packed shape is syntactically
    # ambiguous (for example N == K/2 between nk and kn).  Callers can always
    # disambiguate explicitly with weight_layout=.
    layout = candidates[0]
    return layout, W4A8_LAYOUT_CODES[layout]


def normalize_w4a8_weight(weight, *, layout: str):
    if weight.dtype not in (torch.uint8, torch.int8):
        raise ValueError(
            f"gmm_swiglu_quant W4A8 weight must be packed uint8/int8 E2M1, got {weight.dtype}."
        )
    out = weight.contiguous()
    if out.dtype is torch.int8:
        out = out.view(torch.uint8)
    return out
