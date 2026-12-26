"""Reference GmmSwigluQuant forward (MXFP8 in/out) used by accuracy checks and dispatch fallbacks."""

import torch
import torch.nn.functional as F

from mojo_opset.kernels._gmm_w4a8 import infer_w4a8_layout
from mojo_opset.kernels._gmm_w4a8 import normalize_gmm_scale
from mojo_opset.kernels._gmm_w4a8 import normalize_w4a8_weight

# E4M3FN: 3 mantissa bits, maximum finite value 448, emax = 8.
_E4M3_EMAX = 8
_E4M3_MAX = 448.0
_MX_GROUP = 32
_FP32_MAX = 3.4028234663852886e38
_BF16_MIN_NORMAL = 2.0 ** -126
# Packed E2M1 nibble -> exact FP32 value (code 8 is -0.0).
_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def e8m0_to_scale(scale_bytes: torch.Tensor) -> torch.Tensor:
    """Decode e8m0 scale bytes (uint8/int8 carrier) to 2^(byte - 127)."""
    return torch.pow(2.0, scale_bytes.to(torch.float32) - 127.0)


def mxfp8_quantize(values: torch.Tensor):
    """Quantize ``[..., K]`` to MXFP8 (OCP scales): e4m3 data + e8m0 scales.

    V3 numerics: values are rint-rounded (RNE) to BF16 first and the group
    amax / element quantization run on that BF16 view; elements are then
    quantized by one RTNE cast straight onto the fp8 grid (the reference
    ``cast_E4M3FN,rint``), with an explicit +-448 clamp providing the
    satfinite half of the OCP no-carry contract.

    Returns ``(data, scale_bytes)`` where data keeps the input shape and
    scale_bytes is ``[..., ceil(K / 32)]``: one e8m0 byte per 32 trailing
    elements, K-groups innermost (axis order mirrors the data tensor).
    """
    shape = values.shape
    k = shape[-1]
    v2 = values.to(torch.bfloat16).to(torch.float32).reshape(-1, k)
    blocks = -(-k // 32)
    pad = blocks * _MX_GROUP - v2.shape[1]
    if pad:
        v2 = F.pad(v2, (0, pad))
    blocks_t = v2.reshape(-1, blocks, _MX_GROUP)
    amax = blocks_t.abs().amax(dim=-1)
    e = torch.where(amax > 0, torch.floor(torch.log2(amax)) - _E4M3_EMAX, torch.full_like(amax, -127.0))
    e = e.clamp_(min=-127.0)  # e8m0 encoding floor; keeps the byte cast in range
    q = (blocks_t * torch.exp2(-e)[..., None]).clamp_(-_E4M3_MAX, _E4M3_MAX)
    # Explicit block width: q.reshape(q.shape[0], -1) is ambiguous for empty inputs.
    data = q.reshape(q.shape[0], blocks * _MX_GROUP)[:, :k].to(torch.float8_e4m3fn).reshape(shape)
    scales = (e + 127.0).to(torch.uint8).reshape(*shape[:-1], blocks)
    return data, scales


def mxfp8_quantize_weight(values: torch.Tensor):
    """MXFP8-quantize a ``[K, N]`` weight with 32-element groups along K.

    Returns ``(data [K, N], scale_bytes [N, ceil(K/32)])``: N-major — each
    column's K-group scales are contiguous, the orientation tl.dot_scaled's
    ``[N, K // 32]`` rhs_scale tiles consume directly (zero transposes).
    """
    data, scales = mxfp8_quantize(values.t())
    return data.t().contiguous(), scales.contiguous()


def _unpack_e2m1_weight(weight_u8: torch.Tensor, layout: str) -> torch.Tensor:
    """Unpack packed E2M1 nibbles to ``[N, K]`` FP32 values (low nibble first)."""
    lut = _E2M1_LUT.to(device=weight_u8.device)
    low = lut[(weight_u8 & 0x0F).to(torch.long)]
    high = lut[(weight_u8 >> 4).to(torch.long)]
    if layout == "nk":  # [N, K/2]
        n, packed_k = weight_u8.shape
        values = torch.stack((low, high), dim=-1).reshape(n, packed_k * 2)
    elif layout == "kn":  # [K/2, N]
        packed_k, n = weight_u8.shape
        values = torch.stack((low, high), dim=1).reshape(packed_k * 2, n).t()
    elif layout == "k_n":  # [K, N/2]
        k, packed_n = weight_u8.shape
        values = torch.stack((low, high), dim=-1).reshape(k, packed_n * 2).t()
    elif layout == "nz":  # Weight4BitnZ [K/32, N/16, 16, 16]
        k_blk, n_blk = weight_u8.shape[0], weight_u8.shape[1]
        values = torch.stack((low, high), dim=-1).reshape(k_blk, n_blk, 16, 32)
        values = values.permute(0, 3, 1, 2).reshape(k_blk * 32, n_blk * 16).t()
    else:  # pragma: no cover - validated before dispatch
        raise ValueError(f"unsupported W4A8 layout {layout!r}")
    return values.to(torch.float32)


def _mxfp8_quantize_urma(values: torch.Tensor):
    """URMA ``MxQuant`` epilogue: BF16 view, exponent-scale, BF16 product, E4M3.

    Mirrors ``mega_moe_common/epilogue/quant/mxfp8_quant.hpp``:
      * group max comes from the BF16 exponent field (zero/subnormal BF16
        exponent 0 produces scale code 0 and a zero reciprocal);
      * e8m0 code = max(maxExpBits - 8, 0), nonfinite group -> 255;
      * reciprocal is the exact BF16 power of two 2^(127 - code);
      * the BF16 input is multiplied by the BF16 reciprocal, cast through
        FP32, then RTNE/SAT cast to E4M3FN.
    """
    shape = values.shape
    k = shape[-1]
    blocks = -(-k // _MX_GROUP)
    v = values.to(torch.bfloat16).to(torch.float32).reshape(-1, k)
    pad = blocks * _MX_GROUP - k
    if pad:
        v = F.pad(v, (0, pad))
    groups = v.reshape(-1, blocks, _MX_GROUP)
    bad = (~torch.isfinite(groups)).any(dim=-1)
    amax = groups.abs().amax(dim=-1)
    # BF16 exponent field is zero for exact zero and for BF16 subnormals.
    small = (amax < _BF16_MIN_NORMAL) & ~bad
    safe_amax = torch.where(small | bad | ~torch.isfinite(amax), torch.ones_like(amax), amax)
    exp_field = torch.floor(torch.log2(safe_amax)) + 127.0
    scale_code = (exp_field - float(_E4M3_EMAX)).clamp(min=0.0)
    scale_code = torch.where(small, torch.zeros_like(scale_code), scale_code)
    scale_code = torch.where(bad, torch.full_like(scale_code, 255.0), scale_code)
    reciprocal = torch.where(small, torch.zeros_like(scale_code), torch.exp2(127.0 - scale_code))
    reciprocal = torch.where(bad, torch.full_like(reciprocal, float("nan")), reciprocal)
    # BF16 multiply (reciprocal is an exact BF16 power of two for finite
    # groups); round the product to BF16 before the FP8 RTNE/SAT cast.
    reciprocal_bf16 = reciprocal.to(torch.bfloat16)
    scaled = (groups * reciprocal_bf16.to(torch.float32)[..., None]).to(torch.bfloat16).to(torch.float32)
    q = scaled.clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)
    if bad.any():
        q_u8 = q.view(torch.uint8).clone()
        q_u8[bad] = 0x7F
        q = q_u8.view(torch.float8_e4m3fn)
    data = q.reshape(-1, blocks * _MX_GROUP)[:, :k].reshape(shape)
    scales = scale_code.to(torch.uint8).reshape(*shape[:-1], blocks)
    return data, scales


def _w4a8_gmm_swiglu_quant_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x_scale: torch.Tensor,
    group_list: torch.Tensor,
    swiglu_limit: float,
    weight_layout: str,
):
    k = x.shape[-1]
    rows = x.numel() // k if k else 0
    e = weight.shape[0]
    k_blocks = k // 32
    if weight_scale.dim() not in (3, 4) or weight_scale.shape[0] != e:
        raise ValueError(
            f"gmm_swiglu_quant weight_scale must be [E, N, K/32] or [E, N, K/64, 2], "
            f"got {tuple(weight_scale.shape)}."
        )
    # Weight scale is N-major: [E, N, K/32] after pair flattening.
    n = weight_scale.shape[1]
    ws_u8, _ = normalize_gmm_scale(weight_scale, prefix=(e, n), k_blocks=k_blocks, name="weight_scale")
    layout, _ = infer_w4a8_layout(weight, e=e, n=n, k=k, requested=weight_layout)
    weight_u8 = normalize_w4a8_weight(weight, layout=layout)
    xs_u8, _ = normalize_gmm_scale(x_scale, prefix=(rows,), k_blocks=k_blocks, name="x_scale")
    inter = n // 2
    out_blocks = -(-inter // _MX_GROUP)
    if rows == 0:
        return (
            x.new_empty((0, inter), dtype=torch.float8_e4m3fn),
            x.new_zeros((0, out_blocks), dtype=torch.uint8),
        )

    ends = group_list.cpu().tolist()
    x2 = x.reshape(rows, k).to(torch.float32)
    xs = e8m0_to_scale(xs_u8).repeat_interleave(_MX_GROUP, dim=1)[:, :k]
    x_deq = x2 * xs
    ws_all = e8m0_to_scale(ws_u8)
    y_out = x.new_zeros((rows, inter), dtype=torch.uint8).view(torch.float8_e4m3fn)
    ys_out = x.new_zeros((rows, out_blocks), dtype=torch.uint8)

    limit = float(swiglu_limit) if swiglu_limit > 0 else _FP32_MAX
    start = 0
    for g in range(e):
        end = int(ends[g])
        if end > start:
            w_g = _unpack_e2m1_weight(weight_u8[g], layout)  # [N, K]
            ws_g = ws_all[g].repeat_interleave(_MX_GROUP, dim=1)[:, :k]  # [N, K]
            w_deq = w_g * ws_g  # [N, K]
            # URMA GMM1 Fixpipe writes BF16 (PER_TENSOR *64 restoration) before
            # the AIV SwiGLU + MX quant epilogue.
            c = (x_deq[start:end] @ w_deq.t()).to(torch.bfloat16).to(torch.float32)
            gate, lin = c[:, :inter], c[:, inter:]
            gate = gate.clamp(max=limit)
            lin = lin.clamp(min=-limit, max=limit)
            # URMA UrmaActivation has SeparateSwiGluSigmoid=true:
            # sigmoid = 1 / (1 + exp(-gate)); silu = gate * sigmoid; out = silu * up.
            sigmoid = 1.0 / (1.0 + torch.exp(-gate))
            s = (gate * sigmoid) * lin
            y_g, ys_g = _mxfp8_quantize_urma(s)
            y_out[start:end].copy_(y_g)
            ys_out[start:end].copy_(ys_g)
        start = end
    return y_out, ys_out


def gmm_swiglu_quant_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x_scale: torch.Tensor,
    group_list: torch.Tensor,
    swiglu_limit: float = 0.0,
    weight_layout: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Grouped matmul + SwiGLU + MX quant with FP32 math.

    The FP8 path follows ops-transformer ``grouped_matmul_swiglu_quant_v2``:
    C = (x * x_scale) @ (w_g * w_scale_g) with the per-32-K scales expanded
    before the reduction; S = silu(clamp(C[:, :I], max=L)) *
    clamp(C[:, I:], +-L); (y, y_scale) = MXFP8 quant of S. Rows
    [group_list[g-1], group_list[g]) of x use weight[g].

    Packed E2M1/uint8 weights select the W4A8 path whose GMM1 BF16 rounding,
    clamp and SwiGLU/MX quant follow ``mega_moe_urma``.
    """
    if weight.dtype in (torch.uint8, torch.int8):
        return _w4a8_gmm_swiglu_quant_fwd(
            x, weight, weight_scale, x_scale, group_list, float(swiglu_limit), weight_layout
        )
    k = x.shape[-1]
    rows = x.numel() // k
    e = weight.shape[0]
    n = weight.shape[-1]
    inter = n // 2
    k_blocks = -(-k // 32)
    ends = group_list.cpu().tolist()  # [E] per-group row cumsum

    x2 = x.reshape(rows, k).to(torch.float32)
    # x_scale [rows, kb] (row-major); weight_scale [E, N, kb] (N-major).
    xs = e8m0_to_scale(x_scale.reshape(rows, k_blocks))
    ws_all = e8m0_to_scale(weight_scale.reshape(e, n, k_blocks))
    ys, y_scales = [], []
    start = 0
    for g in range(e):
        end = int(ends[g])
        if end > start:  # empty experts contribute no rows
            w2 = weight[g].reshape(k, n).to(torch.float32)
            ws = ws_all[g].t()
            c = (x2[start:end] * xs[start:end].repeat_interleave(_MX_GROUP, dim=1)[:, :k]) @ (
                w2 * ws.repeat_interleave(_MX_GROUP, dim=0)[:k, :]
            )
            act, lin = c[:, :inter], c[:, inter:]
            if swiglu_limit > 0:
                act = act.clamp(max=swiglu_limit)
                lin = lin.clamp(min=-swiglu_limit, max=swiglu_limit)
            y_g, ys_g = mxfp8_quantize(F.silu(act) * lin)
            ys.append(y_g)
            y_scales.append(ys_g)
        start = end
    if not ys:  # all groups empty
        return (x.new_empty((0, inter), dtype=torch.float8_e4m3fn),
                x.new_zeros((0, -(-inter // 32)), dtype=torch.uint8))
    return torch.cat(ys, dim=0), torch.cat(y_scales, dim=0)
