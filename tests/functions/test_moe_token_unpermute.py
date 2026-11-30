# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Case matrix adapted for Ascend NPU by the mojo_opset contributors.
import pytest
import torch

from mojo_opset import functions
from mojo_opset import preload
from tests._checks import assert_close
from tests._compile import compile_fullgraph

# Shapes from the AscendC MoeTokenUnpermute ST/UT suite and the routed-MoE
# models this operator serves:
#   * Qwen3.8-Flash-Next / Qwen4Exp: hidden 2048, 512 experts, Top-10;
#   * Qwen3.5-MoE: hidden 2048, 256 experts, Top-8;
#   * Qwen3-30B-A3B: hidden 2048, 128 experts, Top-8;
#   * DeepSeek-V3: hidden 7168, 256 experts, Top-8.
# Tails cover non-power-of-two hidden sizes and the AscendC Top-K limit.
UNPERMUTE_CASES = [
    pytest.param(0, 10, 2048, torch.bfloat16, True, id="qwen3.8-flash-next-empty"),
    pytest.param(1, 10, 2048, torch.bfloat16, True, id="qwen3.8-flash-next-decode-b1"),
    pytest.param(257, 10, 2048, torch.bfloat16, True, id="qwen3.8-flash-next-prefill-257"),
    pytest.param(128, 8, 2048, torch.bfloat16, True, id="qwen3.5-moe-decode-b128"),
    pytest.param(33, 3, 5137, torch.float16, True, id="odd-tail-33x5137-k3"),
    pytest.param(7, 8, 5137, torch.float32, True, id="odd-hidden-fp32-7x5137-k8"),
    pytest.param(1, 1, 513, torch.bfloat16, True, id="single-route-1x513-k1"),
    pytest.param(17, 8, 7168, torch.bfloat16, True, id="deepseek-v3-17x7168-k8"),
    pytest.param(257, 8, 7168, torch.float32, True, id="deepseek-v3-fp32-257x7168-k8"),
    pytest.param(64, 1, 4096, torch.bfloat16, False, id="vllm-all2all-gather-64x4096"),
    pytest.param(3, 512, 128, torch.bfloat16, True, id="ascendc-topk-limit-3x128-k512"),
    pytest.param(1024, 1, 2048, torch.float16, False, id="qwen3.8-flash-next-top1-1024"),
]


def _make_inputs(num_tokens, topk, hidden_size, dtype, with_probs, device, strided=False):
    num_rows = num_tokens * topk
    factor = 2 if strided else 1
    permuted = torch.randn(num_rows, hidden_size * factor, dtype=dtype, device=device)
    indices = (
        torch.randperm(num_rows, dtype=torch.int32, device=device)
        if num_rows
        else torch.empty(0, dtype=torch.int32, device=device)
    )
    probs = torch.rand(num_tokens, topk * factor, dtype=dtype, device=device) if with_probs and num_tokens else None
    if probs is not None and num_tokens:
        probs = probs / probs.float().sum(dim=1, keepdim=True)
    if strided:
        permuted = permuted[..., ::2]
        if probs is not None:
            probs = probs[..., ::2]
        if num_rows:
            wide_indices = torch.empty(num_rows * 2, dtype=torch.int32, device=device)
            wide_indices[::2] = indices
            wide_indices[1::2] = torch.randint(0, num_rows, (num_rows,), dtype=torch.int32, device=device)
            indices = wide_indices[::2]
    return permuted, indices, probs


@pytest.mark.api("functions.moe_token_unpermute")
@pytest.mark.accuracy
@pytest.mark.parametrize("num_tokens,topk,hidden_size,dtype,with_probs", UNPERMUTE_CASES)
@pytest.mark.parametrize("strided", [False, True])
def test_moe_token_unpermute_matches_torch(
    accuracy_backend, num_tokens, topk, hidden_size, dtype, with_probs, strided
):
    """FP32 gather/reduce matches the torch reference across dtypes and tails."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    permuted, indices, probs = _make_inputs(
        num_tokens, topk, hidden_size, dtype, with_probs, device, strided=strided
    )
    expected = functions.moe_token_unpermute(permuted, indices, probs, implementation="torch")
    actual = functions.moe_token_unpermute(permuted, indices, probs, implementation=implementation)
    assert actual.shape == (num_tokens, hidden_size)
    assert actual.dtype == dtype and actual.is_contiguous()
    assert_close(actual, expected, dtype, name="output")


@pytest.mark.api("functions.moe_token_unpermute")
@pytest.mark.accuracy
@pytest.mark.parametrize("num_tokens,topk,hidden_size", [(2, 3, 7), (4, 2, 0)])
def test_moe_token_unpermute_tiny_and_empty_hidden(accuracy_backend, num_tokens, topk, hidden_size):
    """Tiny hidden sizes use a masked tile; an empty hidden axis stays empty."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    permuted = torch.randn(num_tokens * topk, hidden_size, dtype=torch.bfloat16, device=device)
    indices = torch.randperm(num_tokens * topk, dtype=torch.int32, device=device)
    probs = torch.rand(num_tokens, topk, dtype=torch.bfloat16, device=device)
    expected = functions.moe_token_unpermute(permuted, indices, probs, implementation="torch")
    actual = functions.moe_token_unpermute(permuted, indices, probs, implementation=implementation)
    assert actual.shape == (num_tokens, hidden_size)
    assert_close(actual, expected, torch.bfloat16, name="output")


@pytest.mark.api("functions.moe_token_unpermute")
@pytest.mark.accuracy
def test_moe_token_unpermute_accepts_mixed_prob_dtype(accuracy_backend):
    """The routing table may be FP32 while the grouped-GEMM rows are BF16."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    num_tokens, topk, hidden_size = 17, 10, 2048
    permuted = torch.randn(num_tokens * topk, hidden_size, dtype=torch.bfloat16, device=device)
    indices = torch.randperm(num_tokens * topk, dtype=torch.int32, device=device)
    probs = torch.rand(num_tokens, topk, dtype=torch.float32, device=device)
    expected = functions.moe_token_unpermute(permuted, indices, probs, implementation="torch")
    actual = functions.moe_token_unpermute(permuted, indices, probs, implementation=implementation)
    assert actual.dtype == torch.bfloat16
    assert_close(actual, expected, torch.bfloat16, name="output")


@pytest.mark.api("functions.moe_token_unpermute")
@pytest.mark.accuracy
def test_moe_token_unpermute_skips_invalid_and_zero_routes(accuracy_backend):
    """Out-of-range rows and zero weights contribute zero, as in AscendC."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    num_tokens, topk, hidden_size = 6, 8, 2048
    permuted = torch.randn(num_tokens * topk, hidden_size, dtype=torch.bfloat16, device=device)
    indices = torch.randint(0, num_tokens * topk, (num_tokens * topk,), dtype=torch.int32, device=device)
    probs = torch.rand(num_tokens, topk, dtype=torch.bfloat16, device=device)
    indices[0] = -1
    indices[8] = num_tokens * topk
    indices[9] = num_tokens * topk + 17
    probs[1, 0] = 0
    probs[3, 5] = 0

    expected = functions.moe_token_unpermute(permuted, indices, probs, implementation="torch")
    actual = functions.moe_token_unpermute(permuted, indices, probs, implementation=implementation)
    assert_close(actual, expected, torch.bfloat16, name="output")

    def route_sum(token):
        acc = torch.zeros(hidden_size, dtype=torch.float32, device=device)
        for k in range(topk):
            row = int(indices[token * topk + k])
            weight = probs[token, k].float()
            if 0 <= row < num_tokens * topk and weight != 0:
                acc += permuted[row].float() * weight
        return acc.to(torch.bfloat16)

    # Token 0 loses its first route to a negative index; token 1 loses route 0
    # to a zero weight and routes 1/2 to out-of-range rows.
    assert_close(actual[0], route_sum(0), rtol=0, atol=0)
    assert_close(actual[1], route_sum(1), rtol=0, atol=0)


@pytest.mark.api("functions.moe_token_unpermute")
@pytest.mark.accuracy
def test_moe_token_unpermute_zero_weight_skips_nonfinite_row(accuracy_backend):
    """A zero route is not loaded, so a NaN/Inf row on it cannot leak out."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    num_tokens, topk, hidden_size = 2, 4, 33
    permuted = torch.randn(num_tokens * topk, hidden_size, dtype=torch.bfloat16, device=device)
    permuted[0].fill_(float("nan"))
    permuted[topk].fill_(float("inf"))
    indices = torch.arange(num_tokens * topk, dtype=torch.int32, device=device)
    probs = torch.ones(num_tokens, topk, dtype=torch.bfloat16, device=device)
    probs[0, 0] = 0
    probs[1, 0] = 0
    expected = functions.moe_token_unpermute(permuted, indices, probs, implementation="torch")
    actual = functions.moe_token_unpermute(permuted, indices, probs, implementation=implementation)
    assert torch.isfinite(expected).all() and torch.isfinite(actual).all()
    assert_close(actual, expected, torch.bfloat16, name="output")


@pytest.mark.api("functions.moe_token_unpermute")
@pytest.mark.accuracy
def test_moe_token_unpermute_gather_is_exact(accuracy_backend):
    """Without probs the Top-K axis is one and the output is an exact gather."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    permuted = torch.randn(37, 5137, dtype=torch.bfloat16, device=device)
    indices = torch.randperm(37, dtype=torch.int32, device=device)
    expected = permuted.index_select(0, indices.long())
    actual = functions.moe_token_unpermute(permuted, indices, implementation=implementation)
    assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.api("functions.moe_token_unpermute")
@pytest.mark.accuracy
def test_moe_token_unpermute_validates_arguments(accuracy_backend):
    """Reject shapes and options outside the AscendC operator contract."""
    _, _, device = accuracy_backend
    permuted = torch.randn(8, 16, device=device)
    indices = torch.arange(8, dtype=torch.int32, device=device)
    probs = torch.rand(4, 2, device=device)
    invalid_calls = [
        dict(permuted_tokens=permuted, sorted_indices=indices, probs=None, padded_mode=True),
        dict(permuted_tokens=permuted, sorted_indices=indices, probs=None, restore_shape=(4, 16)),
        dict(permuted_tokens=permuted, sorted_indices=indices.to(torch.int64), probs=None),
        dict(permuted_tokens=permuted, sorted_indices=indices[:7], probs=probs),
        dict(permuted_tokens=permuted.reshape(4, 2, 16), sorted_indices=indices, probs=None),
        dict(permuted_tokens=permuted, sorted_indices=indices, probs=probs.reshape(4, 1, 2)),
        dict(permuted_tokens=permuted.to(torch.int32), sorted_indices=indices, probs=None),
        dict(permuted_tokens=permuted, sorted_indices=indices, probs=probs.to(torch.int32)),
    ]
    for call in invalid_calls:
        with pytest.raises((ValueError, TypeError, NotImplementedError)):
            functions.moe_token_unpermute(implementation="torch", **call)

    grad_input = permuted.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="does not support autograd"):
        functions.moe_token_unpermute(grad_input, indices, implementation="torch")


@pytest.mark.api("functions.moe_token_unpermute")
@pytest.mark.accuracy
def test_moe_token_unpermute_custom_op_supports_compile(accuracy_backend):
    """The registered custom op keeps schema/fake metadata and graph capture."""
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith("npu"):
        pytest.skip("NPU Triton custom-op compile contract")
    preload("moe_token_unpermute", implementation="triton")
    namespace = "mojo_npu_triton_a5" if target.startswith("npu.a5") else "mojo_npu_triton_a2"
    permuted = torch.randn(20, 2048, dtype=torch.bfloat16, device=device)
    indices = torch.randperm(20, dtype=torch.int32, device=device)
    probs = torch.rand(2, 10, dtype=torch.bfloat16, device=device)
    torch.library.opcheck(
        getattr(torch.ops, namespace).moe_token_unpermute_fwd.default,
        (permuted, indices, probs, 10),
        test_utils=("test_schema", "test_faketensor"),
    )

    def run(permuted, indices, probs):
        return functions.moe_token_unpermute(permuted, indices, probs, implementation="triton")

    try:
        eager = run(permuted, indices, probs).clone()
        compiled = compile_fullgraph(run)
        actual = compiled(permuted, indices, probs)
        assert_close(actual, eager, rtol=0, atol=0)
        gather_eager = run(permuted, indices, None).clone()
        gather_actual = compiled(permuted, indices, None)
        assert_close(gather_actual, gather_eager, rtol=0, atol=0)
    finally:
        torch._dynamo.reset()
