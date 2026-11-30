# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Case matrix adapted for Ascend NPU by the mojo_opset contributors.
import pytest
import torch

from mojo_opset import functions

# Routed-MoE serving shapes:
#   * Qwen3.8-Flash-Next / Qwen4Exp (hidden 2048, 512 experts, Top-10);
#   * Qwen3.5-MoE (hidden 2048, 256 experts, Top-8);
#   * Qwen3-30B-A3B (hidden 2048, 128 experts, Top-8);
#   * DeepSeek-V3 (hidden 7168, 256 experts, Top-8).
# Decode cases are launch-bound and split the hidden axis across cores; the
# 2K/8K prefill cases stream the full grouped-GEMM output. The last case is
# the vLLM all-to-all combine path, where unpermute is an unweighted gather.
UNPERMUTE_CASES = [
    pytest.param(1, 10, 2048, True, id="qwen3.8-flash-next-decode-b1"),
    pytest.param(64, 10, 2048, True, id="qwen3.8-flash-next-decode-b64"),
    pytest.param(256, 10, 2048, True, id="qwen3.8-flash-next-decode-b256"),
    pytest.param(2048, 10, 2048, True, id="qwen3.8-flash-next-chunked-prefill-2048"),
    pytest.param(8192, 10, 2048, True, id="qwen3.8-flash-next-chunked-prefill-8192"),
    pytest.param(1, 8, 2048, True, id="qwen3.5-moe-decode-b1"),
    pytest.param(128, 8, 2048, True, id="qwen3.5-moe-decode-b128"),
    pytest.param(8192, 8, 2048, True, id="qwen3.5-moe-chunked-prefill-8192"),
    pytest.param(64, 8, 2048, True, id="qwen3-30b-a3b-decode-b64"),
    pytest.param(2048, 8, 7168, True, id="deepseek-v3-chunked-prefill-2048"),
    pytest.param(256, 1, 4096, False, id="vllm-all2all-gather-b256"),
]


@pytest.mark.api("functions.moe_token_unpermute")
@pytest.mark.parametrize("num_tokens,topk,hidden_size,with_probs", UNPERMUTE_CASES)
def test_moe_token_unpermute(benchmark, perf_environment, num_tokens, topk, hidden_size, with_probs):
    _, device, _, implementation = perf_environment
    num_rows = num_tokens * topk
    permuted = torch.randn(num_rows, hidden_size, dtype=torch.bfloat16, device=device)
    indices = torch.randperm(num_rows, dtype=torch.int32, device=device)
    probs = None
    if with_probs:
        probs = torch.rand(num_tokens, topk, dtype=torch.bfloat16, device=device)
        probs = probs / probs.float().sum(dim=1, keepdim=True)

    def factory():
        return lambda: functions.moe_token_unpermute(
            permuted, indices, probs, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="moe_token_unpermute",
        num_tokens=num_tokens,
        topk=topk,
        hidden_size=hidden_size,
        num_rows=num_rows,
        probs=with_probs,
        dtype="bfloat16",
        phase="forward",
    )
