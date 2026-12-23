import pytest
import torch

from mojo_opset import modules
from mojo_opset.kernels.torch.gmm_swiglu_quant import mxfp8_quantize


# Module-level GmmSwigluQuant workloads at the glm-5.3 / glm-5.3-flash
# model shapes: dense MLP (12288 intermediate) and shared experts (2048).
# DeepSeek V4.1 shared-expert shapes come from
# DeepEP experiments/megamoe/.../configs/deepseek_v4_1.json: hidden=5120,
# intermediate=2304, one shared expert, clamp=10, bs in {8192, 12288, 16384}.
@pytest.mark.api("modules.GmmSwigluQuant", ops=["gmm_swiglu_quant"])
@pytest.mark.parametrize(
    "tokens,hidden,intermediate,limit",
    [
        (1, 6144, 12288, 0.0),  # glm-5.3 dense decode
        (512, 6144, 12288, 0.0),  # glm-5.3 dense prefill
        (1, 4096, 12288, 10.0),  # glm-5.3-flash dense decode
        (512, 4096, 12288, 10.0),  # glm-5.3-flash dense prefill
        (64, 6144, 2048, 0.0),  # glm-5.3 shared experts
        (512, 4096, 2048, 10.0),  # glm-5.3-flash shared experts prefill
        (8192, 5120, 2304, 10.0),  # deepseek-v4.1 shared expert: bs=8192
        (12288, 5120, 2304, 10.0),  # deepseek-v4.1 shared expert: bs=12288
        (16384, 5120, 2304, 10.0),  # deepseek-v4.1 shared expert: bs=16384
    ],
)
def test_gmm_swiglu_quant(benchmark, perf_environment, tokens, hidden, intermediate, limit):
    _, device, _, implementation = perf_environment

    def factory():
        module = modules.GmmSwigluQuant(hidden, intermediate, limit, implementation=implementation, device=device)
        x, x_scale = mxfp8_quantize(torch.randn(tokens, hidden, device=device))
        return lambda: module(x, x_scale)

    benchmark(
        factory=factory,
        op="gmm_swiglu_quant",
        shape=[tokens, hidden, intermediate],
        dtype="float8e4m3fn",
        phase="forward",
        swiglu_limit=limit,
    )


@pytest.mark.api("modules.GmmSwigluQuant", ops=["gmm_swiglu_quant", "gmm_swiglu_quant_down"])
@pytest.mark.parametrize(
    "tokens,hidden,intermediate,limit",
    [
        (8192, 5120, 2304, 10.0),  # deepseek-v4.1 shared expert: bs=8192
        (12288, 5120, 2304, 10.0),  # deepseek-v4.1 shared expert: bs=12288
        (16384, 5120, 2304, 10.0),  # deepseek-v4.1 shared expert: bs=16384
    ],
)
def test_gmm_swiglu_quant_fused_down(
    benchmark, perf_environment, tokens, hidden, intermediate, limit
):
    _, device, _, implementation = perf_environment

    def factory():
        module = modules.GmmSwigluQuant(
            hidden, intermediate, limit, fuse_down_gmm=True,
            implementation=implementation, device=device)
        x, x_scale = mxfp8_quantize(torch.randn(tokens, hidden, device=device))
        return lambda: module(x, x_scale)

    benchmark(
        factory=factory,
        op="gmm_swiglu_quant",
        ops=("gmm_swiglu_quant", "gmm_swiglu_quant_down"),
        shape=[tokens, hidden, intermediate],
        dtype="float8e4m3fn",
        phase="forward",
        swiglu_limit=limit,
        fused_down_gmm=True,
    )
