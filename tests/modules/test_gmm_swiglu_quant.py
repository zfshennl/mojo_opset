"""Tests for modules.GmmSwigluQuant (forward only, MXFP8 in/out)."""

import pytest
import torch

from mojo_opset import functions
from mojo_opset import modules
from mojo_opset.kernels.torch.gmm_swiglu_quant import mxfp8_quantize
from tests._checks import assert_dual_close
from tests.functions.test_gmm_swiglu_quant import _assert_dual_reference
from tests.functions.test_gmm_swiglu_quant import _golden_gmm2_fp64
from tests.functions.test_gmm_swiglu_quant import _golden_silu_half
from tests.functions.test_gmm_swiglu_quant import _require_fp8

# glm-5.3 / glm-5.3-flash MLP + shared-expert shapes; first case is tail rows.
GMM_SWIGLU_QUANT_MODULE_CASES = [
    (7, 512, 320),  # tail shapes
    (64, 6144, 2048),  # glm-5.3 shared experts
    (64, 4096, 2048),  # glm-5.3-flash shared experts
    (5, 6144, 12288),  # glm-5.3 dense MLP
    (5, 4096, 12288),  # glm-5.3-flash dense MLP
]


def _module_reference_inputs(module, x, x_scale, tokens):
    """CPU-located (x, weight, weight_scale, x_scale, group_list) for b and g."""
    return (
        x.cpu(),
        module.weight.cpu(),
        module.weight_scale.cpu(),
        x_scale.cpu(),
        torch.tensor([tokens], dtype=torch.int64),
    )


@pytest.mark.api("modules.GmmSwigluQuant", ops=["gmm_swiglu_quant"])
@pytest.mark.parametrize("hidden,intermediate", [case[1:] for case in GMM_SWIGLU_QUANT_MODULE_CASES])
@pytest.mark.parametrize("limit", [0.0, 10.0])
@pytest.mark.accuracy
def test_gmm_swiglu_quant_module_accuracy(accuracy_backend, hidden, intermediate, limit):
    implementation, target, device = accuracy_backend
    _require_fp8(target)
    module = modules.GmmSwigluQuant(hidden, intermediate, limit, implementation=implementation, device=device)

    tokens = 7 if hidden == 512 else 5
    torch.manual_seed(0)
    x, x_scale = mxfp8_quantize(torch.randn(tokens, hidden, device=device))

    actual = module(x, x_scale)
    cpu_inputs = _module_reference_inputs(module, x, x_scale, tokens)
    b_y, b_y_scale = functions.gmm_swiglu_quant(*cpu_inputs, swiglu_limit=limit, implementation="torch")
    g_s, g_scale = _golden_silu_half(cpu_inputs, limit)
    _assert_dual_reference(actual[0], actual[1], b_y, b_y_scale, g_s, g_scale)


@pytest.mark.api("modules.GmmSwigluQuant", ops=["gmm_swiglu_quant", "gmm_swiglu_quant_down"])
@pytest.mark.parametrize("hidden,intermediate,limit", [(512, 320, 10.0), (96, 32, 0.0)])
@pytest.mark.accuracy
def test_gmm_swiglu_quant_module_fused_down_accuracy(
    accuracy_backend, hidden, intermediate, limit
):
    implementation, target, device = accuracy_backend
    _require_fp8(target)
    module = modules.GmmSwigluQuant(
        hidden, intermediate, limit, fuse_down_gmm=True,
        implementation=implementation, device=device)
    tokens = 7
    torch.manual_seed(0)
    x, x_scale = mxfp8_quantize(torch.randn(tokens, hidden, device=device))
    out = module(x, x_scale)
    assert out.dtype is torch.bfloat16 and out.shape == (tokens, hidden)

    cpu_x = x.cpu()
    cpu_scale = x_scale.cpu()
    group_list = torch.tensor([tokens], dtype=torch.int64)
    b_out, b_y, b_y_scale = functions.gmm_swiglu_quant(
        cpu_x, module.weight.cpu(), module.weight_scale.cpu(), cpu_scale, group_list,
        down_weight=module.down_weight.cpu(),
        down_weight_scale=module.down_weight_scale.cpu(),
        swiglu_limit=limit, return_intermediate=True, implementation="torch")
    g_out = _golden_gmm2_fp64(
        b_y, b_y_scale, module.down_weight.cpu(), module.down_weight_scale.cpu(), group_list)
    assert_dual_close(out, b_out, g_out, torch.bfloat16, allow_fp32_golden=True)


@pytest.mark.api("modules.GmmSwigluQuant", ops=["gmm_swiglu_quant", "gmm_swiglu_quant_down"])
@pytest.mark.accuracy
def test_gmm_swiglu_quant_module_fused_down_state_dict(accuracy_backend):
    implementation, target, device = accuracy_backend
    _require_fp8(target)
    hidden, intermediate = 64, 48
    module = modules.GmmSwigluQuant(
        hidden, intermediate, swiglu_limit=10.0, fuse_down_gmm=True,
        implementation=implementation, device=device)
    clone = modules.GmmSwigluQuant(
        hidden, intermediate, swiglu_limit=10.0, fuse_down_gmm=True,
        implementation=implementation, device=device)
    clone.load_state_dict(module.state_dict(), strict=True, assign=True)
    assert torch.equal(clone.down_weight.view(torch.uint8), module.down_weight.view(torch.uint8))
    assert torch.equal(clone.down_weight_scale, module.down_weight_scale)

    torch.manual_seed(1)
    x, x_scale = mxfp8_quantize(torch.randn(3, hidden, device=device))
    module_out = module(x, x_scale)
    clone_out = clone(x, x_scale)
    assert torch.equal(clone_out.view(torch.int16), module_out.view(torch.int16))


@pytest.mark.api("modules.GmmSwigluQuant", ops=["gmm_swiglu_quant"])
@pytest.mark.accuracy
def test_gmm_swiglu_quant_module_state_dict_roundtrip(accuracy_backend):
    """Buffers round-trip through state_dict and the module matches the function."""
    implementation, target, device = accuracy_backend
    _require_fp8(target)
    hidden, intermediate = 64, 48
    module = modules.GmmSwigluQuant(hidden, intermediate, swiglu_limit=10.0,
                                    implementation=implementation, device=device)
    clone = modules.GmmSwigluQuant(hidden, intermediate, device=device)
    clone.load_state_dict(module.state_dict(), strict=True, assign=True)
    assert torch.equal(clone.weight.view(torch.uint8), module.weight.view(torch.uint8))
    assert torch.equal(clone.weight_scale, module.weight_scale)

    torch.manual_seed(1)
    x, x_scale = mxfp8_quantize(torch.randn(3, hidden, device=device))
    # Module and direct function call agree bitwise; Tier 1 within the dual check.
    module_out = module(x, x_scale)
    clone_out = clone(x, x_scale)
    assert torch.equal(clone_out[0].view(torch.uint8), module_out[0].view(torch.uint8))
    assert torch.equal(clone_out[1], module_out[1])
    cpu_inputs = _module_reference_inputs(module, x, x_scale, 3)
    b_y, b_y_scale = functions.gmm_swiglu_quant(*cpu_inputs, swiglu_limit=10.0, implementation="torch")
    g_s, g_scale = _golden_silu_half(cpu_inputs, 10.0)
    _assert_dual_reference(clone_out[0], clone_out[1], b_y, b_y_scale, g_s, g_scale)
