# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import kernels
import pytest
import torch
import torch.nn.functional as F

from .allclose_default import get_default_atol, get_default_rtol
from .utils import opcheck

# Run against the separate CPU build in a CPU testshell.
if (torch.cuda.is_available() or torch.backends.mps.is_available() or
        (hasattr(torch, "xpu") and torch.xpu.is_available())):
    pytest.skip("Run CPU tests in the CPU testshell", allow_module_level=True)

activation = kernels.get_kernel("kernels-community/activation", version=2, backend="cpu")
DTYPES = [torch.half, torch.bfloat16, torch.float]
BACKWARD_ERROR = "activation backward is not supported on CPU"


def reference(x):
    d = x.shape[-1] // 2
    return F.silu(x[..., :d]) * x[..., d:]


def assert_close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=get_default_atol(actual),
                               rtol=get_default_rtol(actual))


@torch.inference_mode()
def check(x):
    y = activation.layers.SiluAndMul()(x)
    assert_close(y, reference(x))

    # The mutable operator expects contiguous input.
    contiguous_x = x.contiguous()
    out = activation.silu_and_mul(torch.empty_like(y), contiguous_x)
    torch.testing.assert_close(y, out, atol=0, rtol=0)
    opcheck(activation.ops.silu_and_mul, (torch.empty_like(y), contiguous_x))
    opcheck(activation.ops.silu_and_mul_forward, (x,))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [
    pytest.param((7, 1024), marks=pytest.mark.kernels_ci),
    pytest.param((83, 26), marks=pytest.mark.kernels_ci),
    (3, 5, 1024),
    pytest.param((0, 128), marks=pytest.mark.kernels_ci),
    pytest.param((3, 0), marks=pytest.mark.kernels_ci),
])
def test_cpu_silu_and_mul(dtype, shape):
    torch.manual_seed(0)
    check(torch.randn(shape, dtype=dtype, device="cpu"))


@pytest.mark.kernels_ci
@pytest.mark.parametrize("dtype", DTYPES)
def test_cpu_noncontiguous(dtype):
    torch.manual_seed(0)
    check(torch.randn(26, 7, dtype=dtype, device="cpu").transpose(0, 1))


@pytest.mark.parametrize("shape,compiled", [
    pytest.param((7, 1024), False, marks=pytest.mark.kernels_ci, id="eager"),
    pytest.param((0, 128), False, marks=pytest.mark.kernels_ci, id="zero-tokens"),
    pytest.param((3, 0), False, marks=pytest.mark.kernels_ci, id="zero-width"),
    pytest.param((7, 1024), True, id="inductor"),
])
def test_cpu_backward_unsupported(shape, compiled):
    x = torch.randn(shape, dtype=torch.float, device="cpu", requires_grad=True)
    layer = activation.layers.SiluAndMul()
    if compiled:
        torch.compiler.reset()
        layer = torch.compile(layer, backend="inductor", fullgraph=True, dynamic=True)
    try:
        y = layer(x)
        assert_close(y, reference(x))
        grad = torch.ones_like(y)
        with pytest.raises(NotImplementedError, match=BACKWARD_ERROR):
            torch.autograd.grad(y, x, grad)
        if not compiled:
            with pytest.raises(NotImplementedError, match=BACKWARD_ERROR):
                activation.ops.silu_and_mul_backward(grad, x.detach())
    finally:
        if compiled:
            torch.compiler.reset()


@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_cpu_compile_fullgraph(dtype):
    torch.manual_seed(0)
    layer = activation.layers.SiluAndMul().eval()
    shapes = [(7, 1024), (11, 1024), (19, 1536), (5, 26), (7, 1024)]

    def check(shape):
        x = torch.randn(shape, dtype=dtype, device="cpu")
        assert_close(compiled(x), reference(x))

    torch.compiler.reset()
    try:
        compiled = torch.compile(layer, backend="inductor", fullgraph=True, dynamic=True)
        check(shapes[0])
        with torch.compiler.set_stance("fail_on_recompile"):
            for shape in shapes[1:]:
                check(shape)
    finally:
        torch.compiler.reset()
