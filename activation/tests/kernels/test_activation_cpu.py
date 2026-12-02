# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import kernels
import pytest
import torch
import torch.nn.functional as F

from .allclose_default import get_default_atol, get_default_rtol
from .utils import opcheck

# The accelerator suite loads an accelerator build; the CPU suite loads a
# separate CPU build. Run this in the CPU testshell, not the CUDA testshell.
if (torch.cuda.is_available() or torch.backends.mps.is_available() or
        (hasattr(torch, "xpu") and torch.xpu.is_available())):
    pytest.skip("Run CPU tests in the CPU testshell", allow_module_level=True)

activation = kernels.get_kernel("kernels-community/activation", version=2, backend="cpu")
DTYPES = [torch.half, torch.bfloat16, torch.float]


def reference(x):
    d = x.shape[-1] // 2
    return F.silu(x[..., :d]) * x[..., d:]


@torch.inference_mode()
def check(x):
    y = activation.layers.SiluAndMul()(x)
    ref_y = reference(x)

    torch.testing.assert_close(
        y, ref_y,
        atol=get_default_atol(y),
        rtol=get_default_rtol(y),
    )

    contiguous_x = x.contiguous()
    out = activation.silu_and_mul(torch.empty_like(y), contiguous_x)

    torch.testing.assert_close(
        out, ref_y,
        atol=get_default_atol(out),
        rtol=get_default_rtol(out),
    )

    # Both native entry points should produce identical results.
    torch.testing.assert_close(y, out, atol=0, rtol=0)

    opcheck(activation.ops.silu_and_mul, (torch.empty_like(y), contiguous_x))
    opcheck(activation.ops.silu_and_mul_forward, (x,))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(7, 1024), (83, 26), (3, 5, 1024), (0, 128), (3, 0)])
def test_cpu_silu_and_mul(dtype, shape):
    torch.manual_seed(0)
    check(torch.randn(shape, dtype=dtype, device="cpu"))


@pytest.mark.parametrize("dtype", DTYPES)
def test_cpu_noncontiguous(dtype):
    torch.manual_seed(0)
    check(torch.randn(26, 7, dtype=dtype, device="cpu").transpose(0, 1))


@pytest.mark.kernels_ci
@pytest.mark.parametrize("dtype", DTYPES)
def test_cpu_silu_and_mul_ci(dtype):
    torch.manual_seed(0)
    check(torch.randn(7, 1024, dtype=dtype, device="cpu"))


@pytest.mark.kernels_ci
@pytest.mark.parametrize("shape", [(7, 1024), (0, 128), (3, 0)])
def test_cpu_backward_unsupported(shape):
    x = torch.randn(shape, dtype=torch.float, device="cpu", requires_grad=True)
    y = activation.layers.SiluAndMul()(x)
    torch.testing.assert_close(y, reference(x), atol=0, rtol=0)
    grad = torch.ones_like(y)
    message = "activation backward is not supported on CPU"
    with pytest.raises(NotImplementedError, match=message):
        torch.autograd.grad(y, x, grad)
    with pytest.raises(NotImplementedError, match=message):
        activation.ops.silu_and_mul_backward(grad, x.detach())


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@torch.inference_mode()
def test_cpu_compile_fullgraph(dtype, backend):
    torch.manual_seed(0)
    layer = activation.layers.SiluAndMul().eval()
    shapes = [(7, 1024), (11, 1024), (19, 1536), (5, 26), (7, 1024)]

    def check_compiled(shape):
        x = torch.randn(shape, dtype=dtype, device="cpu")
        y = compiled(x)
        ref_y = reference(x)
        torch.testing.assert_close(y, ref_y, atol=get_default_atol(y), rtol=get_default_rtol(y))

    torch.compiler.reset()
    try:
        compiled = torch.compile(layer, backend=backend, fullgraph=True, dynamic=True)
        check_compiled(shapes[0])
        with torch.compiler.set_stance("fail_on_recompile"):
            for shape in shapes:
                check_compiled(shape)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_cpu_compiled_backward_unsupported(backend):
    x = torch.randn(7, 1024, dtype=torch.float, device="cpu", requires_grad=True)
    torch.compiler.reset()
    try:
        compiled = torch.compile(activation.layers.SiluAndMul(), backend=backend,
                                 fullgraph=True, dynamic=True)
        y = compiled(x)
        torch.testing.assert_close(y, reference(x), atol=get_default_atol(y), rtol=get_default_rtol(y))
        with pytest.raises(NotImplementedError, match="activation backward is not supported on CPU"):
            torch.autograd.grad(y, x, torch.ones_like(y))
    finally:
        torch.compiler.reset()
