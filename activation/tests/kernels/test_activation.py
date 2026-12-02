# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import random

import kernels
import pytest
import torch
import torch.nn.functional as F

from .allclose_default import get_default_atol, get_default_rtol
from .utils import opcheck

DTYPES = [torch.half, torch.bfloat16, torch.float]


def _devices() -> list[str]:
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        name, count = "xpu", torch.xpu.device_count()
    elif torch.cuda.is_available():
        name, count = "cuda", torch.cuda.device_count()
    elif torch.backends.mps.is_available():
        return ["mps"]
    else:
        return []
    return [f"{name}:{i}" for i in range(1 if count == 1 else 2)]


DEVICES = _devices()
if not DEVICES:
    pytest.skip("No supported accelerator", allow_module_level=True)

activation = kernels.get_kernel("kernels-community/activation", version=2)


def gelu_fast(x: torch.Tensor) -> torch.Tensor:
    f = x.float()
    return (0.5 * f * (1.0 + torch.tanh(f * 0.7978845608 * (1.0 + 0.044715 * f * f)))).to(x.dtype)


def gelu_new(x: torch.Tensor) -> torch.Tensor:
    c = math.sqrt(2.0 / math.pi)
    # Metal evaluates the approximation in FP32 before storing the result.
    f = x.float() if x.device.type == "mps" else x
    return (0.5 * f * (1.0 + torch.tanh(c * (f + 0.044715 * torch.pow(f, 3.0))))).to(x.dtype)


def gelu_quick(x: torch.Tensor) -> torch.Tensor:
    f = x.float()
    return (f * torch.sigmoid(1.702 * f)).to(x.dtype)


def fatrelu_and_mul(x: torch.Tensor, threshold: float) -> torch.Tensor:
    d = x.shape[-1] // 2
    x1 = x[..., :d]
    x2 = x[..., d:]
    # The native comparison uses an FP32 threshold on every backend.
    x1 = torch.where(x1.float() > threshold, x1, 0.0)
    return x1 * x2


def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    if x.device.type == "mps":
        f = x.float()
        return (F.silu(f[..., :d]) * f[..., d:]).to(x.dtype)
    return F.silu(x[..., :d]) * x[..., d:]


def mul_and_silu(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    if x.device.type == "mps":
        f = x.float()
        return (f[..., :d] * F.silu(f[..., d:])).to(x.dtype)
    return x[..., :d] * F.silu(x[..., d:])


def gelu_and_mul(x: torch.Tensor, approximate: str) -> torch.Tensor:
    d = x.shape[-1] // 2
    if x.device.type == "mps":
        f = x.float()
        return (F.gelu(f[..., :d], approximate=approximate) * f[..., d:]).to(x.dtype)
    return F.gelu(x[..., :d], approximate=approximate) * x[..., d:]


def gelu(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x)


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


def silu(x: torch.Tensor) -> torch.Tensor:
    return F.silu(x)


# Keep the original gated and elementwise mappings separate.
THRESHOLD = random.Random(0).uniform(0, 1)
ACT_AND_MUL_FNS = {
    "silu_and_mul": (silu_and_mul, activation.layers.SiluAndMul, ()),
    "mul_and_silu": (mul_and_silu, activation.layers.MulAndSilu, ()),
    "gelu_and_mul": (lambda x: gelu_and_mul(x, "none"), activation.layers.GeluAndMul, ()),
    "gelu_tanh_and_mul": (lambda x: gelu_and_mul(x, "tanh"), activation.layers.GeluTanhAndMul, ()),
    "fatrelu_and_mul": (
        lambda x: fatrelu_and_mul(x, THRESHOLD),
        activation.layers.FatreluAndMul,
        (THRESHOLD,),
    ),
}
ACTIVATION_FNS = {
    "gelu_fast": (gelu_fast, activation.layers.FastGELU, ()),
    "gelu_new": (gelu_new, activation.layers.NewGELU, ()),
    "gelu_quick": (gelu_quick, activation.layers.QuickGELU, ()),
    "gelu_tanh": (gelu_tanh, activation.layers.GeluTanh, ()),
    "silu": (silu, activation.layers.Silu, ()),
    "gelu": (gelu, activation.layers.Gelu, ()),
}
ACTIVATIONS = {**ACT_AND_MUL_FNS, **ACTIVATION_FNS}

# Same six regular shape combinations as before, with a small CI case.
SHAPES = [
    pytest.param((7, 512), marks=pytest.mark.kernels_ci),
    (7, 13824),
    (83, 512),
    (83, 13824),
    (2048, 512),
    (2048, 13824),
]
CI_DTYPES = [pytest.param(torch.half, marks=pytest.mark.kernels_ci),
             torch.bfloat16, torch.float]


def input_shape(shape, name):
    if name in ACT_AND_MUL_FNS:
        return (*shape[:-1], 2 * shape[-1])
    return shape


def assert_close(actual, expected):
    torch.testing.assert_close(
        actual, expected, atol=get_default_atol(actual), rtol=get_default_rtol(actual)
    )


def reference_grad(name, x, y, grad):
    # Fast/New GELU use the analytical tanh-GELU derivative in FP32.
    if name in ("gelu_fast", "gelu_new"):
        y = F.gelu(x.float(), approximate="tanh").to(x.dtype)
    return torch.autograd.grad(y, x, grad)[0]


@pytest.mark.parametrize("name", ACTIVATIONS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_activation_forward(name, shape, dtype, device):
    torch.manual_seed(0)
    reference, cls, args = ACTIVATIONS[name]
    x = torch.randn(input_shape(shape, name), dtype=dtype, device=device)
    out = torch.empty(shape, dtype=dtype, device=device)
    y = getattr(activation, name)(out, x, *args)
    mod_y = cls(*args)(x)
    ref_y = reference(x)

    if name in ACT_AND_MUL_FNS and x.device.type != "mps":
        torch.testing.assert_close(y, ref_y, atol=0, rtol=0)
        torch.testing.assert_close(mod_y, ref_y, atol=0, rtol=0)
    else:
        assert_close(y, ref_y)
        assert_close(mod_y, y)
    if name in ACT_AND_MUL_FNS:
        torch.testing.assert_close(mod_y, y, atol=0, rtol=0)
    opcheck(getattr(activation.ops, name), (torch.empty_like(out), x, *args))


def backward_check(name, x, *, check_ops=False):
    reference, cls, args = ACTIVATIONS[name]
    x = x.detach().requires_grad_(True)
    ref_x = x.detach().clone().requires_grad_(True)
    y, ref_y = cls(*args)(x), reference(ref_x)
    assert_close(y, ref_y)
    if not x.is_contiguous():
        grad = torch.randn((*y.shape[:-1], 2 * y.shape[-1]),
                           dtype=y.dtype, device=y.device)[..., ::2]
    else:
        grad = torch.randn_like(y)
    dx = torch.autograd.grad(y, x, grad)[0]
    assert_close(dx, reference_grad(name, ref_x, ref_y, grad))

    forward_op = getattr(activation.ops, name + "_forward")
    backward_op = getattr(activation.ops, name + "_backward")
    with torch.no_grad():
        direct_dx = backward_op(grad, x.detach(), *args)
    torch.testing.assert_close(direct_dx, dx, atol=0, rtol=0)
    if check_ops:
        opcheck(forward_op, (x, *args))
        opcheck(backward_op, (grad.detach(), x.detach(), *args))


@pytest.mark.parametrize("name", ACTIVATIONS)
@pytest.mark.parametrize("dtype", CI_DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_activation_backward(name, dtype, device):
    torch.manual_seed(0)
    x = torch.randn(input_shape((7, 512), name), dtype=dtype, device=device)
    backward_check(name, x, check_ops=True)


def edge_check(name, x, shape, output_offset=0):
    reference, _, args = ACTIVATIONS[name]
    # Guard the mutable output to catch out-of-bounds vector-tail writes.
    with torch.inference_mode():
        size = math.prod(shape)
        storage = torch.full((size + output_offset + 8,), 42.0,
                             dtype=x.dtype, device=x.device)
        out = storage[output_offset:output_offset + size].view(shape)
        getattr(activation.ops, name)(out, x.contiguous(), *args)
        assert_close(out, reference(x))
        assert (storage[:output_offset] == 42).all()
        assert (storage[output_offset + size:] == 42).all()

    backward_check(name, x)


@pytest.mark.parametrize("name", ACTIVATIONS)
@pytest.mark.parametrize("dtype", CI_DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(1,), (3, 13), (0, 13), (3, 0)])
def test_activation_edge_cases(name, dtype, device, shape):
    torch.manual_seed(0)
    x = torch.randn(input_shape(shape, name), dtype=dtype, device=device)
    edge_check(name, x, shape)


@pytest.mark.parametrize("name", ACTIVATIONS)
@pytest.mark.parametrize("dtype", CI_DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("misaligned", ["input", "output"])
def test_activation_alignment(name, dtype, device, misaligned):
    torch.manual_seed(0)
    shape = (3, 16)
    in_shape = input_shape(shape, name)
    input_offset = int(misaligned == "input")
    x = torch.randn(math.prod(in_shape) + input_offset,
                    dtype=dtype, device=device)[input_offset:].view(in_shape)
    edge_check(name, x, shape, output_offset=int(misaligned == "output"))


@pytest.mark.parametrize("name", ACTIVATIONS)
@pytest.mark.parametrize("dtype", CI_DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_activation_noncontiguous(name, dtype, device):
    torch.manual_seed(0)
    shape = (2, 3, 13)
    in_shape = input_shape(shape, name)
    x = torch.randn((*in_shape[:-1], 2 * in_shape[-1]),
                    dtype=dtype, device=device)[..., ::2]
    edge_check(name, x, shape)


# Reuse one compiled graph across these shapes; 0 and 1 can specialize.
COMPILE_SHAPES = [(7, 512), (11, 512), (19, 768), (5, 13), (7, 512)]


@pytest.mark.parametrize("name", ACTIVATIONS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
def test_activation_compile_fullgraph(name, dtype, device, training):
    torch.manual_seed(0)
    reference, cls, args = ACTIVATIONS[name]
    layer = cls(*args).train(training)
    # Retain graph-capture coverage on MPS at the PyTorch 2.10 baseline.
    backend = "aot_eager" if torch.device(device).type == "mps" else "inductor"

    def check(shape):
        x = torch.randn(input_shape(shape, name), dtype=dtype, device=device,
                        requires_grad=training)
        ref_x = x.detach().clone().requires_grad_(training)
        y, ref_y = compiled(x), reference(ref_x)
        assert_close(y, ref_y)
        if training:
            grad = torch.randn_like(y)
            dx = torch.autograd.grad(y, x, grad)[0]
            assert_close(dx, reference_grad(name, ref_x, ref_y, grad))

    torch.compiler.reset()
    try:
        compiled = torch.compile(layer, backend=backend, fullgraph=True, dynamic=True)
        with (torch.enable_grad() if training else torch.inference_mode()):
            check(COMPILE_SHAPES[0])  # Warm up both forward and backward.
            with torch.compiler.set_stance("fail_on_recompile"):
                for shape in COMPILE_SHAPES[1:]:
                    check(shape)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_act_and_mul_large_unaligned(dtype, device):
    torch.manual_seed(0)
    x = torch.randn(5 * 2 * 4097 + 1, dtype=dtype, device=device)[1:].view(5, 8194)
    out = activation.silu_and_mul(torch.empty((5, 4097), dtype=dtype, device=device), x)
    if x.device.type == "mps":
        assert_close(out, silu_and_mul(x))
    else:
        torch.testing.assert_close(out, silu_and_mul(x), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16])
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_gelu_fast_rounding(dtype: torch.dtype, device: str) -> None:
    # Regression test: gelu_fast rounded its intermediates to the input dtype, so half/bf16
    # results were several ulps off at small |x| and differed between CUDA and ROCm.
    # It should now be within 1 ulp of the fp32 result everywhere.
    torch.manual_seed(0)
    x = torch.randn(2048, 13824, dtype=dtype, device=device)
    out = activation.gelu_fast(torch.empty_like(x), x)
    rtol = {torch.half: 2**-10, torch.bfloat16: 2**-7}[dtype]
    torch.testing.assert_close(out, gelu_fast(x), atol=1e-5, rtol=rtol)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_fatrelu_threshold_boundary(dtype, device):
    threshold = 0.25
    eps = torch.finfo(dtype).eps
    a = torch.tensor([threshold - eps, threshold, threshold + eps],
                     dtype=dtype, device=device)
    b = torch.tensor([2., -3., 4.], dtype=dtype, device=device)
    x = torch.cat((a, b)).requires_grad_(True)
    y = activation.layers.FatreluAndMul(threshold)(x)
    (dx,) = torch.autograd.grad(y, x, torch.ones_like(y))
    active = a.float() > threshold
    torch.testing.assert_close(y, torch.where(active, a, 0.) * b, atol=0, rtol=0)
    expected_dx = torch.cat((torch.where(active, b, 0.), torch.where(active, a, 0.)))
    torch.testing.assert_close(dx, expected_dx, atol=0, rtol=0)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(3, 13), (0, 13)])
def test_odd_gated_width(shape, device):
    with pytest.raises(RuntimeError):
        activation.layers.SiluAndMul()(torch.empty(shape, device=device))
