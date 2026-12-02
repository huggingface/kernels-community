# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import random

import kernels
import pytest
import torch
import torch.nn.functional as F

from .utils import opcheck
from .allclose_default import get_default_atol, get_default_rtol

DTYPES = [torch.half, torch.bfloat16, torch.float]
NUM_TOKENS = [7, 83, 2048]  # Arbitrary values for testing
D = [512, 13824]  # Arbitrary values for testing
SEEDS = [0]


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


ACT_AND_MUL_NAMES = ["silu_and_mul", "mul_and_silu", "gelu", "gelu_tanh", "fatrelu"]


def act_and_mul_check(
    activation_name: str,
    num_tokens: int,
    d: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
    *,
    backward: bool = False,
    compiled: bool = False,
) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    x = torch.randn(num_tokens, 2 * d, dtype=dtype, device=device)
    args = ()
    if activation_name == "silu_and_mul":
        torch_fn = silu_and_mul
        fn = activation.silu_and_mul
        op = activation.ops.silu_and_mul
        layer = activation.layers.SiluAndMul()
    elif activation_name == "mul_and_silu":
        torch_fn = mul_and_silu
        fn = activation.mul_and_silu
        op = activation.ops.mul_and_silu
        layer = activation.layers.MulAndSilu()
    elif activation_name == "gelu":
        torch_fn = lambda x: gelu_and_mul(x, "none")
        fn = activation.gelu_and_mul
        op = activation.ops.gelu_and_mul
        layer = activation.layers.GeluAndMul()
    elif activation_name == "gelu_tanh":
        torch_fn = lambda x: gelu_and_mul(x, "tanh")
        fn = activation.gelu_tanh_and_mul
        op = activation.ops.gelu_tanh_and_mul
        layer = activation.layers.GeluTanhAndMul()
    elif activation_name == "fatrelu":
        threshold = random.uniform(0, 1)
        torch_fn = lambda x: fatrelu_and_mul(x, threshold)
        fn = lambda out, x: activation.fatrelu_and_mul(out, x, threshold)
        op = activation.ops.fatrelu_and_mul
        layer = activation.layers.FatreluAndMul(threshold)
        args = (threshold,)

    if backward:
        backward_check(torch_fn, op, layer, x, args, compiled=compiled)
        return

    out_shape = x.shape[:-1] + (x.shape[-1] // 2,)
    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    out = fn(out, x)
    mod_out = layer(x)
    ref_out = torch_fn(x)

    # Keep the original exact comparison outside Metal, whose shaders compute
    # the activation and multiplication in FP32 before rounding once.
    atol = get_default_atol(out) if x.device.type == "mps" else 0.0
    rtol = get_default_rtol(out) if x.device.type == "mps" else 0.0
    torch.testing.assert_close(out, ref_out, atol=atol, rtol=rtol)
    torch.testing.assert_close(mod_out, ref_out, atol=atol, rtol=rtol)
    torch.testing.assert_close(mod_out, out, atol=0.0, rtol=0.0)

    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    if activation_name == "fatrelu":
        opcheck(op, (out, x, threshold))
    else:
        opcheck(op, (out, x))


@pytest.mark.parametrize("activation_name", ACT_AND_MUL_NAMES)
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("d", D)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_act_and_mul(
    activation_name: str,
    num_tokens: int,
    d: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    act_and_mul_check(activation_name, num_tokens, d, dtype, seed, device)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("activation_name", ACT_AND_MUL_NAMES)
@torch.inference_mode()
def test_act_and_mul_ci(activation_name: str) -> None:
    act_and_mul_check(
        activation_name,
        num_tokens=7,
        d=512,
        dtype=torch.half,
        seed=0,
        device=DEVICES[0],
    )


ACTIVATION_FNS = [
    (
        gelu_fast,
        activation.gelu_fast,
        activation.ops.gelu_fast,
        activation.layers.FastGELU,
    ),
    (
        gelu_new,
        activation.gelu_new,
        activation.ops.gelu_new,
        activation.layers.NewGELU,
    ),
    (
        gelu_quick,
        activation.gelu_quick,
        activation.ops.gelu_quick,
        activation.layers.QuickGELU,
    ),
    (
        gelu_tanh,
        activation.gelu_tanh,
        activation.ops.gelu_tanh,
        activation.layers.GeluTanh,
    ),
    (
        silu,
        activation.silu,
        activation.ops.silu,
        activation.layers.Silu,
    ),
    (
        gelu,
        activation.gelu,
        activation.ops.gelu,
        activation.layers.Gelu,
    ),
]


def activation_check(
    activation_fns,
    num_tokens: int,
    d: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
    *,
    backward: bool = False,
    compiled: bool = False,
) -> None:
    torch.manual_seed(seed)
    x = torch.randn(num_tokens, d, dtype=dtype, device=device)
    torch_fn, fn, op, cls = activation_fns
    layer = cls()
    if backward:
        backward_check(torch_fn, op, layer, x, compiled=compiled)
        return

    out = fn(torch.empty_like(x), x)
    layer_out = layer(x)
    ref_out = torch_fn(x)
    torch.testing.assert_close(
        out, ref_out, atol=get_default_atol(out), rtol=get_default_rtol(out)
    )
    torch.testing.assert_close(
        out, layer_out, atol=get_default_atol(out), rtol=get_default_rtol(out)
    )

    out = torch.empty_like(x)
    opcheck(op, (out, x))


@pytest.mark.parametrize("activation_fns", ACTIVATION_FNS)
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("d", D)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_activation(
    activation_fns,
    num_tokens: int,
    d: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    activation_check(activation_fns, num_tokens, d, dtype, seed, device)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("activation_fns", ACTIVATION_FNS)
@torch.inference_mode()
def test_activation_ci(activation_fns) -> None:
    activation_check(
        activation_fns,
        num_tokens=7,
        d=512,
        dtype=torch.half,
        seed=0,
        device=DEVICES[0],
    )


# The shapes above are all vector-width multiples over naturally aligned
# storage; these are neither, so a vectorized backend must take its scalar path.
@pytest.mark.parametrize("d", [1, 13, 4097])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_act_and_mul_unaligned(d: int, dtype: torch.dtype, device: str) -> None:
    torch.manual_seed(0)
    num_tokens = 5
    base = torch.randn(num_tokens * 2 * d + 1, dtype=dtype, device=device)
    x = base[1:].view(num_tokens, 2 * d)

    out = torch.empty(num_tokens, d, dtype=dtype, device=device)
    out = activation.silu_and_mul(out, x)

    atol = get_default_atol(out) if x.device.type == "mps" else 0.0
    rtol = get_default_rtol(out) if x.device.type == "mps" else 0.0
    torch.testing.assert_close(out, silu_and_mul(x), atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0, 128), (3, 0)])
@torch.inference_mode()
def test_empty_input(dtype: torch.dtype, device: str, shape) -> None:
    x = torch.empty(shape, dtype=dtype, device=device)
    gated_shape = shape[:-1] + (shape[-1] // 2,)

    assert activation.silu_and_mul(torch.empty(gated_shape, dtype=dtype, device=device), x).shape == gated_shape
    assert activation.silu(torch.empty_like(x), x).shape == shape
    assert activation.fatrelu_and_mul(torch.empty(gated_shape, dtype=dtype, device=device), x, 0.0).shape == gated_shape
    # An invalid (empty grid) launch is only reported by the next kernel launch.
    torch.ones(1, device=device).add_(1).cpu()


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


# Version 2: functional operators and registered autograd.
def backward_check(torch_fn, op, layer, x, args=(), *, compiled=False):
    name = op.__name__
    forward_op = getattr(activation.ops, f"{name}_forward")
    backward_op = getattr(activation.ops, f"{name}_backward")

    x = x.detach().requires_grad_(True)
    ref_x = x.detach().clone().requires_grad_(True)
    if compiled:
        layer = torch.compile(layer, backend="aot_eager", fullgraph=True)

    out = layer(x)
    ref_out = torch_fn(ref_x)
    torch.testing.assert_close(
        out, ref_out, atol=get_default_atol(out), rtol=get_default_rtol(out)
    )

    grad = torch.randn_like(out)
    # Fast/New GELU use the analytical tanh-GELU derivative in FP32.
    if name in ("gelu_fast", "gelu_new"):
        grad_ref = F.gelu(ref_x.float(), approximate="tanh").to(ref_x.dtype)
    else:
        grad_ref = ref_out
    (ref_dx,) = torch.autograd.grad(grad_ref, ref_x, grad)
    (dx,) = torch.autograd.grad(out, x, grad)
    torch.testing.assert_close(
        dx, ref_dx, atol=get_default_atol(dx), rtol=get_default_rtol(dx)
    )

    with torch.no_grad():
        direct_dx = backward_op(grad, x.detach(), *args)
    torch.testing.assert_close(direct_dx, dx, atol=0.0, rtol=0.0)

    # Use the same repository helper as the original mutable-op tests.
    if not compiled:
        opcheck(forward_op, (x, *args))
        opcheck(backward_op, (grad.detach(), x.detach(), *args))


@pytest.mark.parametrize("activation_name", ACT_AND_MUL_NAMES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_act_and_mul_backward(activation_name: str, dtype: torch.dtype, device: str) -> None:
    act_and_mul_check(activation_name, 7, 512, dtype, 0, device, backward=True)


@pytest.mark.parametrize("activation_fns", ACTIVATION_FNS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_activation_backward(activation_fns, dtype: torch.dtype, device: str) -> None:
    activation_check(activation_fns, 7, 512, dtype, 0, device, backward=True)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("activation_name", ACT_AND_MUL_NAMES)
def test_act_and_mul_backward_ci(activation_name: str) -> None:
    act_and_mul_check(activation_name, 7, 512, torch.half, 0, DEVICES[0], backward=True)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("activation_fns", ACTIVATION_FNS)
def test_activation_backward_ci(activation_fns) -> None:
    activation_check(activation_fns, 7, 512, torch.half, 0, DEVICES[0], backward=True)


@pytest.mark.parametrize("device", DEVICES)
def test_backward_compile(device: str) -> None:
    act_and_mul_check("silu_and_mul", 7, 13, torch.float, 0, device, backward=True, compiled=True)
    activation_check(ACTIVATION_FNS[4], 7, 13, torch.float, 0, device, backward=True, compiled=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0, 128), (3, 0), (3, 26)])
def test_backward_noncontiguous_or_empty(device: str, shape) -> None:
    x = torch.randn(shape[::-1], dtype=torch.float, device=device).transpose(0, 1)
    backward_check(silu_and_mul, activation.ops.silu_and_mul, activation.layers.SiluAndMul(), x)
