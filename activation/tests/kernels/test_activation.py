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
NUM_TOKENS = [7, 83, 2048]
D = [512, 13824]
SEEDS = [0]


def _devices() -> list[str]:
    devices = []
    if torch.cuda.is_available():  # Includes ROCm.
        devices.extend(f"cuda:{i}" for i in range(min(torch.cuda.device_count(), 2)))
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        devices.extend(f"xpu:{i}" for i in range(min(torch.xpu.device_count(), 2)))
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices


# Do not load the GPU-only extension on CPU-only machines.
DEVICES = _devices() or [pytest.param(None, marks=pytest.mark.skip(reason="No supported accelerator"))]


@pytest.fixture(scope="module")
def activation():
    return kernels.get_kernel("kernels-community/activation", version=2)

def _check_dtype(device: str, dtype: torch.dtype) -> None:
    if dtype != torch.bfloat16:
        return
    device_type = torch.device(device).type
    if device_type == "cuda":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                pytest.skip("Device does not support BF16")
    elif device_type == "xpu":
        with torch.xpu.device(device):
            if not torch.xpu.is_bf16_supported():
                pytest.skip("Device does not support BF16")
    elif device_type == "mps" and not torch.backends.mps.is_macos_or_newer(14, 0):  # torch 2.10
        pytest.skip("MPS BF16 requires macOS 14 or newer")

def gelu_fast(x: torch.Tensor) -> torch.Tensor:
    f = x.float()
    return (0.5 * f * (1.0 + torch.tanh(f * 0.7978845608 * (1.0 + 0.044715 * f * f)))).to(x.dtype)

def gelu_new(x: torch.Tensor) -> torch.Tensor:
    c = math.sqrt(2.0 / math.pi)
    # Metal computes the entire activation in FP32 before storing it.
    f = x.float() if x.device.type == "mps" else x
    return (0.5 * f * (1.0 + torch.tanh(c * (f + 0.044715 * torch.pow(f, 3.0))))).to(x.dtype)

def gelu_quick(x: torch.Tensor) -> torch.Tensor:
    f = x.float()
    return (f * torch.sigmoid(1.702 * f)).to(x.dtype)

def fatrelu_and_mul(x: torch.Tensor, threshold: float) -> torch.Tensor:
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    # The native kernels compare in FP32, not against a rounded half/BF16 threshold.
    return torch.where(x1.float() > threshold, x1, 0.0) * x2

def _gate_input(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # CUDA/ROCm/XPU round the activation before multiplying; Metal rounds once.
    if x.device.type == "mps":
        x = x.float()
    d = x.shape[-1] // 2
    return x[..., :d], x[..., d:]

def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    a, b = _gate_input(x)
    return (F.silu(a) * b).to(x.dtype)

def mul_and_silu(x: torch.Tensor) -> torch.Tensor:
    a, b = _gate_input(x)
    return (a * F.silu(b)).to(x.dtype)

def gelu_and_mul(x: torch.Tensor, approximate: str) -> torch.Tensor:
    a, b = _gate_input(x)
    return (F.gelu(a, approximate=approximate) * b).to(x.dtype)

def gelu(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x)

def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")

def silu(x: torch.Tensor) -> torch.Tensor:
    return F.silu(x)


ACT_AND_MUL_NAMES = ["silu_and_mul", "mul_and_silu", "gelu", "gelu_tanh", "fatrelu"]
ACTIVATION_FNS = [
    (gelu_fast, "gelu_fast", "FastGELU"),
    (gelu_new, "gelu_new", "NewGELU"),
    (gelu_quick, "gelu_quick", "QuickGELU"),
    (gelu_tanh, "gelu_tanh", "GeluTanh"),
    (silu, "silu", "Silu"),
    (gelu, "gelu", "Gelu"),
]
GATED_FNS = [
    (silu_and_mul, "silu_and_mul", "SiluAndMul"),
    (mul_and_silu, "mul_and_silu", "MulAndSilu"),
    (lambda x: gelu_and_mul(x, "none"), "gelu_and_mul", "GeluAndMul"),
    (lambda x: gelu_and_mul(x, "tanh"), "gelu_tanh_and_mul", "GeluTanhAndMul"),
    (fatrelu_and_mul, "fatrelu_and_mul", "FatreluAndMul"),
]
ALL_FNS = ACTIVATION_FNS + GATED_FNS
GATED_OPS = {name for _, name, _ in GATED_FNS}


def _args(name: str, threshold: float = 0.5) -> tuple:
    return (threshold,) if name == "fatrelu_and_mul" else ()


def _assert_forward(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # Cross-device exp/erf/tanh and rounding need not be bitwise identical.
    torch.testing.assert_close(
        actual,
        expected,
        atol=max(get_default_atol(actual), 3e-6),
        rtol=max(get_default_rtol(actual), 3e-5),
    )


def _forward_check(activation, activation_fns, x, threshold=0.5):
    torch_fn, name, cls = activation_fns
    args = _args(name, threshold)
    shape = x.shape[:-1] + (x.shape[-1] // 2,) if name in GATED_OPS else x.shape
    out = torch.empty(shape, dtype=x.dtype, device=x.device)
    # Retain regression coverage for the original mutable API and public wrapper.
    fn = getattr(activation, name)
    op = getattr(activation.ops, name)
    legacy_out = fn(out, x, *args)
    forward_op = getattr(activation.ops, f"{name}_forward")
    layer = getattr(activation.layers, cls)(*args)
    ref_out = torch_fn(x, *args)

    functional_out = forward_op(x, *args)
    layer_out = layer(x)
    _assert_forward(legacy_out, ref_out)
    _assert_forward(functional_out, ref_out)
    torch.testing.assert_close(functional_out, legacy_out, atol=0, rtol=0)
    torch.testing.assert_close(layer_out, functional_out, atol=0, rtol=0)
    opcheck(op, (torch.empty_like(out), x, *args))


def act_and_mul_check(activation, activation_name, num_tokens, d, dtype, seed, device):
    _check_dtype(device, dtype)
    random.seed(seed)
    torch.manual_seed(seed)
    x = torch.randn(num_tokens, 2 * d, dtype=dtype, device=device)
    activation_fns = GATED_FNS[ACT_AND_MUL_NAMES.index(activation_name)]
    _forward_check(activation, activation_fns, x, threshold=random.uniform(0, 1))


@pytest.mark.parametrize("activation_name", ACT_AND_MUL_NAMES)
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("d", D)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_act_and_mul(activation, activation_name, num_tokens, d, dtype, seed, device):
    act_and_mul_check(activation, activation_name, num_tokens, d, dtype, seed, device)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("activation_name", ACT_AND_MUL_NAMES)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_act_and_mul_ci(activation, activation_name, device):
    act_and_mul_check(activation, activation_name, 7, 512, torch.half, 0, device)


def activation_check(activation, activation_fns, num_tokens, d, dtype, seed, device):
    _check_dtype(device, dtype)
    torch.manual_seed(seed)
    x = torch.randn(num_tokens, d, dtype=dtype, device=device)
    _forward_check(activation, activation_fns, x)


@pytest.mark.parametrize("activation_fns", ACTIVATION_FNS, ids=[name for _, name, _ in ACTIVATION_FNS])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("d", D)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_activation(activation, activation_fns, num_tokens, d, dtype, seed, device):
    activation_check(activation, activation_fns, num_tokens, d, dtype, seed, device)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("activation_fns", ACTIVATION_FNS, ids=[name for _, name, _ in ACTIVATION_FNS])
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_activation_ci(activation, activation_fns, device):
    activation_check(activation, activation_fns, 7, 512, torch.half, 0, device)


@pytest.mark.parametrize("d", [1, 13, 4097])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_act_and_mul_unaligned(activation, d, dtype, device):
    _check_dtype(device, dtype)
    torch.manual_seed(0)
    num_tokens = 5
    base = torch.randn(num_tokens * 2 * d + 1, dtype=dtype, device=device)
    x = base[1:].view(num_tokens, 2 * d)
    out = activation.silu_and_mul(torch.empty(num_tokens, d, dtype=dtype, device=device), x)
    _assert_forward(out, silu_and_mul(x))
    _assert_forward(activation.ops.silu_and_mul_forward(x), silu_and_mul(x))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0, 128), (3, 0)])
@torch.inference_mode()
def test_empty_input(activation, dtype, device, shape):
    _check_dtype(device, dtype)
    x = torch.empty(shape, dtype=dtype, device=device)
    gated_shape = shape[:-1] + (shape[-1] // 2,)
    assert activation.silu_and_mul(torch.empty(gated_shape, dtype=dtype, device=device), x).shape == gated_shape
    assert activation.silu(torch.empty_like(x), x).shape == shape
    assert activation.fatrelu_and_mul(torch.empty(gated_shape, dtype=dtype, device=device), x, 0.0).shape == gated_shape
    for _, name, cls in ALL_FNS:
        args = _args(name)
        expected = gated_shape if name in GATED_OPS else shape
        assert getattr(activation.ops, f"{name}_forward")(x, *args).shape == expected
        assert getattr(activation.layers, cls)(*args)(x).shape == expected
    # Surface asynchronous launch errors.
    torch.ones(1, device=device).add_(1).cpu()


@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16])
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_gelu_fast_rounding(activation, dtype, device):
    _check_dtype(device, dtype)
    torch.manual_seed(0)
    x = torch.randn(2048, 13824, dtype=dtype, device=device)
    out = activation.gelu_fast(torch.empty_like(x), x)
    rtol = {torch.half: 2**-10, torch.bfloat16: 2**-7}[dtype]
    torch.testing.assert_close(out, gelu_fast(x), atol=1e-5, rtol=rtol)
    torch.testing.assert_close(activation.ops.gelu_fast_forward(x), out, atol=0, rtol=0)


def _gradient_reference(torch_fn, name, x, args):
    # Fast/New GELU backward uses the analytical tanh-GELU derivative in FP32,
    # rather than differentiating the low-precision forward evaluation order.
    if name in ("gelu_fast", "gelu_new"):
        return F.gelu(x.float(), approximate="tanh").to(x.dtype)
    return torch_fn(x, *args)


def _assert_backward(actual, expected):
    atol, rtol = {
        torch.float: (3e-6, 3e-5),
        torch.half: (6e-3, 6e-3),
        torch.bfloat16: (4e-2, 4e-2),
    }[actual.dtype]
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def backward_check(activation, activation_fns, dtype, device, layout, compiled):
    _check_dtype(device, dtype)
    torch_fn, name, cls = activation_fns
    args = _args(name)
    torch.manual_seed(0)
    width = 26 if name in GATED_OPS else 13
    if layout == "contiguous":
        x = torch.randn(7, 512 * (2 if name in GATED_OPS else 1), dtype=dtype, device=device)
    elif layout == "noncontiguous":
        x = torch.randn(2, width, 3, dtype=dtype, device=device).transpose(-1, -2)
    elif layout == "offset":
        x = torch.randn(5 * width + 1, dtype=dtype, device=device)[1:].view(5, width)
    elif layout == "empty_tokens":
        x = torch.empty(0, width, dtype=dtype, device=device)
    elif layout == "empty_width":
        x = torch.empty(3, 0, dtype=dtype, device=device)
    else:
        raise ValueError(f"Unknown layout: {layout}")

    x = x.detach().requires_grad_(True)
    ref_x = x.detach().clone().requires_grad_(True)
    layer = getattr(activation.layers, cls)(*args).eval()
    if compiled:
        # Portable Dynamo + AOTAutograd check, including MPS. Native kernels
        # still execute on the real device; this is not an Inductor test.
        torch._dynamo.reset()
        layer = torch.compile(layer, backend="aot_eager", fullgraph=True)

    out = layer(x)
    ref_out = torch_fn(ref_x, *args)
    _assert_forward(out, ref_out)

    # Use nontrivial, noncontiguous upstream gradients instead of out.sum().
    grad = torch.randn((*out.shape, 2), dtype=dtype, device=device)[..., 0]
    ref_grad_out = _gradient_reference(torch_fn, name, ref_x, args)
    (expected_dx,) = torch.autograd.grad(ref_grad_out, ref_x, grad)
    out.backward(grad)
    assert x.grad is not None
    _assert_backward(x.grad, expected_dx)

    with torch.no_grad():
        backward_op = getattr(activation.ops, f"{name}_backward")
        direct_dx = backward_op(grad, x.detach(), *args)
    _assert_backward(direct_dx, expected_dx)
    torch.testing.assert_close(direct_dx, x.grad, atol=0, rtol=0)


@pytest.mark.parametrize("activation_fns", ALL_FNS, ids=[name for _, name, _ in ALL_FNS])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout", ["contiguous", "noncontiguous", "offset", "empty_tokens", "empty_width"])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_activation_backward(activation, activation_fns, dtype, device, layout, compiled):
    backward_check(activation, activation_fns, dtype, device, layout, compiled)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("activation_fns", ALL_FNS, ids=[name for _, name, _ in ALL_FNS])
@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16])
@pytest.mark.parametrize("device", DEVICES)
def test_activation_backward_ci(activation, activation_fns, dtype, device):
    backward_check(activation, activation_fns, dtype, device, "noncontiguous", False)


@pytest.mark.parametrize("activation_fns", ALL_FNS, ids=[name for _, name, _ in ALL_FNS])
@pytest.mark.parametrize("device", DEVICES)
def test_functional_opcheck(activation, activation_fns, device):
    _, name, cls = activation_fns
    args = _args(name)
    # Import/access layers to ensure _autograd.py has registered fake/autograd rules.
    getattr(activation.layers, cls)
    width = 64 if name in GATED_OPS else 32
    x = torch.randn(3, width, dtype=torch.float, device=device, requires_grad=True)
    forward_op = getattr(activation.ops, f"{name}_forward").default
    backward_op = getattr(activation.ops, f"{name}_backward").default
    torch.library.opcheck(forward_op, (x, *args))
    with torch.no_grad():
        grad = torch.randn_like(forward_op(x, *args))
    # First-order gradients only: do not ask opcheck to differentiate backward.
    torch.library.opcheck(backward_op, (grad, x.detach(), *args))


@pytest.mark.parametrize("activation_fns", GATED_FNS, ids=[name for _, name, _ in GATED_FNS])
@pytest.mark.parametrize("device", DEVICES)
def test_invalid_gated_width(activation, activation_fns, device):
    _, name, cls = activation_fns
    args = _args(name)
    x = torch.empty(3, 13, dtype=torch.float, device=device)
    with pytest.raises(RuntimeError, match="even"):
        getattr(activation.layers, cls)(*args)(x)
