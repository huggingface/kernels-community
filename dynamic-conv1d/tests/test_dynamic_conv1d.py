import pytest
import torch
import torch.nn.functional as F

import kernels

dynamic_conv1d = kernels.get_kernel("kernels-community/dynamic-conv1d", version=1)

# ROCm GPUs are "cuda" devices in PyTorch
DEVICE = "xpu" if torch.xpu.is_available() else "cuda"
# The kernel's tile length: packed sequences start on and around its edges
BLOCK_T = 32
# (output, gradients) tolerances against float32 math: the output is float32, the gradients are rounded to the
# inputs' dtype
TOLERANCES = {
    torch.float32: (dict(rtol=1e-5, atol=1e-5), dict(rtol=1e-4, atol=1e-4)),
    torch.bfloat16: (dict(rtol=1e-4, atol=1e-4), dict(rtol=1.6e-2, atol=1e-2)),
}


def reference(hidden_states, static_weight, dynamic_weights, seq_idx=None):
    """transformers' `dynamic_causal_conv1d_forward` (Inkling 2), without a cache."""
    batch_size, seq_len, channels = hidden_states.shape
    num_heads, kernel_size = dynamic_weights.shape[-2:]
    weights = static_weight.float().T.view(
        num_heads, -1, kernel_size
    ) + dynamic_weights.float().unsqueeze(-2)
    context = F.pad(hidden_states.transpose(1, 2), (kernel_size - 1, 0))
    windows = (
        context.unfold(-1, kernel_size, 1)
        .flip(-1)
        .transpose(1, 2)
        .reshape(*weights.shape)
    )
    if seq_idx is not None:
        context_seq_idx = torch.cat(
            [seq_idx[:, :1].expand(-1, kernel_size - 1), seq_idx], dim=1
        )
        window_seq_idx = context_seq_idx.unfold(-1, kernel_size, 1).flip(-1)
        windows = windows * (window_seq_idx == seq_idx[..., None])[:, :, None, None, :]
    return (windows * weights).sum(-1).reshape(batch_size, seq_len, channels)


LAYER = dynamic_conv1d.layers.dynamic_causal_conv1d_forward()


def kernel(hidden_states, static_weight, dynamic_weights, seq_idx=None, cache=None):
    return LAYER(
        hidden_states, static_weight, dynamic_weights, cache, 0, seq_idx=seq_idx
    )


def inputs(batch_size, seq_len, num_heads, head_dim, kernel_size, dtype=torch.float32):
    channels = num_heads * head_dim
    shapes = (
        (batch_size, seq_len, channels),
        (kernel_size, channels),
        (batch_size, seq_len, num_heads, kernel_size),
    )
    return tuple(torch.randn(shape, device=DEVICE, dtype=dtype) for shape in shapes)


def packed_seq_idx(batch_size, seq_len):
    """Sequence ids of random packed rows, whose sequences also start just before, on and after the tile edges."""
    starts = torch.rand(batch_size, seq_len, device=DEVICE) < 0.1
    for edge in range(BLOCK_T, seq_len, BLOCK_T):
        starts[:, edge - 1 : edge + 2] = True
    starts[:, 0] = False
    return starts.cumsum(1)


def forward_backward(fn, tensors, grad, **kwargs):
    """Output and the gradients of every input."""
    leaves = [t.clone().requires_grad_() for t in tensors]
    out = fn(*leaves, **kwargs)
    return out, torch.autograd.grad(out, leaves, grad)


def assert_same(got, want, dtype=torch.float32):
    """Same output and gradients, `got`'s gradients being in `dtype` and `want`'s possibly in float32."""
    (out, grads), (want_out, want_grads) = got, want
    out_tol, grad_tol = TOLERANCES[dtype]
    torch.testing.assert_close(out, want_out, **out_tol)
    for name, g, w in zip(
        ("hidden_states", "static_weight", "dynamic_weights"), grads, want_grads
    ):
        assert g.dtype == dtype, f"grad of {name} is {g.dtype}"
        torch.testing.assert_close(
            g.float(), w.float(), **grad_tol, msg=lambda m, name=name: f"grad of {name}: {m}"
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("packed", [False, True], ids=["plain", "packed"])
@pytest.mark.parametrize(
    "batch_size, seq_len, num_heads, head_dim, kernel_size",
    [
        pytest.param(1, 1, 2, 8, 4, id="one-token"),
        pytest.param(
            3,
            77,
            8,
            24,
            3,
            id="odd-head-dim-partial-tile",
            marks=pytest.mark.kernels_ci,
        ),
        pytest.param(2, 513, 2, 128, 5, id="many-tiles"),
    ],
)
def test_matches_reference(
    batch_size, seq_len, num_heads, head_dim, kernel_size, packed, dtype
):
    torch.manual_seed(0)
    tensors = inputs(batch_size, seq_len, num_heads, head_dim, kernel_size, dtype)
    grad = torch.randn(tensors[0].shape, device=DEVICE)
    seq_idx = packed_seq_idx(batch_size, seq_len) if packed else None
    # bf16 against float32 math: the reference's own bf16 gradients are summed in bf16, the kernel's in float32
    assert_same(
        forward_backward(kernel, tensors, grad, seq_idx=seq_idx),
        forward_backward(reference, [t.float() for t in tensors], grad, seq_idx=seq_idx),
        dtype,
    )


@pytest.mark.kernels_ci
def test_packed_equals_separate():
    """
    Sequences packed into one row, one of them shorter than the kernel, give the outputs and gradients of running each
    on its own.
    """
    torch.manual_seed(0)
    lengths, num_heads, head_dim, kernel_size = (45, 2, 38), 4, 32, 4
    tensors = inputs(1, sum(lengths), num_heads, head_dim, kernel_size)
    grad = torch.randn_like(tensors[0])
    seq_idx = torch.repeat_interleave(
        torch.arange(len(lengths), device=DEVICE), torch.tensor(lengths, device=DEVICE)
    )[None]
    # Each sequence on its own, scattered back to its packed positions, the static weight's gradients summed
    x, static, dyn = tensors
    parts = [
        forward_backward(kernel, (x_part, static, dyn_part), grad_part)
        for x_part, dyn_part, grad_part in zip(*(t.split(lengths, 1) for t in (x, dyn, grad)))
    ]
    grads = [part_grads for _, part_grads in parts]
    want = (
        torch.cat([out for out, _ in parts], 1),
        (torch.cat([g[0] for g in grads], 1), sum(g[1] for g in grads), torch.cat([g[2] for g in grads], 1)),
    )
    assert_same(forward_backward(kernel, tensors, grad, seq_idx=seq_idx), want)


class ConvStateCache:
    """The conv state handling of transformers' `LinearAttentionLayer.update_conv_state`, for one layer."""

    def __init__(self):
        self.conv_state = None

    def update_conv_state(self, conv_states, layer_idx, state_idx=0, conv_kernel_size=None):
        if self.conv_state is None:
            full = F.pad(conv_states, (max(conv_kernel_size - conv_states.shape[-1], 0), 0))
            self.conv_state = full[..., -conv_kernel_size:].clone()
        else:
            full = torch.cat([self.conv_state, conv_states], dim=-1)
            # Copied into place, keeping the static address
            self.conv_state.copy_(full[..., -conv_kernel_size:])
        return full


@pytest.mark.kernels_ci
@pytest.mark.parametrize("prefill_len", [2, 37], ids=["prefill-shorter-than-kernel", "prefill"])
def test_decode_with_cache(prefill_len):
    """A prefill, then decoding a token at a time from the conv state, gives the outputs of one run over everything."""
    torch.manual_seed(0)
    batch_size, seq_len, num_heads, head_dim, kernel_size = 2, 45, 4, 16, 4
    x, static, dyn = inputs(batch_size, seq_len, num_heads, head_dim, kernel_size)
    cache = ConvStateCache()
    chunks = [slice(0, prefill_len)] + [slice(t, t + 1) for t in range(prefill_len, seq_len)]
    with torch.no_grad():
        out = torch.cat([kernel(x[:, c], static, dyn[:, c], cache=cache) for c in chunks], 1)
    torch.testing.assert_close(out, reference(x, static, dyn), **TOLERANCES[torch.float32][0])


@pytest.mark.kernels_ci
@pytest.mark.parametrize("packed", [False, True], ids=["plain", "packed"])
def test_torch_compile(packed):
    """
    The layer compiles into one graph (`fullgraph=True` raises on any graph break) with the eager outputs and
    gradients. Both lengths run in one test so that the second one checks the first graph is reused, not recompiled.
    """
    torch.compiler.reset()
    compiled = torch.compile(kernel, fullgraph=True, dynamic=True)
    for i, seq_len in enumerate((77, 130)):
        torch.manual_seed(seq_len)
        tensors = inputs(2, seq_len, 4, 24, 4, torch.bfloat16)
        grad = torch.randn(tensors[0].shape, device=DEVICE)
        seq_idx = packed_seq_idx(2, seq_len) if packed else None
        with torch.compiler.set_stance("fail_on_recompile" if i else "default"):
            got = forward_backward(compiled, tensors, grad, seq_idx=seq_idx)
        assert_same(got, forward_backward(kernel, tensors, grad, seq_idx=seq_idx), torch.bfloat16)


@pytest.mark.kernels_ci
def test_torch_compile_decode():
    """Prefill, then decode token by token through one compiled graph, as in eager."""
    torch.compiler.reset()
    compiled = torch.compile(kernel, fullgraph=True)
    torch.manual_seed(0)
    x, static, dyn = inputs(2, 20, 4, 24, 4, torch.bfloat16)
    eager_cache, compiled_cache = ConvStateCache(), ConvStateCache()
    with torch.no_grad():
        want = [kernel(x[:, :16], static, dyn[:, :16], cache=eager_cache)]
        got = [kernel(x[:, :16], static, dyn[:, :16], cache=compiled_cache)]
        for t in range(16, 20):
            want.append(kernel(x[:, t : t + 1], static, dyn[:, t : t + 1], cache=eager_cache))
            with torch.compiler.set_stance("fail_on_recompile" if t > 16 else "default"):
                got.append(compiled(x[:, t : t + 1], static, dyn[:, t : t + 1], cache=compiled_cache))
    torch.testing.assert_close(torch.cat(got, 1), torch.cat(want, 1), **TOLERANCES[torch.bfloat16][0])
    torch.testing.assert_close(torch.cat(got, 1), reference(x, static, dyn), **TOLERANCES[torch.bfloat16][0])
