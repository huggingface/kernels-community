import pytest
import torch
import torch.nn.functional as F

import kernels

dynamic_conv1d = kernels.get_kernel("kernels-community/dynamic-conv1d", version=2)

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


FN = dynamic_conv1d.layers.dynamic_causal_conv1d_fn()
UPDATE = dynamic_conv1d.layers.dynamic_causal_conv1d_update()


def kernel(hidden_states, static_weight, dynamic_weights, seq_idx=None):
    """The prefill layer, in the reference's `(batch, seq_len, channels)` layout."""
    return FN(hidden_states.transpose(1, 2), static_weight, dynamic_weights, seq_idx=seq_idx)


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


@pytest.mark.kernels_ci
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("packed", [False, True], ids=["plain", "packed"])
def test_matches_reference(packed, dtype):
    """
    Odd head dim, several tiles with a partial last one, and the input channels-first after more history than the
    kernel reads, so that the input is read through its strides and the unread history gets zero gradients.
    """
    torch.manual_seed(0)
    batch_size, history, seq_len = 3, 5, 77
    tensors = inputs(batch_size, history + seq_len, 8, 24, 3, dtype)
    grad = torch.randn(batch_size, seq_len, 8 * 24, device=DEVICE)
    seq_idx = packed_seq_idx(batch_size, history + seq_len) if packed else None
    if packed:
        # The history counts as the first token's sequence
        seq_idx[:, :history] = seq_idx[:, history : history + 1]

    def with_history(x, static, dyn):
        tokens_seq_idx = None if seq_idx is None else seq_idx[:, history:]
        return FN(x.transpose(1, 2).contiguous(), static, dyn[:, history:], seq_idx=tokens_seq_idx)

    def full_reference(x, static, dyn):
        return reference(x.float(), static.float(), dyn.float(), seq_idx)[:, history:]

    # bf16 against float32 math: the reference's own bf16 gradients are summed in bf16, the kernel's in float32
    assert_same(
        forward_backward(with_history, tensors, grad),
        forward_backward(full_reference, [t.float() for t in tensors], grad),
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


def prefill_state(hidden_states, state_len):
    """The conv state after `hidden_states` (`(batch, seq_len, channels)`): its last `state_len` inputs, zero-padded."""
    return F.pad(hidden_states.transpose(1, 2), (state_len, 0))[..., -state_len:].clone()


def update(state, token, static_weight, dynamic_weights):
    """A decode step like transformers' cache does it: the token is appended to the state, which keeps its length."""
    context = torch.cat([state, token[..., None]], -1)
    return UPDATE(context, static_weight, dynamic_weights), context[..., 1:]


@pytest.mark.kernels_ci
def test_prefill_then_update():
    """
    A prefill shorter than the kernel, a prefill continuing from its conv state, then decoding a token at a time from
    a minimal (`kernel_size - 1`) state, gives the outputs of one run over everything. The update has no backward.
    """
    torch.manual_seed(0)
    x, static, dyn = inputs(2, 45, 4, 16, 4)
    state_len = 3
    with torch.no_grad():
        out = [kernel(x[:, :2], static, dyn[:, :2])]
        state = prefill_state(x[:, :2], state_len)
        out.append(FN(torch.cat([state, x[:, 2:20].transpose(1, 2)], -1), static, dyn[:, 2:20]))
        state = prefill_state(x[:, :20], state_len)
        for t in range(20, 45):
            y, state = update(state, x[:, t], static, dyn[:, t : t + 1])
            out.append(y)
    torch.testing.assert_close(torch.cat(out, 1), reference(x, static, dyn), **TOLERANCES[torch.float32][0])

    leaf = static.clone().requires_grad_()
    with pytest.raises(NotImplementedError, match="no backward"):
        UPDATE(torch.cat([state, x[:, -1, :, None]], -1), leaf, dyn[:, -1:]).sum().backward()


@pytest.mark.kernels_ci
@pytest.mark.parametrize("packed", [False, True], ids=["plain", "packed"])
def test_torch_compile(packed):
    """
    The prefill layer compiles into one graph (`fullgraph=True` raises on any graph break) with the eager outputs and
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
def test_torch_compile_update():
    """The update layer compiles into one graph, reused for every token."""
    torch.compiler.reset()
    compiled = torch.compile(UPDATE, fullgraph=True)
    torch.manual_seed(0)
    x, static, dyn = inputs(2, 20, 4, 24, 4, torch.bfloat16)
    state = prefill_state(x[:, :16], 4)
    with torch.no_grad():
        for t in range(16, 20):
            context = torch.cat([state, x[:, t, :, None]], -1)
            want = UPDATE(context, static, dyn[:, t : t + 1])
            with torch.compiler.set_stance("fail_on_recompile" if t > 16 else "default"):
                got = compiled(context, static, dyn[:, t : t + 1])
            torch.testing.assert_close(got, want, rtol=0, atol=0)
            state = context[..., 1:]
