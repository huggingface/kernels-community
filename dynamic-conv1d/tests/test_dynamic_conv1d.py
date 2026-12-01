import pytest
import torch
import torch.nn.functional as F

import kernels

dynamic_conv1d = kernels.get_kernel("kernels-community/dynamic-conv1d", version=1)

# ROCm GPUs are "cuda" devices in PyTorch
DEVICE = "xpu" if torch.xpu.is_available() else "cuda"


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


def kernel(hidden_states, static_weight, dynamic_weights, seq_idx=None):
    layer = dynamic_conv1d.layers.dynamic_causal_conv1d_forward()
    return layer(
        hidden_states, static_weight, dynamic_weights, None, 0, seq_idx=seq_idx
    )


def inputs(batch_size, seq_len, num_heads, head_dim, kernel_size):
    channels = num_heads * head_dim
    return (
        torch.randn(batch_size, seq_len, channels, device=DEVICE),
        torch.randn(kernel_size, channels, device=DEVICE),
        torch.randn(batch_size, seq_len, num_heads, kernel_size, device=DEVICE),
    )


def forward_backward(fn, tensors, grad, **kwargs):
    """Output and the gradients of every input."""
    leaves = [t.clone().requires_grad_() for t in tensors]
    out = fn(*leaves, **kwargs)
    return out, torch.autograd.grad(out, leaves, grad)


def assert_same(got, want):
    (out, grads), (want_out, want_grads) = got, want
    torch.testing.assert_close(out, want_out, rtol=1e-5, atol=1e-5)
    for name, g, w in zip(
        ("hidden_states", "static_weight", "dynamic_weights"), grads, want_grads
    ):
        torch.testing.assert_close(
            g, w, rtol=1e-4, atol=1e-4, msg=lambda m, name=name: f"grad of {name}: {m}"
        )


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
    batch_size, seq_len, num_heads, head_dim, kernel_size, packed
):
    torch.manual_seed(0)
    tensors = inputs(batch_size, seq_len, num_heads, head_dim, kernel_size)
    grad = torch.randn_like(tensors[0])
    seq_idx = None
    if packed:
        # sequences start at random tokens, inside tiles and on their edges
        starts = torch.rand(batch_size, seq_len, device=DEVICE) < 0.1
        starts[:, 0] = False
        seq_idx = starts.cumsum(1).int()
    assert_same(
        forward_backward(kernel, tensors, grad, seq_idx=seq_idx),
        forward_backward(reference, tensors, grad, seq_idx=seq_idx),
    )


@pytest.mark.kernels_ci
def test_packed_equals_separate():
    """Two sequences packed into one row give the outputs and gradients of running each on its own."""
    torch.manual_seed(0)
    lengths, num_heads, head_dim, kernel_size = (45, 38), 4, 32, 4
    x, static, dyn = inputs(1, sum(lengths), num_heads, head_dim, kernel_size)
    grad = torch.randn_like(x)
    seq_idx = torch.repeat_interleave(
        torch.arange(2, device=DEVICE), torch.tensor(lengths, device=DEVICE)
    )[None].int()
    packed_out, (packed_dx, packed_dw, packed_ddyn) = forward_backward(
        kernel, (x, static, dyn), grad, seq_idx=seq_idx
    )

    dw = torch.zeros_like(static)
    for part in torch.arange(sum(lengths), device=DEVICE).split(lengths):
        out, (dx, dw_part, ddyn) = forward_backward(
            kernel, (x[:, part], static, dyn[:, part]), grad[:, part]
        )
        torch.testing.assert_close(packed_out[:, part], out, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(packed_dx[:, part], dx, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(packed_ddyn[:, part], ddyn, rtol=1e-5, atol=1e-5)
        dw += dw_part
    torch.testing.assert_close(packed_dw, dw, rtol=1e-4, atol=1e-4)


@pytest.mark.kernels_ci
def test_history_rows():
    """
    `dynamic_causal_conv1d` reads `kernel_size - 1` rows before the tokens (zeros, or a cached conv state): its output
    and gradients, those of the history rows included, match a run over the history and the tokens together.
    """
    torch.manual_seed(0)
    num_heads, head_dim, kernel_size, seq_len = 4, 16, 4, 70
    history = kernel_size - 1
    x, static, dyn = inputs(1, history + seq_len, num_heads, head_dim, kernel_size)
    dyn[:, :history] = 0  # the history rows' own taps don't enter the tokens' outputs
    grad = torch.randn(1, seq_len, num_heads * head_dim, device=DEVICE)

    out, (dx, dw, ddyn) = forward_backward(
        lambda x, s, d: dynamic_conv1d.dynamic_causal_conv1d(x, s, d[:, history:]),
        (x, static, dyn),
        grad,
    )
    want, (want_dx, want_dw, want_ddyn) = forward_backward(
        lambda x, s, d: reference(x, s, d)[:, history:], (x, static, dyn), grad
    )
    torch.testing.assert_close(out, want, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dx, want_dx, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dw, want_dw, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        ddyn[:, history:], want_ddyn[:, history:], rtol=1e-4, atol=1e-4
    )
