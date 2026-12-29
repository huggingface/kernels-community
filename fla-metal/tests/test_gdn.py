import kernels
import pytest
import torch

pytestmark = [
    pytest.mark.kernels_ci,
    pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Metal"),
]


@pytest.mark.parametrize(
    "dtype,heads,normalize",
    [(torch.float32, 2, False), (torch.bfloat16, 4, True), (torch.float16, 2, True)],
)
def test_prefill_decode(dtype, heads, normalize):
    layers = kernels.get_kernel("kernels-community/fla-metal", version=1).layers
    torch.manual_seed(17)
    q, k = torch.randn(2, 2, 67, 2, 128, dtype=dtype).unbind()
    k = k / 12
    v = torch.randn(2, 67, heads, 48, dtype=dtype)
    g = -torch.rand(2, 67, heads)
    beta = torch.rand_like(g)
    initial = torch.randn(2, heads, 128, 48) * 0.1
    state = initial
    expected = []
    for x, y, z, gate, weight in zip(
        *(a.float().unbind(1) for a in (q, k, v, g, beta))
    ):
        if normalize:
            x = x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
            y = y * torch.rsqrt(y.square().sum(-1, keepdim=True) + 1e-6)
        x, y = (a.repeat_interleave(heads // 2, dim=1).unsqueeze(-1) for a in (x, y))
        state = state * gate.exp()[..., None, None]
        error = z - (state * y).sum(-2)
        state = state + y * (error * weight[..., None]).unsqueeze(-2)
        expected.append((state * x).sum(-2) / 128**0.5)
    args = [a.to("mps") for a in (q, k, v, g, beta)]
    cached = initial.to("mps")
    outputs = []
    for op, sl in [
        (layers.chunk_gated_delta_rule(), slice(None, -1)),
        (layers.recurrent_gated_delta_rule(), slice(-1, None)),
    ]:
        out, cached = op(
            *(a[:, sl] for a in args),
            initial_state=cached,
            output_final_state=True,
            use_qk_l2norm_in_kernel=normalize,
        )
        outputs.append(out.cpu())
    torch.testing.assert_close(cached.cpu(), state, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(
        torch.cat(outputs, 1),
        torch.stack(expected, 1).to(dtype),
        atol=1e-4,
        rtol=0.01 if dtype == torch.bfloat16 else 0.001,
    )


def test_limits():
    op = kernels.get_kernel(
        "kernels-community/fla-metal", version=1
    ).layers.chunk_gated_delta_rule()
    x = torch.ones(1, 1, 1, 128, device="mps")
    gate = x[..., 0]
    with pytest.raises(NotImplementedError):
        op(x, x, x, gate, gate, cu_seqlens=torch.tensor([0, 1]))
    with pytest.raises(ValueError):
        op(x, x, x[..., :0], gate, gate)
    out, state = op(x, x, x, gate, gate, use_qk_l2norm_in_kernel=True)
    assert state is None
    torch.testing.assert_close(out.cpu(), torch.full_like(out.cpu(), 128**-0.5))


@pytest.mark.parametrize("length", [31, 32, 33, 1025])
@torch.inference_mode()
def test_tensorops(length):
    layers = kernels.get_kernel("kernels-community/fla-metal", version=1).layers
    torch.manual_seed(length)
    q, k = torch.randn(2, 2, length, 2, 128, device="mps").unbind()
    v = torch.randn(2, length, 4, 64, device="mps")
    g = -torch.rand(2, length, 4, device="mps") * 0.01
    g[:, 16::32] = -20
    beta = torch.rand_like(g)
    state = torch.randn(2, 4, 128, 64, device="mps")
    inputs = (q, k, v, g, beta)
    kwargs = dict(
        initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    ref = layers.recurrent_gated_delta_rule()(*inputs, **kwargs)
    fn = layers.tensorops_gated_delta_rule()
    if length == 33:
        fn = torch.compile(fn, fullgraph=True)
    actual = fn(*inputs, **kwargs)
    for x, y in zip(actual, ref):
        torch.testing.assert_close(x, y, atol=2e-5, rtol=1e-4)


def test_mixed_devices():
    layers = kernels.get_kernel("kernels-community/fla-metal", version=1).layers
    q = torch.ones(1, 1, 1, 128, device="mps")
    with pytest.raises(ValueError, match="colocated"):
        layers.chunk_gated_delta_rule()(q, q, q, q[..., 0].cpu(), q[..., 0])


@pytest.mark.parametrize("width", [32, 64, 96])
def test_key_width(width):
    op = kernels.get_kernel(
        "kernels-community/fla-metal", version=1
    ).layers.chunk_gated_delta_rule()
    q, k = torch.randn(2, 1, 35, 2, width).unbind()
    v = torch.randn(1, 35, 4, width * 2)
    g = -torch.rand(1, 35, 4)
    args = (q, k, v, g, 2 * torch.rand_like(g))
    kwargs = dict(output_final_state=True, use_qk_l2norm_in_kernel=True)
    expected = op(*args, **kwargs)
    actual = op(*(a.to("mps") for a in args), **kwargs)
    for x, y in zip(actual, expected):
        torch.testing.assert_close(x.cpu(), y, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("tensorops", [False, True])
def test_storage_offsets(tensorops):
    layers = kernels.get_kernel("kernels-community/fla-metal", version=1).layers
    op = (
        layers.tensorops_gated_delta_rule
        if tensorops
        else layers.chunk_gated_delta_rule
    )()
    # These contiguous views retain nonzero offsets even after contiguous().
    q, k, v = torch.randn(3, 1, 36, 2, 128, device="mps")[:, :, 1:].unbind()
    g, beta = (-torch.rand(2, 1, 36, 2, device="mps"))[:, :, 1:].unbind()
    beta.abs_()
    initial = torch.randn(2, 1, 2, 128, 128, device="mps")[1]
    args = (q, k, v, g, beta, initial)
    assert all(x.is_contiguous() and x.storage_offset() for x in args)

    def run(q, k, v, g, beta, state):
        return op(
            q,
            k,
            v,
            g,
            beta,
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )

    expected = run(*(x.clone() for x in args))
    actual = run(*args)
    for x, y in zip(actual, expected):
        torch.testing.assert_close(x, y)
