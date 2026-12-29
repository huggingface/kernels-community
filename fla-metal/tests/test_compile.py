import kernels
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="requires Metal"
)


@pytest.mark.parametrize("kda", [False, True])
@torch.inference_mode()
def test_compile(kda):
    layers = kernels.get_kernel("kernels-community/fla-metal", version=1).layers
    pre, dec = (
        (layers.chunk_kimi_delta_attention, layers.recurrent_kimi_delta_attention)
        if kda
        else (layers.chunk_gated_delta_rule, layers.recurrent_gated_delta_rule)
    )
    pre, dec = pre(), dec()
    norm = layers.FusedRMSNormGated()
    norm.activation = "sigmoid" if kda else "silu"
    norm.variance_epsilon = 1e-6
    norm.register_buffer("weight", torch.randn(128))

    def run(q, k, v, g, beta):
        a, s = pre(
            q[:, :-1],
            k[:, :-1],
            v[:, :-1],
            g[:, :-1],
            beta[:, :-1],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        b, s = dec(
            q[:, -1:], k[:, -1:], v[:, -1:], g[:, -1:], beta[:, -1:], s, True, True
        )
        return norm(torch.cat([a, b], 1), v), s

    compiled = torch.compile(run, fullgraph=True)
    torch.manual_seed(1)
    q, k, v = torch.randn(3, 1, 34, 2, 128).unbind()
    args = (
        q,
        k,
        v,
        -torch.rand_like(q if kda else q[..., 0]),
        torch.rand_like(q[..., 0]),
    )
    expected = run(*args)
    for device in ("mps", "cpu"):
        norm.to(device)
        actual = compiled(*(a.to(device) for a in args))
        for x, y in zip(actual, expected):
            torch.testing.assert_close(x.cpu(), y, atol=2e-5, rtol=1e-4)
