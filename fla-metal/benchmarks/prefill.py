import torch
import kernels
import time
import statistics

m = kernels.get_kernel("kernels-community/fla-metal", version=1)
torch.manual_seed(42)


@torch.inference_mode()
def test(b, t, h, hv):
    q, k = torch.randn(2, b, t, h, 128, device="mps").unbind()
    v = torch.randn(b, t, hv, 128, device="mps")
    g = -torch.rand(b, t, hv, device="mps") * 0.02
    beta = torch.rand_like(g)
    s = torch.randn(b, hv, 128, 128, device="mps") * 0.1

    def run(fn):
        times = []
        for _ in range(6):
            torch.mps.synchronize()
            start = time.perf_counter()
            o, state = fn(
                q,
                k,
                v,
                g,
                beta,
                initial_state=s,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            torch.mps.synchronize()
            times.append(1000 * (time.perf_counter() - start))
        return o, state, statistics.median(times[1:])

    a, x, r = run(m.layers.recurrent_gated_delta_rule())
    c, y, p = run(m.layers.tensorops_gated_delta_rule())
    print(
        b,
        t,
        h,
        hv,
        r,
        p,
        (a - c).abs().max().item(),
        (x - y).abs().max().item(),
        flush=True,
    )
    torch.testing.assert_close(a, c, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(x, y, atol=2e-5, rtol=1e-4)


print(
    "batch tokens heads value_heads recurrent_ms tensorops_ms output_error state_error"
)
for args in [
    (1, 129, 2, 4),
    (1, 512, 16, 16),
    (1, 2048, 16, 16),
    (1, 8192, 16, 16),
    (1, 32768, 16, 16),
    (2, 4097, 16, 32),
    (4, 8192, 16, 32),
]:
    test(*args)
