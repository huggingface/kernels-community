"""Exercise the linked loop through the public dense GEMM."""

import pytest
import torch

from utils import TEST_DEVICE, finegrained_kernels, internals


@pytest.mark.skipif(
    not (internals.compat.is_sm10x() and internals.compat.is_triton_greater_or_equal("3.9")),
    reason="the linked loop is tuned on Blackwell with Triton 3.9+",
)
@pytest.mark.parametrize(("m", "bm"), ((1, 16), (256, 32), (16, 64), (256, 128)))
@pytest.mark.parametrize("stages", (2, 3, 4))
def test_dense_linked_gluon_loop(monkeypatch, m, bm, stages):
    tuner = internals.matmul.full_precision_matmul_2d_kernel
    config = next(
        c for c in tuner.configs
        if c.kwargs.get("GLUON_K_LOOP") and c.kwargs["BLOCK_SIZE_M"] == bm and c.num_stages == stages
    )
    monkeypatch.setattr(tuner, "configs", [config])
    # Supply both a row tail and a single-trip K loop across the parametrized cases.
    k = 64 if m == 1 else 256
    a = torch.randn((m, k), device=TEST_DEVICE, dtype=torch.bfloat16)
    b = torch.randn((128, k), device=TEST_DEVICE, dtype=torch.bfloat16)
    bias = torch.randn(128, device=TEST_DEVICE, dtype=torch.bfloat16)
    out = finegrained_kernels.matmul_2d(a, b, bias=bias, output_dtype=torch.float32)
    ref = a.float() @ b.float().T + bias.float()
    torch.testing.assert_close(out, ref, rtol=5e-5, atol=5e-5)
