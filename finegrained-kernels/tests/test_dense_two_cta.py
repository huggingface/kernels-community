"""Check the native two-CTA dense GEMM through the public operator."""

import pytest
import torch

from utils import TEST_DEVICE, finegrained_kernels, internals


@pytest.mark.skipif(
    not internals.pruning.dense.supports_dense_two_cta(),
    reason="requires datacenter Blackwell and the calibrated Triton build",
)
@pytest.mark.parametrize("n", (128, 129))
def test_dense_two_cta(monkeypatch, n):
    tuner = internals.matmul.full_precision_matmul_2d_kernel
    config = next(
        c for c in tuner.configs
        if c.num_ctas == 2 and c.kwargs["BLOCK_SIZE_N"] == 128 and c.kwargs["BLOCK_SIZE_K"] == 64
    )
    monkeypatch.setattr(tuner, "configs", [config])
    a = torch.randint(-8, 9, (257, 256), device=TEST_DEVICE).to(torch.bfloat16) / 16
    b = torch.randint(-8, 9, (n, 256), device=TEST_DEVICE).to(torch.bfloat16) / 16
    bias = torch.randint(-8, 9, (n,), device=TEST_DEVICE).to(torch.bfloat16) / 16
    out = finegrained_kernels.matmul_2d(a, b, bias=bias, output_dtype=torch.float32)
    torch.testing.assert_close(out, a.float() @ b.float().T + bias.float(), rtol=0, atol=0)
