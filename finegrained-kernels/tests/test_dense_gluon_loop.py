"""Exercise the linked loop through the public dense GEMM."""

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget

from utils import TEST_DEVICE, finegrained_kernels, internals


@pytest.mark.skipif(
    not (
        internals.compat.is_triton_greater_or_equal("3.9")
        and (internals.compat.is_sm80() or internals.compat.is_sm90() or internals.compat.is_sm10x())
    ),
    reason="the linked loop requires sm_80, sm_90, or sm_10x with Triton 3.9+",
)
@pytest.mark.parametrize(("m", "bm"), ((1, 16), (256, 32), (16, 64), (256, 128)))
@pytest.mark.parametrize("stages", (2, 3, 4))
def test_dense_linked_gluon_loop(monkeypatch, m, bm, stages):
    if bm >= 64 and not internals.compat.is_sm10x():
        pytest.skip("the tcgen05 loop requires datacenter Blackwell")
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


@pytest.mark.skipif(
    not internals.compat.is_triton_greater_or_equal("3.9"),
    reason="the linked loop requires Triton 3.9+",
)
@pytest.mark.parametrize("arch", (80, 90))
@pytest.mark.parametrize("stages", (2, 3, 4))
def test_linked_gluon_lowers_for_ampere_and_hopper(arch, stages):
    fn = internals.matmul.full_precision_matmul_2d_kernel.fn
    fn.create_binder()
    constants = {
        "ADescriptor": None, "BDescriptor": None, "Bias": None,
        "stride_a_k": 1, "stride_b_k": 1, "stride_c_n": 1,
        "stride_bias_e": 0, "stride_bias_n": 0,
        "BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64,
        "A_MEMORY_MODE": "pointer", "B_MEMORY_MODE": "pointer",
        "WARP_SPEC": False, "SWAP_AB": False, "K_SLICES": 1, "GROUP_SIZE_M": None,
        "GATE": False, "ACT_FN": "silu", "SWIGLU_ALPHA": None, "SWIGLU_LIMIT": None,
        "SIMULATE_UNFUSED": False, "INTERMEDIATE_DTYPE": tl.bfloat16, "PDL": arch == 90,
        "GLUON_K_LOOP": True, "LINKED_K_LOOP_INPUTS": True,
    }
    signature = {
        name: "constexpr" if name in constants else "*bf16" if name in ("A", "B", "C") else "i32"
        for name in fn.arg_names
    }
    attrs = {(i,): [["tt.divisibility", 16]] for i, name in enumerate(fn.arg_names) if name not in constants}
    source = fn.ASTSource(fn, signature, constexprs=constants, attrs=attrs)
    compiled = triton.compile(
        source, target=GPUTarget("cuda", arch, 32), options={"num_stages": stages, "num_warps": 4}
    )
    ptx = compiled.asm["ptx"]
    assert "mma.sync." in ptx and "cp.async." in ptx
    assert compiled.metadata.shared == (stages - 1) * 64 * (32 + 64) * 2


@pytest.mark.skipif(
    not internals.pruning.dense.supports_clustered_gluon_loop(),
    reason="the two-CTA linked loop requires datacenter Blackwell with Triton 3.9.0",
)
@pytest.mark.parametrize("n", (128, 129))
def test_clustered_dense_linked_gluon_loop(monkeypatch, n):
    tuner = internals.matmul.full_precision_matmul_2d_kernel
    config = next(
        c for c in tuner.configs
        if c.num_ctas == 2 and c.kwargs["BLOCK_SIZE_N"] == 128
        and c.kwargs["BLOCK_SIZE_K"] == 64 and c.num_stages == 2
    )
    monkeypatch.setattr(tuner, "configs", [config])
    a = torch.randint(-8, 9, (257, 256), device=TEST_DEVICE).to(torch.bfloat16) / 16
    b = torch.randint(-8, 9, (n, 256), device=TEST_DEVICE).to(torch.bfloat16) / 16
    bias = torch.randint(-8, 9, (n,), device=TEST_DEVICE).to(torch.bfloat16) / 16
    out = finegrained_kernels.matmul_2d(a, b, bias=bias, output_dtype=torch.float32)
    torch.testing.assert_close(out, a.float() @ b.float().T + bias.float(), rtol=0, atol=0)
