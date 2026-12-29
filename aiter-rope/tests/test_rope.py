"""Numerical parity tests for the AITER Triton RoPE kernel.

Verifies that `apply_rotary_transformers` matches a pure-PyTorch NEOX-style
RoPE reference in FP16 and BF16.
"""

import inspect

import kernels
import pytest
import torch

aiter_rope = kernels.get_kernel("amd/aiter-rope", version=3)


def _apply_rotary_emb_ref(x, cos, sin):
    """Pure-PyTorch NEOX RoPE matching transformers' `_apply_rotary_emb`."""
    first_half, second_half = torch.chunk(x, 2, dim=-1)
    first_ = first_half * cos - second_half * sin
    second_ = second_half * cos + first_half * sin
    return torch.cat((first_, second_), dim=-1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA/ROCm device")
def test_apply_rotary_transformers_matches_reference():
    apply_rotary_transformers = aiter_rope.apply_rotary_transformers

    torch.manual_seed(0)
    B, H, S, D = 2, 8, 32, 64
    q = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, 2, S, D, device="cuda", dtype=torch.float16)  # GQA
    cos = torch.randn(B, S, D // 2, device="cuda", dtype=torch.float16)
    sin = torch.randn(B, S, D // 2, device="cuda", dtype=torch.float16)
    # Same positions across the batch — what apply_rotary_pos_emb assumes.
    cos[1] = cos[0]
    sin[1] = sin[0]

    # Reference: pure-PyTorch path (transformers' `apply_rotary_pos_emb`).
    cos_ref = cos.unsqueeze(1)
    sin_ref = sin.unsqueeze(1)
    q_ref = _apply_rotary_emb_ref(q, cos_ref, sin_ref)
    k_ref = _apply_rotary_emb_ref(k, cos_ref, sin_ref)

    # AITER Triton path.
    q_out, k_out = apply_rotary_transformers(q, k, cos, sin)

    torch.testing.assert_close(q_out, q_ref, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(k_out, k_ref, atol=5e-3, rtol=5e-3)


@pytest.mark.kernels_ci
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 CUDA/ROCm devices")
def test_apply_rotary_transformers_input_on_other_device():
    # With `device_map="auto"`, a layer can get inputs on another device than the current one.
    torch.cuda.set_device(0)
    torch.manual_seed(0)
    B, H, S, D = 1, 32, 1024, 128
    q = torch.randn(B, H, S, D, device="cuda:1", dtype=torch.float16)
    k = torch.randn(B, 8, S, D, device="cuda:1", dtype=torch.float16)
    cos = torch.randn(B, S, D // 2, device="cuda:1", dtype=torch.float16)
    sin = torch.randn(B, S, D // 2, device="cuda:1", dtype=torch.float16)

    q_out, k_out = aiter_rope.apply_rotary_transformers(q, k, cos, sin)

    cos_ref = cos.unsqueeze(1)
    sin_ref = sin.unsqueeze(1)
    torch.testing.assert_close(q_out, _apply_rotary_emb_ref(q, cos_ref, sin_ref), atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(k_out, _apply_rotary_emb_ref(k, cos_ref, sin_ref), atol=5e-3, rtol=5e-3)


def _apply_rotary_pos_emb_ref(x, cos, sin):
    """Pure-PyTorch RoPE matching transformers' `apply_rotary_pos_emb` (full head_dim cos / sin)."""
    first_half, second_half = torch.chunk(x, 2, dim=-1)
    return x * cos + torch.cat((-second_half, first_half), dim=-1) * sin


@pytest.mark.kernels_ci
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA/ROCm device")
@pytest.mark.parametrize(
    ("dtype", "tolerance"),
    [(torch.float16, 5e-3), (torch.bfloat16, 0.0)],
    ids=["fp16", "bf16"],
)
def test_apply_rotary_transformers_per_row_positions(dtype, tolerance):
    # Left padding gives every batch row its own positions, so cos / sin differ per row.
    torch.manual_seed(0)
    B, H, S, D = 3, 8, 37, 64  # Exercise a partial sequence block.
    q = torch.randn(B, H, S, D, device="cuda", dtype=dtype)
    k = torch.randn(B, 2, S, D, device="cuda", dtype=dtype)
    # Full head_dim cos / sin, built like transformers' rotary embeddings.
    inv_freq = 1.0 / (10000 ** (torch.arange(0, D, 2, device="cuda").float() / D))
    positions = torch.stack(
        [torch.arange(S, device="cuda") + offset for offset in (0, 5, 11)]
    )
    freqs = positions[..., None].float() * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos().to(dtype), emb.sin().to(dtype)

    # Reference: transformers' `apply_rotary_pos_emb` on full head_dim cos / sin.
    q_ref, k_ref = (
        _apply_rotary_pos_emb_ref(x, cos.unsqueeze(1), sin.unsqueeze(1)) for x in (q, k)
    )

    for fn in (
        aiter_rope.apply_rotary_transformers,
        aiter_rope.layers.apply_rotary_transformers(),
    ):
        q_out, k_out = fn(q, k, cos, sin)
        torch.testing.assert_close(q_out, q_ref, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(k_out, k_ref, atol=tolerance, rtol=tolerance)



def _full_head_dim_cos_sin(positions, head_dim, dtype):
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device="cuda").float() / head_dim))
    freqs = positions[..., None].float() * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


@pytest.mark.kernels_ci
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA/ROCm device")
def test_apply_rotary_transformers_unsqueeze_dim_2():
    # q / k as (batch, seq, heads, head_dim), with cos / sin unsqueezed along dim 2 (e.g. NeuCodec, XCodec2).
    torch.manual_seed(0)
    B, S, H, D = 3, 32, 8, 64
    q = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, S, 2, D, device="cuda", dtype=torch.float16)
    positions = torch.stack([torch.arange(S, device="cuda") + offset for offset in (0, 5, 11)])
    cos, sin = _full_head_dim_cos_sin(positions, D, torch.float16)

    q_ref, k_ref = (_apply_rotary_pos_emb_ref(x, cos.unsqueeze(2), sin.unsqueeze(2)) for x in (q, k))

    for fn in (aiter_rope.apply_rotary_transformers, aiter_rope.layers.apply_rotary_transformers()):
        q_out, k_out = fn(q, k, cos, sin, unsqueeze_dim=2)
        torch.testing.assert_close(q_out, q_ref, atol=5e-3, rtol=5e-3)
        torch.testing.assert_close(k_out, k_ref, atol=5e-3, rtol=5e-3)


@pytest.mark.kernels_ci
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA/ROCm device")
def test_apply_rotary_transformers_cos_without_batch_dim():
    # cos / sin as (seq, head_dim) without a batch dimension, unsqueezed along dim 0 (e.g. Pixtral's 2D RoPE).
    torch.manual_seed(0)
    B, H, S, D = 1, 8, 32, 64
    q = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, 2, S, D, device="cuda", dtype=torch.float16)
    cos, sin = _full_head_dim_cos_sin(torch.arange(S, device="cuda"), D, torch.float16)

    q_ref, k_ref = (_apply_rotary_pos_emb_ref(x, cos.unsqueeze(0), sin.unsqueeze(0)) for x in (q, k))

    for fn in (aiter_rope.apply_rotary_transformers, aiter_rope.layers.apply_rotary_transformers()):
        q_out, k_out = fn(q, k, cos, sin, unsqueeze_dim=0)
        torch.testing.assert_close(q_out, q_ref, atol=5e-3, rtol=5e-3)
        torch.testing.assert_close(k_out, k_ref, atol=5e-3, rtol=5e-3)

@pytest.mark.kernels_ci
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA/ROCm device")
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("unsqueeze_dim", [1, 2])
def test_apply_rotary_transformers_backward(batch, unsqueeze_dim):
    # Gradients must flow back to q / k (and match the PyTorch reference), not be silently dropped.
    torch.manual_seed(0)
    S, H, D = 32, 8, 64
    shape = (batch, H, S, D) if unsqueeze_dim == 1 else (batch, S, H, D)
    kv_shape = (batch, 2, S, D) if unsqueeze_dim == 1 else (batch, S, 2, D)
    q = torch.randn(shape, device="cuda", dtype=torch.float32, requires_grad=True)
    k = torch.randn(kv_shape, device="cuda", dtype=torch.float32, requires_grad=True)
    positions = torch.stack([torch.arange(S, device="cuda") + 5 * i for i in range(batch)])
    cos, sin = _full_head_dim_cos_sin(positions, D, torch.float32)
    grad_q, grad_k = torch.randn_like(q), torch.randn_like(k)

    q_ref, k_ref = (
        _apply_rotary_pos_emb_ref(x, cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)) for x in (q, k)
    )
    q_ref_grad, k_ref_grad = torch.autograd.grad((q_ref, k_ref), (q, k), (grad_q, grad_k))

    for fn in (aiter_rope.apply_rotary_transformers, aiter_rope.layers.apply_rotary_transformers()):
        q_out, k_out = fn(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
        q_grad, k_grad = torch.autograd.grad((q_out, k_out), (q, k), (grad_q, grad_k))
        torch.testing.assert_close(q_grad, q_ref_grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(k_grad, k_ref_grad, atol=1e-5, rtol=1e-5)


@pytest.mark.kernels_ci
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA/ROCm device")
def test_apply_rotary_transformers_backward_cos_sin_raises():
    # Gradients w.r.t. cos / sin are not implemented: error out instead of silently dropping them.
    S, D = 16, 64
    q = torch.randn(1, 4, S, D, device="cuda", requires_grad=True)
    k = torch.randn(1, 2, S, D, device="cuda", requires_grad=True)
    cos, sin = _full_head_dim_cos_sin(torch.arange(S, device="cuda")[None], D, torch.float32)
    cos.requires_grad_()
    q_out, _ = aiter_rope.apply_rotary_transformers(q, k, cos, sin)
    with pytest.raises(RuntimeError, match="cos"):
        q_out.sum().backward()


@pytest.mark.kernels_ci
def test_layer_signature_matches_function():
    # `kernels` rejects a layer whose forward signature differs from the function it replaces.
    layer_params = list(
        inspect.signature(
            aiter_rope.layers.apply_rotary_transformers.forward
        ).parameters
    )[1:]
    assert layer_params == list(
        inspect.signature(aiter_rope.apply_rotary_transformers).parameters
    )
