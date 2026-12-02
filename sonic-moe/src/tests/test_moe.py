# ********************************************************************************
# Copyright (c) 2025, Wentao Guo, Mayank Mishra, Xinle Cheng, Ion Stoica, Tri Dao
# ********************************************************************************

import random

import kernels
import numpy as np
import pytest
import torch
from torch.testing import assert_close

if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
    pytest.skip("SonicMoE requires Hopper (SM90) or newer GPU", allow_module_level=True)

sonic_moe = kernels.get_kernel("kernels-community/sonic-moe", version=3)
KernelBackendMoE = sonic_moe.KernelBackendMoE
MoE = sonic_moe.MoE
ActivationType = sonic_moe.enums.ActivationType

_SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


PROBLEM_SHAPES = [
    pytest.param((8192, 768, 256, 128, 8), marks=pytest.mark.kernels_ci),
    (8192, 768, 512, 64, 4),
    (8192, 4096, 512, 128, 8),
    (8192, 4096, 1024, 64, 4),
]


@pytest.mark.parametrize("problem_shape", PROBLEM_SHAPES)
@pytest.mark.parametrize("add_bias", [False, True])
@pytest.mark.parametrize("activation_type", [ActivationType.SWIGLU, ActivationType.RELU_SQ])
def test_moe_forward_backward(problem_shape, add_bias, activation_type):
    device = torch.device("cuda")
    dtype = torch.bfloat16

    set_seed(_SEED)

    T, H, I, E, K = problem_shape
    with torch.device(device):
        moe = MoE(
            num_experts=E,
            num_experts_per_tok=K,
            hidden_size=H,
            intermediate_size=I,
            activation_function=activation_type,
            add_bias=add_bias,
            std=0.02,
        ).to(dtype=dtype)

    if add_bias:
        torch.nn.init.normal_(moe.c_fc.bias, 0, 0.01)
        torch.nn.init.normal_(moe.c_proj.bias, 0, 0.01)

    torch.cuda.empty_cache()
    x_torch = 0.02 * torch.randn(T, H, device=device, dtype=dtype, requires_grad=True)
    x_kernel = x_torch.clone().detach().requires_grad_()

    with torch.autocast(device.type, torch.float32):
        y_kernel = moe(x_kernel, kernel_backend_moe=KernelBackendMoE.sonicmoe)[0]
        y_torch = moe(x_torch, kernel_backend_moe=KernelBackendMoE.torch)[0]

        assert_close(y_kernel.float(), y_torch.float(), atol=1.4e-2, rtol=2e-2)

    dy = 0.02 * torch.randn(T, H, device=device, dtype=dtype)
    W = list(moe.parameters())

    with torch.autocast(device.type, torch.float32):
        kernel_grads = torch.autograd.grad(y_kernel, [x_kernel] + W, grad_outputs=dy, retain_graph=True)
        torch_grads = torch.autograd.grad(y_torch, [x_torch] + W, grad_outputs=dy, retain_graph=True)

        for tg, kg in zip(torch_grads, kernel_grads):
            assert_close(kg.float(), tg.float(), atol=2e-2, rtol=2e-2)

    torch.cuda.empty_cache()


@pytest.mark.parametrize(
    "problem_shape",
    [(8192, 4096, 512, 128, 8)],
)
@pytest.mark.parametrize("is_softmax_over_topk", [True, False])
@pytest.mark.parametrize("norm_topk_probs", [False, True])
def test_moe_routing_variants(problem_shape, is_softmax_over_topk, norm_topk_probs):
    # topk(softmax()) + renorm is the Qwen3-style router; softmax(topk()) is
    # the default TC routing. Both paths exercise the new quack-backed GEMM.
    if is_softmax_over_topk and norm_topk_probs:
        pytest.skip("norm_topk_probs is only meaningful for topk(softmax())")

    device = torch.device("cuda")
    dtype = torch.bfloat16

    set_seed(_SEED)

    T, H, I, E, K = problem_shape
    with torch.device(device):
        moe = MoE(
            num_experts=E,
            num_experts_per_tok=K,
            hidden_size=H,
            intermediate_size=I,
            activation_function=ActivationType.SWIGLU,
            add_bias=False,
            std=0.02,
        ).to(dtype=dtype)

    torch.cuda.empty_cache()
    x = 0.02 * torch.randn(T, H, device=device, dtype=dtype, requires_grad=True)

    with torch.autocast(device.type, torch.float32):
        y_kernel, _, _ = sonic_moe.moe_TC_softmax_topk_layer(
            x,
            moe.router.weight,
            moe.c_fc.weight.permute(1, 2, 0),
            moe.c_fc.bias,
            moe.c_proj.weight.permute(1, 2, 0),
            moe.c_proj.bias,
            K,
            moe.stream_id,
            activation_type=ActivationType.SWIGLU,
            is_softmax_over_topk=is_softmax_over_topk,
            norm_topk_probs=norm_topk_probs,
        )

    assert y_kernel.shape == (T, H)
    torch.cuda.empty_cache()


@pytest.mark.kernels_ci
@pytest.mark.parametrize("sentinel_fraction", [0.0, 0.5, 1.0])
def test_moe_ep_sentinels(sentinel_fraction):
    # Under expert parallelism, transformers routes the slots of experts that live on another
    # rank to the sentinel expert id `E` with a zero routing weight. Those slots must contribute
    # nothing: the output and every gradient must equal a run without them.
    device = torch.device("cuda")
    dtype = torch.bfloat16
    set_seed(_SEED)

    T, H, I, E, K = 512, 768, 256, 16, 4
    TK = T * K
    w1 = (0.02 * torch.randn(E, 2 * I, H, device=device, dtype=dtype)).requires_grad_()
    w2 = (0.02 * torch.randn(E, H, I, device=device, dtype=dtype)).requires_grad_()
    x = (0.02 * torch.randn(T, H, device=device, dtype=dtype)).requires_grad_()

    token_idx = torch.arange(T, device=device, dtype=torch.int32).repeat_interleave(K)
    expert_idx = torch.rand(T, E, device=device).topk(K, dim=-1).indices.flatten().int()
    sentinel = torch.rand(TK, device=device) < sentinel_fraction
    expert_idx[sentinel] = E
    scores = torch.rand(TK, device=device, dtype=torch.float32)
    scores[sentinel] = 0.0
    scores.requires_grad_()
    valid = ~sentinel

    def run(x, scores, token_idx, expert_idx):
        out, _ = sonic_moe.moe_general_routing_inputs(
            x,
            scores,
            token_idx,
            expert_idx,
            w1.permute(1, 2, 0),
            None,
            w2.permute(1, 2, 0),
            None,
            E=E,
            stream_id=None,
            activation_type=ActivationType.SWIGLU,
        )
        return out

    with torch.autocast(device.type, torch.float32):
        out = run(x, scores, token_idx, expert_idx)
    dy = 0.02 * torch.randn_like(out)
    dx, dscores, dw1, dw2 = torch.autograd.grad(out, [x, scores, w1, w2], grad_outputs=dy)
    assert torch.all(dscores[sentinel] == 0)

    if not valid.any():
        # Every slot belongs to another rank: nothing is computed locally.
        for t in (out, dx, dw1, dw2):
            assert torch.all(t == 0)
        return

    # Reference: the same routing with the sentinel slots removed.
    x_ref = x.detach().clone().requires_grad_()
    scores_ref = scores.detach()[valid].clone().requires_grad_()
    with torch.autocast(device.type, torch.float32):
        out_ref = run(x_ref, scores_ref, token_idx[valid], expert_idx[valid])
    dx_ref, dscores_ref, dw1_ref, dw2_ref = torch.autograd.grad(
        out_ref, [x_ref, scores_ref, w1, w2], grad_outputs=dy
    )

    assert_close(out.float(), out_ref.float(), atol=1e-3, rtol=1e-3)
    assert_close(dx.float(), dx_ref.float(), atol=1e-3, rtol=1e-3)
    assert_close(dscores[valid].float(), dscores_ref.float(), atol=1e-3, rtol=1e-3)
    assert_close(dw1.float(), dw1_ref.float(), atol=1e-3, rtol=1e-3)
    assert_close(dw2.float(), dw2_ref.float(), atol=1e-3, rtol=1e-3)
