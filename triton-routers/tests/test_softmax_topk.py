"""The `SoftmaxTopKRouter` layer against the router it replaces.

The kernel breaks ties toward the lowest expert index, and so does the reference router, with a stable sort where
`torch.topk` would order them arbitrarily. So the selected experts must match exactly, in bfloat16 too, where two
experts often get bit-identical probabilities (8 mantissa bits over 128 experts).
"""

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from kernels import LayerRepository, Mode, kernelize, use_kernel_forward_from_hub, use_kernel_mapping

import kernels


# ROCm GPUs are "cuda" devices in PyTorch
DEVICE = "xpu" if torch.xpu.is_available() else "cuda" if torch.cuda.is_available() else None
if DEVICE is None:
    pytest.skip("needs a CUDA, ROCm or XPU device", allow_module_level=True)

triton_routers = kernels.get_kernel("kernels-community/triton-routers", version=1)


@use_kernel_forward_from_hub("SoftmaxTopKRouter")
class Router(nn.Module):
    """The softmax router of `transformers`' Qwen3-MoE, or of Qwen3.5-MoE, which has no `norm_topk_prob` and always
    renormalizes."""

    def __init__(self, hidden_dim, num_experts, top_k, norm_topk_prob):
        super().__init__()
        self.top_k = top_k
        if norm_topk_prob is not None:
            self.norm_topk_prob = norm_topk_prob
        self.hidden_dim = hidden_dim
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_dim) / hidden_dim**0.5)

    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)
        router_probs = torch.softmax(router_logits, dim=-1, dtype=torch.float32)
        router_top_value, router_indices = router_probs.sort(dim=-1, descending=True, stable=True)
        router_top_value, router_indices = router_top_value[:, : self.top_k], router_indices[:, : self.top_k]
        if getattr(self, "norm_topk_prob", True):
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
        return router_logits, router_top_value.to(router_logits.dtype), router_indices


class KernelRouter(Router):
    forward = triton_routers.layers.SoftmaxTopKRouter.forward


def routers(dtype=torch.float32, device=DEVICE, **kwargs):
    """A reference router and a kernel router with the same weight."""
    torch.manual_seed(0)
    router = Router(**kwargs).to(device, dtype)
    kernel_router = KernelRouter(**kwargs).to(device, dtype)
    kernel_router.load_state_dict(router.state_dict())
    return router, kernel_router


@pytest.mark.kernels_ci
@pytest.mark.parametrize("norm_topk_prob", [True, False, None])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("rows", "experts", "top_k"), [(1, 128, 8), (7, 64, 4), (64, 256, 8), (300, 8, 2), (4096, 512, 10)]
)
def test_matches_reference(rows, experts, top_k, dtype, norm_topk_prob):
    router, kernel_router = routers(
        dtype, hidden_dim=64, num_experts=experts, top_k=top_k, norm_topk_prob=norm_topk_prob
    )
    hidden_states = torch.randn(rows, 64, device=DEVICE, dtype=dtype)
    ref_logits, ref_scores, ref_indices = router(hidden_states)
    logits, scores, indices = kernel_router(hidden_states)
    torch.testing.assert_close(logits, ref_logits)
    torch.testing.assert_close(scores, ref_scores)
    assert torch.equal(indices, ref_indices)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("norm_topk_prob", [True, False])
def test_backward_matches_reference(norm_topk_prob):
    router, kernel_router = routers(hidden_dim=64, num_experts=128, top_k=8, norm_topk_prob=norm_topk_prob)
    hidden_states = torch.randn(97, 64, device=DEVICE)
    grad = torch.randn(97, 8, device=DEVICE)
    for module in (router, kernel_router):
        _, scores, _ = module(hidden_states)
        (scores * grad).sum().backward()
    torch.testing.assert_close(kernel_router.weight.grad, router.weight.grad)


@pytest.mark.kernels_ci
def test_kernelize_compiles_without_graph_breaks():
    torch.manual_seed(0)
    router = Router(hidden_dim=64, num_experts=128, top_k=8, norm_topk_prob=True).to(DEVICE)
    kernel_router = copy.deepcopy(router)
    mapping = {
        "SoftmaxTopKRouter": {
            DEVICE: LayerRepository(repo_id="kernels-community/triton-routers", layer_name="SoftmaxTopKRouter", version=1)
        }
    }
    with use_kernel_mapping(mapping, inherit_mapping=False):
        kernel_router = kernelize(kernel_router, mode=Mode.TRAINING | Mode.TORCH_COMPILE, device=DEVICE)
    assert kernel_router.forward.__func__ is triton_routers.layers.SoftmaxTopKRouter.forward
    compiled = torch.compile(kernel_router, fullgraph=True, dynamic=True)
    for rows in (3, 17):
        hidden_states = torch.randn(rows, 64, device=DEVICE)
        grad = torch.randn(rows, 8, device=DEVICE)
        _, ref_scores, ref_indices = router(hidden_states)
        _, scores, indices = compiled(hidden_states)
        assert torch.equal(indices, ref_indices)
        torch.testing.assert_close(scores, ref_scores)
        (ref_scores * grad).sum().backward()
        (scores * grad).sum().backward()
        torch.testing.assert_close(kernel_router.weight.grad, router.weight.grad)


@pytest.mark.kernels_ci
@pytest.mark.skipif(torch.accelerator.device_count() < 2, reason="needs 2 devices")
def test_runs_on_every_device():
    """Under `device_map="auto"`, the routers of one model sit on several devices, while the current one stays the
    first."""
    for device in (f"{DEVICE}:0", f"{DEVICE}:1"):
        router, kernel_router = routers(device=device, hidden_dim=64, num_experts=128, top_k=8, norm_topk_prob=True)
        hidden_states = torch.randn(97, 64, device=device)
        grad = torch.randn(97, 8, device=device)
        _, ref_scores, ref_indices = router(hidden_states)
        _, scores, indices = kernel_router(hidden_states)
        assert torch.equal(indices, ref_indices)
        torch.testing.assert_close(scores, ref_scores)
        (ref_scores * grad).sum().backward()
        (scores * grad).sum().backward()
        torch.testing.assert_close(kernel_router.weight.grad, router.weight.grad)
