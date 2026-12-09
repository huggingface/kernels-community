"""`softmax_topk` and the `SoftmaxTopKRouter` layer against the library calls they replace.

The routing math is checked in float32, where the selected experts must match `torch.topk` exactly. In bfloat16,
two experts often get bit-identical probabilities (8 mantissa bits over 128 experts), and `torch.topk` breaks such
ties in an unspecified order, so there the selected probabilities must match and any differing expert must be a tie.
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from kernels import LayerRepository, Mode, kernelize, use_kernel_forward_from_hub, use_kernel_mapping

import kernels


triton_routers = kernels.get_kernel("kernels-community/triton-routers", version=1)

# ROCm GPUs are "cuda" devices in PyTorch
DEVICE = "xpu" if torch.xpu.is_available() else "cuda"


def reference(logits, top_k, renormalize):
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    values, indices = torch.topk(probs, top_k, dim=-1)
    if renormalize:
        values = values / values.sum(dim=-1, keepdim=True)
    return values.to(logits.dtype), indices


@use_kernel_forward_from_hub("SoftmaxTopKRouter")
class Router(nn.Module):
    """The softmax router of `transformers`' Qwen3-MoE."""

    def __init__(self, hidden_dim, num_experts, top_k, norm_topk_prob):
        super().__init__()
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        self.hidden_dim = hidden_dim
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_dim) / hidden_dim**0.5)

    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)
        router_scores, router_indices = reference(router_logits, self.top_k, self.norm_topk_prob)
        return router_logits, router_scores, router_indices


@pytest.mark.kernels_ci
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize(
    ("rows", "experts", "top_k"), [(1, 128, 8), (7, 64, 4), (64, 256, 8), (300, 8, 2), (4096, 512, 10)]
)
def test_matches_reference(rows, experts, top_k, renormalize):
    torch.manual_seed(0)
    logits = torch.randn(rows, experts, device=DEVICE)
    values, indices = triton_routers.softmax_topk(logits, top_k, renormalize)
    ref_values, ref_indices = reference(logits, top_k, renormalize)
    assert torch.equal(indices, ref_indices)
    torch.testing.assert_close(values, ref_values)


@pytest.mark.kernels_ci
def test_bfloat16_differs_only_on_ties():
    torch.manual_seed(0)
    logits = torch.randn(2048, 128, device=DEVICE, dtype=torch.bfloat16)
    values, indices = triton_routers.softmax_topk(logits, 8, True)
    ref_values, ref_indices = reference(logits, 8, True)
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    assert torch.equal(probs.gather(-1, indices), probs.gather(-1, ref_indices))
    torch.testing.assert_close(values, ref_values)
    assert values.dtype == torch.bfloat16


@pytest.mark.kernels_ci
def test_non_contiguous_logits():
    torch.manual_seed(0)
    logits = torch.randn(128, 64, device=DEVICE).t()
    values, indices = triton_routers.softmax_topk(logits, 8, True)
    ref_values, ref_indices = reference(logits, 8, True)
    assert torch.equal(indices, ref_indices)
    torch.testing.assert_close(values, ref_values)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("renormalize", [True, False])
def test_backward_matches_reference(renormalize):
    torch.manual_seed(0)
    logits = torch.randn(97, 128, device=DEVICE, requires_grad=True)
    grad = torch.randn(97, 8, device=DEVICE)
    values, _ = triton_routers.softmax_topk(logits, 8, renormalize)
    (values * grad).sum().backward()
    ref_logits = logits.detach().clone().requires_grad_()
    ref_values, _ = reference(ref_logits, 8, renormalize)
    (ref_values * grad).sum().backward()
    torch.testing.assert_close(logits.grad, ref_logits.grad)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("mode", [Mode.INFERENCE, Mode.TRAINING, Mode.TRAINING | Mode.TORCH_COMPILE])
@pytest.mark.parametrize("norm_topk_prob", [True, False])
def test_layer_matches_router(mode, norm_topk_prob):
    torch.manual_seed(0)
    router = Router(hidden_dim=64, num_experts=128, top_k=8, norm_topk_prob=norm_topk_prob).to(DEVICE)
    hidden_states = torch.randn(2, 5, 64, device=DEVICE)
    ref_logits, ref_scores, ref_indices = router(hidden_states)
    mapping = {
        "SoftmaxTopKRouter": {
            DEVICE: LayerRepository(repo_id="kernels-community/triton-routers", layer_name="SoftmaxTopKRouter", version=1)
        }
    }
    with use_kernel_mapping(mapping, inherit_mapping=False):
        router = kernelize(router, mode=mode, device=DEVICE)
    assert router.forward.__func__ is triton_routers.layers.SoftmaxTopKRouter.forward
    logits, scores, indices = router(hidden_states)
    torch.testing.assert_close(logits, ref_logits)
    torch.testing.assert_close(scores, ref_scores)
    assert torch.equal(indices, ref_indices)


@pytest.mark.kernels_ci
def test_layer_renormalizes_without_norm_topk_prob():
    """A router without `norm_topk_prob`, like Qwen3.5-MoE's, always renormalizes."""
    torch.manual_seed(0)
    router = Router(hidden_dim=64, num_experts=128, top_k=8, norm_topk_prob=True).to(DEVICE)
    hidden_states = torch.randn(10, 64, device=DEVICE)
    ref_logits, ref_scores, ref_indices = router(hidden_states)
    del router.norm_topk_prob
    logits, scores, indices = triton_routers.layers.SoftmaxTopKRouter.forward(router, hidden_states)
    torch.testing.assert_close(scores, ref_scores)
    assert torch.equal(indices, ref_indices)


@pytest.mark.kernels_ci
def test_compiles_without_graph_breaks():
    torch.manual_seed(0)

    def route(logits, grad):
        values, indices = triton_routers.softmax_topk(logits, 8, True)
        return (values * grad).sum(), indices

    compiled = torch.compile(route, fullgraph=True, dynamic=True)
    for rows in (3, 17):
        logits = torch.randn(rows, 128, device=DEVICE, requires_grad=True)
        grad = torch.randn(rows, 8, device=DEVICE)
        loss, indices = compiled(logits, grad)
        loss.backward()
        ref_logits = logits.detach().clone().requires_grad_()
        ref_loss, ref_indices = route(ref_logits, grad)
        ref_loss.backward()
        assert torch.equal(indices, ref_indices)
        torch.testing.assert_close(loss, ref_loss)
        torch.testing.assert_close(logits.grad, ref_logits.grad)
