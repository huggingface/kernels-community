import torch
import torch.nn as nn
import torch.nn.functional as F

from .softmax_topk import softmax_topk


class SoftmaxTopKRouter(nn.Module):
    """A softmax MoE router, with the softmax, the top-k and the renormalization in one kernel.

    Its `forward` replaces the one of a `transformers` router marked with
    `@use_kernel_forward_from_hub("SoftmaxTopKRouter")`, which keeps its own `weight`, `top_k` and `hidden_dim`. The
    router renormalizes the `top_k` probabilities when its `norm_topk_prob` is set, and always when it has no such
    attribute.
    """

    can_torch_compile: bool = True

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)
        renormalize = getattr(self, "norm_topk_prob", True)
        router_scores, router_indices = softmax_topk(router_logits, self.top_k, renormalize)
        return router_logits, router_scores, router_indices


__all__ = ["SoftmaxTopKRouter"]
