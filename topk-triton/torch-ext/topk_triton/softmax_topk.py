# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The softmax, the top-k and the renormalization of a MoE router, in one kernel.

A softmax router softmaxes its logits over every expert, keeps the `k` largest probabilities and usually
renormalizes them to sum to one. As library calls, that is a softmax, a top-k, a sum and a division over a few tens
of KB per layer: launch-bound at decode row counts. One kernel does all of it, and a second one computes the
gradient from the saved logits, so the router also trains.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_topk_forward(
    logits_ptr,
    values_ptr,
    indices_ptr,
    T,
    E,
    K: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """The k largest of `softmax(logits)` per row and where they were, renormalized over the k if asked.

    Experts past `E` load as -inf, so they add nothing to the softmax sum and are never selected. Each pass takes the
    largest remaining probability and buries it, so the k indices come out distinct and in descending order, as
    `torch.topk` returns them. The picks accumulate in a (rows, k) tile because a triton loop can only walk a `range`.
    """
    off_t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    live_t = off_t < T
    off_e = tl.arange(0, BLOCK_E)
    off_k = tl.arange(0, BLOCK_K)
    keep = live_t[:, None] & (off_e < E)[None, :]
    logits = tl.load(logits_ptr + off_t[:, None] * E + off_e[None, :], mask=keep, other=float("-inf"))
    logits = logits.to(tl.float32)
    probs = tl.exp(logits - tl.max(logits, axis=1)[:, None])
    probs = probs / tl.sum(probs, axis=1)[:, None]

    values = tl.zeros((BLOCK_T, BLOCK_K), tl.float32)
    indices = tl.zeros((BLOCK_T, BLOCK_K), tl.int32)
    total = tl.zeros((BLOCK_T,), tl.float32)
    for k in range(K):
        at = tl.argmax(probs, axis=1)
        value = tl.max(probs, axis=1)
        is_k = off_k[None, :] == k
        values = tl.where(is_k, value[:, None], values)
        indices = tl.where(is_k, at[:, None].to(tl.int32), indices)
        total += value
        probs = tl.where(off_e[None, :] == at[:, None], float("-inf"), probs)

    if RENORMALIZE:
        values = values / total[:, None]
    keep_k = live_t[:, None] & (off_k < K)[None, :]
    tl.store(values_ptr + off_t[:, None] * K + off_k[None, :], values.to(values_ptr.dtype.element_ty), mask=keep_k)
    tl.store(indices_ptr + off_t[:, None] * K + off_k[None, :], indices.to(indices_ptr.dtype.element_ty), mask=keep_k)


@triton.jit
def _softmax_topk_backward(
    logits_ptr,
    indices_ptr,
    grad_values_ptr,
    grad_logits_ptr,
    T,
    E,
    K: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """The gradient of the above, from the saved logits and indices.

    Selecting is a gather, so its gradient scatters back to the k positions and the softmax Jacobian carries it to
    every expert: `d_logits = p * (d_p - sum(p * d_p))`. Renormalizing adds one term shared by all k,
    `d_v_i = d_w_i / total - sum_j(d_w_j v_j) / total**2`, so the k positions are walked twice: once for the two
    sums, once to scatter.
    """
    off_t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    live_t = off_t < T
    off_e = tl.arange(0, BLOCK_E)
    keep = live_t[:, None] & (off_e < E)[None, :]
    logits = tl.load(logits_ptr + off_t[:, None] * E + off_e[None, :], mask=keep, other=float("-inf"))
    logits = logits.to(tl.float32)
    probs = tl.exp(logits - tl.max(logits, axis=1)[:, None])
    probs = probs / tl.sum(probs, axis=1)[:, None]

    total = tl.zeros((BLOCK_T,), tl.float32)
    dotted = tl.zeros((BLOCK_T,), tl.float32)
    for k in range(K):
        at = tl.load(indices_ptr + off_t * K + k, mask=live_t, other=0)
        grad_value = tl.load(grad_values_ptr + off_t * K + k, mask=live_t, other=0.0).to(tl.float32)
        value = tl.sum(tl.where(off_e[None, :] == at[:, None], probs, 0.0), axis=1)
        total += value
        dotted += grad_value * value

    grad_probs = tl.zeros((BLOCK_T, BLOCK_E), tl.float32)
    for k in range(K):
        at = tl.load(indices_ptr + off_t * K + k, mask=live_t, other=0)
        grad_value = tl.load(grad_values_ptr + off_t * K + k, mask=live_t, other=0.0).to(tl.float32)
        if RENORMALIZE:
            grad_value = grad_value / total - dotted / (total * total)
        grad_probs += tl.where(off_e[None, :] == at[:, None], grad_value[:, None], 0.0)

    grad_logits = probs * (grad_probs - tl.sum(probs * grad_probs, axis=1)[:, None])
    tl.store(
        grad_logits_ptr + off_t[:, None] * E + off_e[None, :],
        grad_logits.to(grad_logits_ptr.dtype.element_ty),
        mask=keep,
    )


class _SoftmaxTopK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, top_k, renormalize):
        num_tokens, num_experts = logits.shape
        values = torch.empty(num_tokens, top_k, dtype=logits.dtype, device=logits.device)
        indices = torch.empty(num_tokens, top_k, dtype=torch.int64, device=logits.device)
        block_t = 4
        _softmax_topk_forward[(triton.cdiv(num_tokens, block_t),)](
            logits,
            values,
            indices,
            num_tokens,
            num_experts,
            K=top_k,
            RENORMALIZE=renormalize,
            BLOCK_T=block_t,
            BLOCK_K=triton.next_power_of_2(top_k),
            BLOCK_E=triton.next_power_of_2(num_experts),
        )
        ctx.save_for_backward(logits, indices)
        ctx.top_k, ctx.renormalize = top_k, renormalize
        return values, indices

    @staticmethod
    def backward(ctx, grad_values, grad_indices):
        logits, indices = ctx.saved_tensors
        num_tokens, num_experts = logits.shape
        grad_logits = torch.empty_like(logits)
        block_t = 4
        _softmax_topk_backward[(triton.cdiv(num_tokens, block_t),)](
            logits,
            indices,
            grad_values.contiguous(),
            grad_logits,
            num_tokens,
            num_experts,
            K=ctx.top_k,
            RENORMALIZE=ctx.renormalize,
            BLOCK_T=block_t,
            BLOCK_E=triton.next_power_of_2(num_experts),
        )
        return grad_logits, None, None


def softmax_topk(logits: torch.Tensor, top_k: int, renormalize: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """`torch.topk(torch.softmax(logits, dim=-1, dtype=torch.float32), top_k)`, renormalized over the k if asked.

    Args:
        logits (`torch.Tensor`):
            Router logits of shape `(num_tokens, num_experts)`, contiguous.
        top_k (`int`):
            Number of experts each token is routed to.
        renormalize (`bool`):
            Whether to divide the `top_k` probabilities by their sum.

    Returns:
        `tuple` of:
            - values (`torch.Tensor`): the selected probabilities, `(num_tokens, top_k)`, in the dtype of `logits`.
            - indices (`torch.Tensor`): the selected experts, `(num_tokens, top_k)`, `int64`, in descending order of
              probability.
    """
    return _SoftmaxTopK.apply(logits, top_k, renormalize)
