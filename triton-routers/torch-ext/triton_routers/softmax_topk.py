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
gradient from the saved logits and selected probabilities, so the router also trains.
"""

import torch
import triton
import triton.language as tl

from .utils import device_context


@triton.jit
def _softmax_topk_forward(
    logits_ptr,
    values_ptr,
    selected_ptr,
    indices_ptr,
    T,
    E,
    K: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    KEY_64: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """The k largest of `softmax(logits)` per row and where they were, renormalized over the k if asked.

    The softmax is monotonic, so the k are picked on the logits. Each logit's bits are mapped to an integer of the same
    order, shifted up and packed with its inverted expert index: one `max` per pick then gives the value and the
    index, the lowest index first on ties. The key is 32 bits for 16-bit logits, 64 bits for float32. Only the k
    picked go through the softmax: the first pick is the row max, and one sum over the row gives the denominator.
    Experts past `E` load as -inf, so they add nothing to the sum and are never picked. `selected_ptr` keeps the
    float32 probabilities before renormalizing, for the backward.
    """
    off_t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    live_t = off_t < T
    off_e = tl.arange(0, BLOCK_E)
    off_k = tl.arange(0, BLOCK_K)
    keep = live_t[:, None] & (off_e < E)[None, :]
    raw = tl.load(logits_ptr + off_t[:, None] * E + off_e[None, :], mask=keep, other=float("-inf"))
    logits = raw.to(tl.float32)
    inverted = (BLOCK_E - 1 - off_e)[None, :]
    if KEY_64:
        bits = raw.to(tl.int32, bitcast=True)
        key = ((bits ^ ((bits >> 31) & 0x7FFFFFFF)).to(tl.int64) << 32) | inverted.to(tl.int64)
        lowest = -9223372036854775807 - 1
    else:
        bits = raw.to(tl.int16, bitcast=True).to(tl.int32)
        key = ((bits ^ ((bits >> 15) & 0x7FFF)) << 16) | inverted
        lowest = -2147483647 - 1

    picked = tl.full((BLOCK_T, BLOCK_K), lowest, key.dtype)
    for k in range(K):
        top = tl.max(key, axis=1)
        picked = tl.where(off_k[None, :] == k, top[:, None], picked)
        key = tl.where(key == top[:, None], lowest, key)

    if KEY_64:
        indices = (BLOCK_E - 1) - (picked & 0xFFFFFFFF).to(tl.int32)
        ordered = (picked >> 32).to(tl.int32)
        values = (ordered ^ ((ordered >> 31) & 0x7FFFFFFF)).to(tl.float32, bitcast=True)
    else:
        indices = (BLOCK_E - 1) - (picked & 0xFFFF)
        ordered = picked >> 16
        values = (ordered ^ ((ordered >> 15) & 0x7FFF)).to(tl.int16).to(raw.dtype, bitcast=True).to(tl.float32)

    row_max = tl.max(values, axis=1)
    denominator = tl.sum(tl.exp(logits - row_max[:, None]), axis=1)
    keep_k = live_t[:, None] & (off_k < K)[None, :]
    probs = tl.where(keep_k, tl.exp(values - row_max[:, None]) / denominator[:, None], 0.0)
    out = off_t[:, None] * K + off_k[None, :]
    tl.store(selected_ptr + out, probs, mask=keep_k)
    if RENORMALIZE:
        probs = probs / tl.sum(probs, axis=1)[:, None]
    tl.store(values_ptr + out, probs.to(values_ptr.dtype.element_ty), mask=keep_k)
    tl.store(indices_ptr + out, indices.to(indices_ptr.dtype.element_ty), mask=keep_k)


@triton.jit
def _softmax_topk_backward(
    logits_ptr,
    selected_ptr,
    indices_ptr,
    grad_values_ptr,
    grad_logits_ptr,
    T,
    E,
    K: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """The gradient of the above, from the saved logits, selected probabilities and indices.

    Selecting is a gather, so its gradient scatters back to the k positions and the softmax Jacobian carries it to
    every expert: `d_logits = p * (d_p - sum(p * d_p))`. Renormalizing adds one term shared by all k,
    `d_v_i = d_w_i / total - sum_j(d_w_j v_j) / total**2`, whose sums come from the saved (rows, k) tile, so the
    experts are walked once per pick, to scatter.
    """
    off_t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    live_t = off_t < T
    off_e = tl.arange(0, BLOCK_E)
    off_k = tl.arange(0, BLOCK_K)
    keep = live_t[:, None] & (off_e < E)[None, :]
    keep_k = live_t[:, None] & (off_k < K)[None, :]
    logits = tl.load(logits_ptr + off_t[:, None] * E + off_e[None, :], mask=keep, other=float("-inf"))
    logits = logits.to(tl.float32)
    probs = tl.exp(logits - tl.max(logits, axis=1)[:, None])
    probs = probs / tl.sum(probs, axis=1)[:, None]

    at_k = off_t[:, None] * K + off_k[None, :]
    selected = tl.load(selected_ptr + at_k, mask=keep_k, other=0.0)
    grad_values = tl.load(grad_values_ptr + at_k, mask=keep_k, other=0.0).to(tl.float32)
    indices = tl.load(indices_ptr + at_k, mask=keep_k, other=0).to(tl.int32)
    if RENORMALIZE:
        total = tl.sum(selected, axis=1)
        dotted = tl.sum(grad_values * selected, axis=1)
        grad_values = grad_values / total[:, None] - (dotted / (total * total))[:, None]

    grad_probs = tl.zeros((BLOCK_T, BLOCK_E), tl.float32)
    for k in range(K):
        at = tl.sum(tl.where(off_k[None, :] == k, indices, 0), axis=1)
        grad_value = tl.sum(tl.where(off_k[None, :] == k, grad_values, 0.0), axis=1)
        grad_probs += tl.where(off_e[None, :] == at[:, None], grad_value[:, None], 0.0)

    grad_logits = probs * (grad_probs - tl.sum(probs * grad_probs, axis=1)[:, None])
    tl.store(
        grad_logits_ptr + off_t[:, None] * E + off_e[None, :],
        grad_logits.to(grad_logits_ptr.dtype.element_ty),
        mask=keep,
    )


def _launch(num_tokens: int, num_experts: int) -> tuple[int, dict]:
    """Rows per program and warps: one row per program on one warp below 4096 rows; from 4096 rows, about 1024 logits
    per program on 2 warps (1 above 128 experts). Picked from sweeps on H100 and B300 (and B200 from 4096 rows) over
    64-512 experts and 1-65536 rows."""
    block_e = triton.next_power_of_2(num_experts)
    if num_tokens < 4096:
        return 1, {"num_warps": 1}
    return max(1, min(16, 1024 // block_e)), {"num_warps": 2 if block_e <= 128 else 1}


class _SoftmaxTopK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, top_k, renormalize):
        num_tokens, num_experts = logits.shape
        values = torch.empty(num_tokens, top_k, dtype=logits.dtype, device=logits.device)
        selected = torch.empty(num_tokens, top_k, dtype=torch.float32, device=logits.device)
        indices = torch.empty(num_tokens, top_k, dtype=torch.int64, device=logits.device)
        block_t, launch = _launch(num_tokens, num_experts)
        with device_context(logits.device):
            _softmax_topk_forward[(triton.cdiv(num_tokens, block_t),)](
                logits,
                values,
                selected,
                indices,
                num_tokens,
                num_experts,
                K=top_k,
                RENORMALIZE=renormalize,
                KEY_64=logits.element_size() == 4,
                BLOCK_T=block_t,
                BLOCK_K=triton.next_power_of_2(top_k),
                BLOCK_E=triton.next_power_of_2(num_experts),
                **launch,
            )
        ctx.save_for_backward(logits, selected, indices)
        ctx.top_k, ctx.renormalize = top_k, renormalize
        return values, indices

    @staticmethod
    def backward(ctx, grad_values, grad_indices):
        logits, selected, indices = ctx.saved_tensors
        num_tokens, num_experts = logits.shape
        grad_logits = torch.empty_like(logits)
        block_t, launch = _launch(num_tokens, num_experts)
        with device_context(logits.device):
            _softmax_topk_backward[(triton.cdiv(num_tokens, block_t),)](
                logits,
                selected,
                indices,
                grad_values.contiguous(),
                grad_logits,
                num_tokens,
                num_experts,
                K=ctx.top_k,
                RENORMALIZE=ctx.renormalize,
                BLOCK_T=block_t,
                BLOCK_K=triton.next_power_of_2(ctx.top_k),
                BLOCK_E=triton.next_power_of_2(num_experts),
                **launch,
            )
        return grad_logits, None, None


def softmax_topk(logits: torch.Tensor, top_k: int, renormalize: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """`torch.topk(torch.softmax(logits, dim=-1, dtype=torch.float32), top_k)`, renormalized over the k if asked.

    Args:
        logits (`torch.Tensor`):
            Router logits of shape `(num_tokens, num_experts)`.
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
    return _SoftmaxTopK.apply(logits.contiguous(), top_k, renormalize)
