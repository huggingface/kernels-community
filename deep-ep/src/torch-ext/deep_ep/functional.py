"""
kernels-community: `EPBuffer.dispatch` and `EPBuffer.combine` as functional Torch ops.

The buffer methods return events, deferred epilogues and an `EPHandle`, which
`torch.compile` cannot trace. The functions here run the same kernels
synchronously on the current stream and return tensors only: the layout that
`EPHandle` holds comes back as `handle`, a tuple of tensors that `combine` and
`cached_dispatch` take. The ops have fake implementations, so they trace under
`torch.compile` (also with `fullgraph=True`, and through the backward) and
capture in CUDA graphs. They take the buffer by id (`EPBuffer.runtime.id`).

`handle` holds, in order: `psum_num_recv_tokens_per_scaleup_rank`,
`psum_num_recv_tokens_per_expert`, `num_unaligned_recv_tokens_per_expert`,
`recv_src_metadata`, `dst_buffer_slot_idx`, `token_metadata_at_forward` and
`channel_linked_list` (see `EPHandle`). The last two only exist across nodes
(hybrid mode) and are empty otherwise.

Not covered: FP8 scale factors, biases, `cumulative_local_expert_recv_stats`,
deterministic buffers and overlap with compute (events, comm-stream allocation,
deferred epilogues). Use the `EPBuffer` methods for those.
"""

from typing import Optional, Tuple

import torch

from ._C import ep_buffer_layouts
from ._ops import add_op_namespace_prefix, ops
from .buffers.ep import EPBuffer
from .utils.math import align

Handle = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _num_sms_and_qps(buffer: EPBuffer, num_experts: int, num_topk: int, num_sms: int, num_qps: int):
    if buffer.deterministic:
        raise ValueError("The functional EP ops do not sort received tokens: use a non-deterministic buffer.")
    if num_sms == 0:
        # Cached on the buffer, so that `torch.compile` reads it instead of tracing the bandwidth model
        cache = buffer.__dict__.setdefault("_functional_num_sms", {})
        key = (num_experts, num_topk)
        if key not in cache:
            cache[key] = buffer.get_theoretical_num_sms(num_experts, num_topk)
        num_sms = cache[key]
    else:
        num_sms = align(num_sms, 2)
    num_qps = buffer.get_theoretical_num_qps(num_sms) if num_qps == 0 else num_qps
    assert num_qps <= buffer.num_allocated_qps, "Allocated QPs are not enough"
    return num_sms, num_qps


def dispatch(
    buffer: EPBuffer,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: Optional[torch.Tensor] = None,
    *,
    num_experts: int,
    num_max_tokens_per_rank: Optional[int] = None,
    expert_alignment: int = 1,
    num_sms: int = 0,
    num_qps: int = 0,
    do_cpu_sync: bool = True,
    do_expand: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Handle]:
    """
    `EPBuffer.dispatch` on the current stream, returning tensors only.

    Arguments are those of `EPBuffer.dispatch`. With `do_cpu_sync=False`, the received tensors are sized for the
    worst case (`num_max_tokens_per_rank` tokens from every rank) and the rows past the received ones are left
    uninitialized; `psum_num_recv_tokens_per_expert[-1]` is the number of received rows. With `do_cpu_sync=True`
    they hold exactly the received rows, and under `torch.compile` their sizes are unbacked.

    Returns:
        recv_x: the received tokens, `[num_recv_rows, hidden]`.
        recv_topk_idx: the received expert indices, `[num_recv_rows, num_topk]`; empty with `do_expand`.
        recv_topk_weights: the received weights, `[num_recv_rows]` with `do_expand`, else `[num_recv_rows, num_topk]`;
            empty without `topk_weights`.
        handle: the layout, for `combine` and `cached_dispatch` (see the module docstring).
    """
    num_sms, num_qps = _num_sms_and_qps(buffer, num_experts, topk_idx.size(1), num_sms, num_qps)
    num_max_tokens_per_rank = buffer.num_max_tokens_per_rank if num_max_tokens_per_rank is None else num_max_tokens_per_rank
    recv_x, recv_topk_idx, recv_topk_weights, *handle = ops.ep_dispatch(
        buffer.runtime.id, x, topk_idx, topk_weights,
        num_experts, num_max_tokens_per_rank, expert_alignment, num_sms, num_qps, do_cpu_sync, do_expand)
    return recv_x, recv_topk_idx, recv_topk_weights, tuple(handle)


def cached_dispatch(
    buffer: EPBuffer,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    handle: Handle,
    topk_weights: Optional[torch.Tensor] = None,
    *,
    num_expanded_tokens: int,
    num_experts: int,
    num_max_tokens_per_rank: Optional[int] = None,
    expert_alignment: int = 1,
    num_sms: int = 0,
    num_qps: int = 0,
    do_expand: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    `EPBuffer.dispatch` along the layout of an earlier `dispatch` (`handle`, from the same `topk_idx`), e.g. the
    backward of `combine`. The arguments must match the earlier call's; `num_expanded_tokens` is the number of rows
    its `recv_x` has.

    Returns:
        recv_x: the received tokens, shaped like the earlier `recv_x`.
        recv_topk_weights: the received weights, empty without `topk_weights`.
    """
    num_sms, num_qps = _num_sms_and_qps(buffer, num_experts, topk_idx.size(1), num_sms, num_qps)
    num_max_tokens_per_rank = buffer.num_max_tokens_per_rank if num_max_tokens_per_rank is None else num_max_tokens_per_rank
    return ops.ep_cached_dispatch(
        buffer.runtime.id, x, topk_idx, topk_weights, *handle, num_expanded_tokens,
        num_experts, num_max_tokens_per_rank, expert_alignment, num_sms, num_qps, do_expand)


def combine(
    buffer: EPBuffer,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    handle: Handle,
    topk_weights: Optional[torch.Tensor] = None,
    *,
    num_experts: int,
    num_max_tokens_per_rank: Optional[int] = None,
    num_sms: int = 0,
    num_qps: int = 0,
    use_expanded_layout: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    `EPBuffer.combine` on the current stream: reduces `x`, laid out like a `dispatch` output, back to the tokens'
    ranks. `topk_idx`, `handle`, `num_experts`, `num_max_tokens_per_rank` and `num_sms` must match the `dispatch`,
    and `use_expanded_layout` its `do_expand`.

    Returns:
        combined_x: `[num_tokens, hidden]` in bfloat16.
        combined_topk_weights: `[num_tokens, num_topk]` in float32, empty without `topk_weights`.
    """
    num_sms, num_qps = _num_sms_and_qps(buffer, num_experts, topk_idx.size(1), num_sms, num_qps)
    num_max_tokens_per_rank = buffer.num_max_tokens_per_rank if num_max_tokens_per_rank is None else num_max_tokens_per_rank
    psum_per_scaleup_rank, _, _, recv_src_metadata, _, token_metadata_at_forward, channel_linked_list = handle
    return ops.ep_combine(
        buffer.runtime.id, x, topk_weights, recv_src_metadata, topk_idx, psum_per_scaleup_rank,
        token_metadata_at_forward, channel_linked_list,
        num_experts, num_max_tokens_per_rank, num_sms, num_qps, use_expanded_layout)


# Fake implementations, for `torch.compile`


@torch.library.register_fake(add_op_namespace_prefix("ep_dispatch"))
def _ep_dispatch_fake(buffer_id, x, topk_idx, topk_weights, num_experts, num_max_tokens_per_rank, expert_alignment,
                      num_sms, num_qps, do_cpu_sync, do_expand):
    num_ranks, num_scaleout_ranks, num_scaleup_ranks = ep_buffer_layouts[buffer_id]
    if num_scaleout_ranks > 1:
        raise NotImplementedError(
            "The functional EP ops only trace within a scale-up domain: hybrid-mode handle shapes depend on "
            "runtime SM and shared-memory limits.")
    num_tokens, num_topk = topk_idx.shape
    num_local_experts = num_experts // num_ranks
    if do_cpu_sync:
        ctx = torch.library.get_ctx()
        num_recv_tokens = ctx.new_dynamic_size()
        num_expanded_tokens = ctx.new_dynamic_size()
    else:
        # Same worst case as the runtime
        num_recv_tokens = num_ranks * num_max_tokens_per_rank
        num_expanded_tokens = num_recv_tokens * min(num_topk, num_local_experts)
        num_expanded_tokens += (expert_alignment - 1) * num_local_experts
        num_expanded_tokens = align(num_expanded_tokens, expert_alignment)
    num_rows = num_expanded_tokens if do_expand else num_recv_tokens
    int_tensor = x.new_empty
    return (
        x.new_empty(num_rows, x.size(1)),
        topk_idx.new_empty((0,) if do_expand else (num_rows, num_topk)),
        x.new_empty((0,) if topk_weights is None else (num_rows,) if do_expand else (num_rows, num_topk),
                    dtype=torch.float32),
        int_tensor(num_scaleup_ranks, dtype=torch.int32),
        int_tensor(num_local_experts, dtype=torch.int32),
        int_tensor(num_local_experts, dtype=torch.int32),
        int_tensor(num_recv_tokens, num_topk + 2, dtype=torch.int32),
        int_tensor(num_tokens, num_topk, dtype=torch.int32),
        int_tensor(0, dtype=torch.int32),
        int_tensor(0, dtype=torch.int32),
    )


@torch.library.register_fake(add_op_namespace_prefix("ep_cached_dispatch"))
def _ep_cached_dispatch_fake(buffer_id, x, topk_idx, topk_weights, psum_num_recv_tokens_per_scaleup_rank,
                             psum_num_recv_tokens_per_expert, num_unaligned_recv_tokens_per_expert,
                             recv_src_metadata, dst_buffer_slot_idx, token_metadata_at_forward, channel_linked_list,
                             num_expanded_tokens, num_experts, num_max_tokens_per_rank, expert_alignment,
                             num_sms, num_qps, do_expand):
    num_topk = topk_idx.size(1)
    num_rows = num_expanded_tokens if do_expand else recv_src_metadata.size(0)
    weights_shape = (0,) if topk_weights is None else (num_rows,) if do_expand else (num_rows, num_topk)
    return x.new_empty(num_rows, x.size(1)), x.new_empty(weights_shape, dtype=torch.float32)


@torch.library.register_fake(add_op_namespace_prefix("ep_combine"))
def _ep_combine_fake(buffer_id, x, topk_weights, recv_src_metadata, topk_idx, psum_num_recv_tokens_per_scaleup_rank,
                     token_metadata_at_forward, channel_linked_list, num_experts, num_max_tokens_per_rank,
                     num_sms, num_qps, use_expanded_layout):
    num_tokens, num_topk = topk_idx.shape
    weights_shape = (0,) if topk_weights is None else (num_tokens, num_topk)
    return x.new_empty(num_tokens, x.size(1)), x.new_empty(weights_shape, dtype=torch.float32)
