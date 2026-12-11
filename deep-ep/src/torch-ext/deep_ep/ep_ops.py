"""
`EPBuffer.dispatch` and `combine` as Torch ops (`deep_ep.ops.ep_*`), which trace under `torch.compile` and
capture in CUDA graphs.

- They run on the current stream and return tensors only. Rows past the received ones are zero.
- They are differentiable: the backward of a dispatch is a combine and vice versa. `ep_combine` has no
  gradient for `topk_weights`.
- The handle is `psum_num_recv_tokens_per_scaleup_rank`, `psum_num_recv_tokens_per_expert`,
  `recv_src_metadata`, `dst_buffer_slot_idx`, `token_metadata_at_forward` and `channel_linked_list`.
  The last two are the per-channel forwarding metadata of multi-node (hybrid mode) buffers, empty otherwise.
- They take the buffer by `register` id: Torch ops cannot take Python objects. Under `torch.compile` they
  specialize on the id (`int(buffer_id)`), so each buffer gets its own graph.
"""

import itertools
import weakref
from typing import List, Optional, Tuple

import torch

from ._C import get_num_rdma_alignment, get_num_tma_alignment
from ._ops import add_op_namespace_prefix
from .buffers.ep import EPBuffer, EPHandle
from .utils.math import align, ceil_div

_buffers = weakref.WeakValueDictionary()
_ids = itertools.count()


def register(buffer: EPBuffer) -> int:
    """The id the `ep_*` ops take for `buffer`."""
    buffer_id = next(_ids)
    _buffers[buffer_id] = buffer
    return buffer_id


def _zero_padding(rows: torch.Tensor, psum_per_expert: torch.Tensor) -> torch.Tensor:
    # Sync-free outputs are sized for the worst case
    return rows.masked_fill_((torch.arange(rows.size(0), device=rows.device) >= psum_per_expert[-1]).view(-1, 1), 0)


def _ep_handle(buffer, topk_idx, handle, num_expanded_tokens, num_experts, num_max_tokens_per_rank, num_sms):
    (psum_per_scaleup_rank, psum_per_expert, recv_src_metadata, dst_buffer_slot_idx,
     token_metadata_at_forward, channel_linked_list) = handle
    if buffer.num_scaleout_ranks == 1:
        token_metadata_at_forward = channel_linked_list = None
    # The unaligned per-expert counts are only read for zero padding: pass scratch
    return EPHandle(
        do_expand=True,
        num_experts=num_experts,
        expert_alignment=1,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        num_sms=num_sms,
        topk_idx=topk_idx,
        num_recv_tokens=recv_src_metadata.size(0),
        num_expanded_tokens=num_expanded_tokens,
        num_recv_tokens_per_expert_list=[],
        psum_num_recv_tokens_per_scaleup_rank=psum_per_scaleup_rank,
        psum_num_recv_tokens_per_expert=psum_per_expert,
        num_unaligned_recv_tokens_per_expert=torch.empty_like(psum_per_expert),
        recv_src_metadata=recv_src_metadata,
        dst_buffer_slot_idx=dst_buffer_slot_idx,
        token_metadata_at_forward=token_metadata_at_forward,
        channel_linked_list=channel_linked_list,
    )


def _num_channels(buffer, x, num_topk, num_experts, num_sms) -> int:
    # The hybrid channel count of `EPBuffer::dispatch` (`csrc/buffers/ep.hpp`), bounded by shared memory
    tma, rdma = get_num_tma_alignment(), get_num_rdma_alignment()

    def token_bytes(num_hidden_bytes, with_metadata):
        # Top-k indices and weights, plus the source index and linked list slots; then an mbarrier
        num_metadata_bytes = num_topk * 8 + ((1 + num_topk) * 4 if with_metadata else 0)
        return align(align(num_hidden_bytes, tma) + align(num_metadata_bytes, tma), rdma) + align(8, tma)

    num_smem_bytes = torch.cuda.get_device_properties().shared_memory_per_block_optin
    num_notify_bytes = align(buffer.num_ranks + num_experts, 4 * 32) * 4
    num_channels_per_sm = min((num_smem_bytes - num_notify_bytes) // token_bytes(x.size(1) * x.element_size(), True),
                              32 - 4, num_smem_bytes // token_bytes(x.size(1) * 2, False))
    num_channels_per_sm = min(num_channels_per_sm // 2, 8)
    if not buffer.prefer_overlap_with_compute:
        num_channels_per_sm = min(num_channels_per_sm, 4)
    return num_sms * num_channels_per_sm


@torch.library.custom_op(add_op_namespace_prefix("ep_dispatch"), mutates_args=())
def ep_dispatch(buffer_id: int, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor,
                num_experts: int, num_max_tokens_per_rank: int, num_sms: int, do_cpu_sync: bool) -> List[torch.Tensor]:
    recv_x, _, recv_topk_weights, handle, _ = _buffers[int(buffer_id)].dispatch(
        x, topk_idx, topk_weights, num_experts=num_experts, num_max_tokens_per_rank=num_max_tokens_per_rank,
        num_sms=num_sms, do_cpu_sync=do_cpu_sync, do_expand=True)
    if not do_cpu_sync:
        _zero_padding(recv_x, handle.psum_num_recv_tokens_per_expert)
        _zero_padding(recv_topk_weights.view(-1, 1), handle.psum_num_recv_tokens_per_expert)
    # `psum_num_recv_tokens_per_expert` is a slice of a larger tensor: return one of its own
    return [recv_x, recv_topk_weights, handle.psum_num_recv_tokens_per_scaleup_rank,
            handle.psum_num_recv_tokens_per_expert.clone(), handle.recv_src_metadata, handle.dst_buffer_slot_idx,
            *(x.new_empty(0, dtype=torch.int32) if t is None else t
              for t in (handle.token_metadata_at_forward, handle.channel_linked_list))]


@ep_dispatch.register_fake
def _ep_dispatch_fake(buffer_id, x, topk_idx, topk_weights, num_experts, num_max_tokens_per_rank, num_sms, do_cpu_sync):
    buffer = _buffers[int(buffer_id)]
    # Specialize like the id: the worst-case sizes stay static
    num_experts, num_max_tokens_per_rank, num_sms = int(num_experts), int(num_max_tokens_per_rank), int(num_sms)
    num_tokens, num_topk = topk_idx.shape
    num_local_experts = num_experts // buffer.num_ranks
    if do_cpu_sync:
        ctx = torch.library.get_ctx()
        num_recv_tokens, num_rows = ctx.new_dynamic_size(), ctx.new_dynamic_size()
    else:
        # The runtime's worst case
        num_recv_tokens = buffer.num_ranks * num_max_tokens_per_rank
        num_rows = num_recv_tokens * min(num_topk, num_local_experts)
    # `dst_buffer_slot_idx`, `token_metadata_at_forward` and `channel_linked_list`
    layout_shapes = [(num_tokens, num_topk), (0,), (0,)]
    if buffer.num_scaleout_ranks > 1:
        # Hybrid mode lays them out per channel
        num_sms = buffer.get_theoretical_num_sms(num_experts, num_topk) if num_sms == 0 else align(num_sms, 2)
        num_channels = _num_channels(buffer, x, num_topk, num_experts, num_sms)
        num_max_tokens_per_channel = ceil_div(num_max_tokens_per_rank, num_channels)
        num_max_forwarded_tokens = buffer.num_scaleout_ranks * num_max_tokens_per_channel + 1
        layout_shapes = [(num_channels, buffer.num_scaleout_ranks, num_max_tokens_per_channel, num_topk),
                         (num_channels, num_max_forwarded_tokens, 2 + num_topk * 2),
                         (num_channels, num_max_forwarded_tokens, buffer.num_scaleup_ranks)]
    return [
        x.new_empty(num_rows, x.size(1)),
        x.new_empty(num_rows, dtype=torch.float32),
        x.new_empty(buffer.num_scaleup_ranks, dtype=torch.int32),
        x.new_empty(num_local_experts, dtype=torch.int32),
        x.new_empty(num_recv_tokens, num_topk + 2, dtype=torch.int32),
        *(x.new_empty(shape, dtype=torch.int32) for shape in layout_shapes),
    ]


@torch.library.custom_op(add_op_namespace_prefix("ep_cached_dispatch"), mutates_args=())
def ep_cached_dispatch(buffer_id: int, x: torch.Tensor, topk_idx: torch.Tensor, handle: List[torch.Tensor],
                       num_expanded_tokens: int, num_experts: int, num_max_tokens_per_rank: int,
                       num_sms: int) -> torch.Tensor:
    buffer = _buffers[int(buffer_id)]
    ep_handle = _ep_handle(buffer, topk_idx, handle, num_expanded_tokens, num_experts, num_max_tokens_per_rank,
                           num_sms)
    recv_x = buffer.dispatch(x, handle=ep_handle, num_sms=num_sms, do_expand=True)[0]
    return _zero_padding(recv_x, handle[1])


@ep_cached_dispatch.register_fake
def _ep_cached_dispatch_fake(buffer_id, x, topk_idx, handle, num_expanded_tokens, num_experts,
                             num_max_tokens_per_rank, num_sms):
    return x.new_empty(num_expanded_tokens, x.size(1))


@torch.library.custom_op(add_op_namespace_prefix("ep_combine"), mutates_args=())
def ep_combine(buffer_id: int, x: torch.Tensor, topk_idx: torch.Tensor, handle: List[torch.Tensor],
               topk_weights: Optional[torch.Tensor], num_experts: int, num_max_tokens_per_rank: int,
               num_sms: int) -> Tuple[torch.Tensor, torch.Tensor]:
    buffer = _buffers[int(buffer_id)]
    ep_handle = _ep_handle(buffer, topk_idx, handle, x.size(0), num_experts, num_max_tokens_per_rank, num_sms)
    combined_x, combined_topk_weights, _ = buffer.combine(x, ep_handle, topk_weights, num_sms=num_sms)
    return combined_x, x.new_empty(0, dtype=torch.float32) if combined_topk_weights is None else combined_topk_weights


@ep_combine.register_fake
def _ep_combine_fake(buffer_id, x, topk_idx, handle, topk_weights, num_experts, num_max_tokens_per_rank, num_sms):
    num_tokens, num_topk = topk_idx.shape
    weights_shape = (0,) if topk_weights is None else (num_tokens, num_topk)
    return x.new_empty(num_tokens, x.size(1)), x.new_empty(weights_shape, dtype=torch.float32)


def _save_layout(ctx, buffer_id, topk_idx, handle, num_experts, num_max_tokens_per_rank, num_sms):
    ctx.save_for_backward(topk_idx, *handle)
    ctx.args = (buffer_id, num_experts, num_max_tokens_per_rank, num_sms)


def _setup_dispatch(ctx, inputs, output):
    buffer_id, _, topk_idx, _, num_experts, num_max_tokens_per_rank, num_sms, _ = inputs
    _save_layout(ctx, buffer_id, topk_idx, output[2:], num_experts, num_max_tokens_per_rank, num_sms)


def _dispatch_backward(ctx, grads):
    # The combine sends each row's gradient back to its token and sums them
    topk_idx, *handle = ctx.saved_tensors
    buffer_id, num_experts, num_max_tokens_per_rank, num_sms = ctx.args
    grad_x, grad_topk_weights = ep_combine(buffer_id, grads[0].contiguous(), topk_idx, handle,
                                           grads[1].contiguous(), num_experts, num_max_tokens_per_rank, num_sms)
    return None, grad_x, None, grad_topk_weights, None, None, None, None


def _setup_combine(ctx, inputs, output):
    buffer_id, x, topk_idx, handle, _, num_experts, num_max_tokens_per_rank, num_sms = inputs
    _save_layout(ctx, buffer_id, topk_idx, handle, num_experts, num_max_tokens_per_rank, num_sms)
    ctx.num_rows = x.size(0)


def _combine_backward(ctx, grad_x, _):
    if ctx.needs_input_grad[4]:
        raise NotImplementedError("ep_combine has no gradient for topk_weights.")
    # Dispatching the gradient along the forward's layout hands each row its token's gradient
    topk_idx, *handle = ctx.saved_tensors
    buffer_id, num_experts, num_max_tokens_per_rank, num_sms = ctx.args
    grad_rows = ep_cached_dispatch(buffer_id, grad_x.contiguous(), topk_idx, handle, ctx.num_rows,
                                   num_experts, num_max_tokens_per_rank, num_sms)
    # A list input takes a list of gradients
    return None, grad_rows, None, [None] * len(handle), None, None, None, None


ep_dispatch.register_autograd(_dispatch_backward, setup_context=_setup_dispatch)
ep_combine.register_autograd(_combine_backward, setup_context=_setup_combine)
