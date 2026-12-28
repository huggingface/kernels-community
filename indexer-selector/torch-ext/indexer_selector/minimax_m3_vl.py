import torch
import torch.nn.functional as F

from . import _common


def minimax_m3_vl_select(
    idx_q, idx_k, attention_mask, block_size, local_blocks, topk_blocks, num_heads, expand_tokens
):
    """MiniMax-M3-VL: the top blocks of keys of each query and head, and their tokens when `expand_tokens`."""
    q_len = idx_q.shape[2]
    # Blocks are anchored to physical KV slots, not valid-token ranks.
    physical_counts = torch.arange(attention_mask.shape[-1], device=attention_mask.device) + attention_mask[:, :1]
    query_positions = physical_counts[:, -q_len:] - 1

    # Recover the padding mask, accounting for the negative static-cache prefix.
    k_len = idx_k.shape[2]
    key_positions = torch.arange(k_len, device=idx_k.device)
    mask_positions = (key_positions - attention_mask[:, :1]).clamp_max(attention_mask.shape[-1] - 2)
    key_valid = attention_mask.diff(dim=-1).gather(1, mask_positions) > 0
    num_blocks = -(-k_len // block_size)

    block_indices, token_indices = [], []
    for chunk in _common.chunks(q_len, 4 * idx_q.shape[0] * idx_q.shape[1] * k_len):
        positions = query_positions[:, chunk]
        visible = (key_positions <= positions[..., None]) & key_valid[:, None, :]

        scores = torch.matmul(idx_q[:, :, chunk].float(), idx_k.float().transpose(-1, -2))
        scores = scores.masked_fill(~visible[:, None], float("-inf"))

        # Max-pool scores within each block.
        if pad := num_blocks * block_size - k_len:
            scores = F.pad(scores, (0, pad), value=float("-inf"))
        block_scores = scores.unflatten(-1, (num_blocks, block_size)).amax(dim=-1)

        # Prioritize local blocks that contain at least one valid key.
        if local_blocks > 0:
            block_positions = torch.arange(block_scores.shape[-1], device=idx_k.device)
            distance = positions[..., None] // block_size - block_positions
            local = (distance >= 0) & (distance < local_blocks)
            block_scores = block_scores.masked_fill(local[:, None] & (block_scores != float("-inf")), float("inf"))

        blocks = _common.topk(block_scores, topk_blocks)
        block_indices.append(blocks)
        if expand_tokens:
            # Expand selected blocks and reuse the visibility mask.
            offsets = torch.arange(block_size, device=idx_k.device)
            indices = (blocks[..., None] * block_size + offsets).flatten(-2).clamp_min(-1)
            visible = visible[:, None].expand(-1, num_heads, -1, -1)
            valid = visible.gather(-1, indices.clamp(0, k_len - 1)) & (indices < k_len)
            token_indices.append(indices.masked_fill(~valid, -1))

    block_indices = torch.cat(block_indices, dim=2)
    return block_indices, torch.cat(token_indices, dim=2) if expand_tokens else None
