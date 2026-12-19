import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Each chunk keeps its fp32 `[B, chunk, H, T]` scores under this many bytes (vLLM caps its indexer logits at 512 MiB)
MAX_SCORES_BYTES = 512 * 1024**2


def _chunks(seq_len: int, bytes_per_query: int):
    chunk_size = max(1, MAX_SCORES_BYTES // bytes_per_query)
    for start in range(0, seq_len, chunk_size):
        yield slice(start, min(start + chunk_size, seq_len))


def _query_rows(attention_mask: torch.Tensor, seq_len: int):
    """Valid-token count and packed-sequence start of every query, over the whole sequence."""
    counts = attention_mask[:, -(seq_len + 1) :, None]
    increments = counts.diff(dim=1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)
    # A jump in the counts marks a new packed sequence
    sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]
    return query_counts, sequence_starts


def _topk(scores: torch.Tensor, budget: int) -> torch.Tensor:
    top_scores, indices = scores.topk(min(budget, scores.shape[-1]), dim=-1)
    return indices.masked_fill(top_scores == float("-inf"), -1)


def _pad(indices: torch.Tensor, budget: int) -> torch.Tensor:
    if indices.shape[-1] < budget:
        indices = F.pad(indices, (0, budget - indices.shape[-1]), value=-1)
    return indices


def _ranks_to_kv_indices(attention_mask: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    return (
        torch.searchsorted(attention_mask, indices.flatten(1), right=True, out_int32=True).reshape_as(indices)
        - 1
        + attention_mask[0, 0]
    )


def _select_tokens(scores, query_counts, sequence_starts, budget):
    candidates = torch.arange(scores.shape[-1], device=scores.device)
    invalid = (candidates < sequence_starts) | (candidates >= query_counts)
    return _topk(scores.masked_fill(invalid, float("-inf")), budget)


def _select_groups(scores, query_counts, sequence_starts, budget, group_size, include_tail):
    complete_groups = query_counts // group_size
    candidates = torch.arange(scores.shape[-1], device=scores.device)
    invalid = (candidates < sequence_starts // group_size) | (candidates >= complete_groups)
    groups = _topk(scores.masked_fill(invalid, float("-inf")), budget // group_size)

    # Expand groups into valid-token ranks, keeping -1 for unavailable selections
    offsets = torch.arange(group_size, device=scores.device)
    indices = (groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
    indices = _pad(indices, budget)
    if include_tail:
        tail = complete_groups * group_size + offsets[:-1]
        indices = torch.cat((indices, tail.masked_fill(tail >= query_counts, -1)), dim=-1)
    return indices


def _head_weights(module, hidden_states):
    # Over the whole sequence: in bf16, the projection rounds differently with another number of queries
    return module.weights_proj(hidden_states.to(module.weights_proj.weight.dtype)).float() * module.n_heads**-0.5


def _score(q, k, weights, scale):
    scores = F.relu(torch.einsum("bqhd,bkd->bqhk", q.float(), k.float()) * scale)
    return torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)


def _select_dsa_tokens(q, k, weights, scale, attention_mask, budget):
    attention_mask = torch.atleast_2d(attention_mask)
    query_counts, sequence_starts = _query_rows(attention_mask, q.shape[1])
    indices = []
    for chunk in _chunks(q.shape[1], 4 * q.shape[0] * q.shape[2] * k.shape[-2]):
        scores = _score(q[:, chunk], k, weights[:, chunk], scale)
        ranks = _select_tokens(scores, query_counts[:, chunk], sequence_starts[:, chunk], budget)
        indices.append(_ranks_to_kv_indices(attention_mask, _pad(ranks, budget)))
    return torch.cat(indices, dim=1)


class DeepseekV32IndexerSelector(nn.Module):
    """Scores and selects a chunk of queries at a time, so the scores grow linearly with the sequence."""

    @torch.no_grad()
    def forward(self, q, k, hidden_states, attention_mask, **kwargs):
        weights = _head_weights(self, hidden_states)
        return _select_dsa_tokens(q, k, weights, self.softmax_scale, attention_mask, self.index_topk)


class AXK2IndexerSelector(DeepseekV32IndexerSelector):
    pass


class GlmMoeDsaIndexerSelector(DeepseekV32IndexerSelector):
    pass


class MistralLarge4TextIndexerSelector(DeepseekV32IndexerSelector):
    pass


class Dots3NoteTextIndexerSelector(DeepseekV32IndexerSelector):
    pass


class HYV4IndexerSelector(nn.Module):
    @torch.no_grad()
    def forward(self, q, k, hidden_states, attention_mask, **kwargs):
        # The softmax scale applies to the weights, not to the scores
        weights = _head_weights(self, hidden_states) * self.softmax_scale
        return _select_dsa_tokens(q, k, weights, 1.0, attention_mask, self.index_topk)


class HYV4VLIndexerSelector(HYV4IndexerSelector):
    pass


class Glm5NextTextIndexerSelector(nn.Module):
    @torch.no_grad()
    def forward(self, q, k, hidden_states, attention_mask, **kwargs):
        attention_mask = torch.atleast_2d(attention_mask)
        query_counts, sequence_starts = _query_rows(attention_mask, q.shape[1])
        weights = _head_weights(self, hidden_states)
        indices = []
        for chunk in _chunks(q.shape[1], 4 * q.shape[0] * q.shape[2] * k.shape[-2]):
            scores = _score(q[:, chunk], k, weights[:, chunk], self.softmax_scale)
            ranks = _select_groups(
                scores,
                query_counts[:, chunk],
                sequence_starts[:, chunk],
                self.index_topk,
                self.index_kpool,
                self.index_kpool_always_select_tail,
            )
            indices.append(_ranks_to_kv_indices(attention_mask, ranks))
        return torch.cat(indices, dim=1)


class Qwen4ExpTextIndexerSelector(nn.Module):
    @torch.no_grad()
    def forward(self, q, k, attention_mask, **kwargs):
        attention_mask = torch.atleast_2d(attention_mask)
        query_counts, sequence_starts = _query_rows(attention_mask, q.shape[1])
        indices = []
        for chunk in _chunks(q.shape[1], 4 * q.shape[0] * q.shape[2] * k.shape[-2]):
            scores = torch.einsum("bqhd,bkd->bqhk", q[:, chunk].float(), k.float())
            scores = scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)
            ranks = _select_groups(
                scores,
                query_counts[:, chunk],
                sequence_starts[:, chunk],
                self.token_budget,
                self.compress_ratio,
                True,
            )
            indices.append(_ranks_to_kv_indices(attention_mask, ranks))
        return torch.cat(indices, dim=1)


class Qwen4TextIndexerSelector(Qwen4ExpTextIndexerSelector):
    pass


class Qwen4MoeTextIndexerSelector(Qwen4ExpTextIndexerSelector):
    pass


class DeepseekV4IndexerSelector(nn.Module):
    @torch.no_grad()
    def forward(self, q, compressed_kv, hidden_states, attention_mask, **kwargs):
        query_counts, _ = _query_rows(attention_mask, q.shape[1])
        candidates = torch.arange(compressed_kv.shape[-2], device=q.device)
        weights = self.weights_proj(hidden_states).float() * self.weights_scaling
        indices = []
        for chunk in _chunks(q.shape[1], 4 * q.shape[0] * q.shape[2] * compressed_kv.shape[-2]):
            scores = torch.einsum("bshd,btd->bsht", q[:, chunk].float(), compressed_kv.float())
            scores = F.relu(scores) * self.softmax_scale
            scores = (scores * weights[:, chunk].unsqueeze(-1)).sum(dim=2)
            # Only complete groups are visible
            scores = scores.masked_fill(candidates >= query_counts[:, chunk] // self.compress_rate, float("-inf"))
            indices.append(_topk(scores, self.index_topk))
        return torch.cat(indices, dim=1)


class MiniMaxM3VLIndexerSelector(nn.Module):
    @torch.no_grad()
    def forward(self, idx_q, idx_k, attention_mask, **kwargs):
        q_len = idx_q.shape[2]
        # Blocks are anchored to physical KV slots, not valid-token ranks.
        physical_counts = torch.arange(attention_mask.shape[-1], device=attention_mask.device) + attention_mask[:, :1]
        query_positions = physical_counts[:, -q_len:] - 1

        # Recover the padding mask, accounting for the negative static-cache prefix.
        k_len = idx_k.shape[2]
        key_positions = torch.arange(k_len, device=idx_k.device)
        mask_positions = (key_positions - attention_mask[:, :1]).clamp_max(attention_mask.shape[-1] - 2)
        key_valid = attention_mask.diff(dim=-1).gather(1, mask_positions) > 0
        num_blocks = -(-k_len // self.block_size)
        expand = self.config._attn_implementation in ("eager", "sdpa")

        block_indices, token_indices = [], []
        for chunk in _chunks(q_len, 4 * idx_q.shape[0] * idx_q.shape[1] * k_len):
            positions = query_positions[:, chunk]
            visible = (key_positions <= positions[..., None]) & key_valid[:, None, :]

            scores = torch.matmul(idx_q[:, :, chunk].float(), idx_k.float().transpose(-1, -2))
            scores = scores.masked_fill(~visible[:, None], float("-inf"))

            # Max-pool scores within each block.
            if pad := num_blocks * self.block_size - k_len:
                scores = F.pad(scores, (0, pad), value=float("-inf"))
            block_scores = scores.unflatten(-1, (num_blocks, self.block_size)).amax(dim=-1)

            # Prioritize local blocks that contain at least one valid key.
            if self.local_blocks > 0:
                block_positions = torch.arange(block_scores.shape[-1], device=idx_k.device)
                distance = positions[..., None] // self.block_size - block_positions
                local = (distance >= 0) & (distance < self.local_blocks)
                block_scores = block_scores.masked_fill(local[:, None] & (block_scores != float("-inf")), float("inf"))

            blocks = _topk(block_scores, self.topk_blocks)
            block_indices.append(blocks)
            if expand:
                # Expand selected blocks and reuse the visibility mask.
                offsets = torch.arange(self.block_size, device=idx_k.device)
                indices = (blocks[..., None] * self.block_size + offsets).flatten(-2).clamp_min(-1)
                visible = visible[:, None].expand(-1, self.num_heads, -1, -1)
                valid = visible.gather(-1, indices.clamp(0, k_len - 1)) & (indices < k_len)
                token_indices.append(indices.masked_fill(~valid, -1))

        block_indices = torch.cat(block_indices, dim=2)
        return block_indices, torch.cat(token_indices, dim=2) if expand else None


def _topk_stable(scores: torch.Tensor, budget: int) -> torch.Tensor:
    k = min(budget, scores.shape[-1])
    top_scores, indices = scores.sort(dim=-1, descending=True, stable=True)
    top_scores, indices = top_scores[..., :k], indices[..., :k]
    return indices.masked_fill(top_scores == float("-inf"), -1)


def _selection_mask(indices: torch.Tensor, length: int) -> torch.Tensor:
    valid = indices.ge(0) & indices.lt(length)
    mask = torch.zeros(*indices.shape[:-1], length + 1, dtype=torch.bool, device=indices.device)
    mask.scatter_(-1, torch.where(valid, indices, length).long(), True)
    return mask[..., :length].contiguous()


class Bienenelfe1_1IndexerSelector(nn.Module):
    @torch.no_grad()
    def forward(self, q, k, summaries, attention_mask, index_pool=None, **kwargs):
        seq_length, kv_length = q.shape[1], k.shape[1]
        group_size = self.compression
        budget = self.topk + self.num_sink_tokens + self.num_local_tokens
        positions = torch.arange(kv_length, device=k.device)
        lengths = attention_mask[:, -seq_length:].unsqueeze(-1)
        counts = attention_mask[:, -(seq_length + 1) :, None]
        query_counts = counts[:, 1:].masked_fill(counts.diff(dim=1) == 0, 0)

        indices, pools = [], []
        for chunk in _chunks(seq_length, 4 * q.shape[0] * q.shape[2] * kv_length):
            chunk_lengths, chunk_counts = lengths[:, chunk], query_counts[:, chunk]
            pool = None if index_pool is None else index_pool[:, chunk]

            if summaries is not None:
                blocks = torch.arange(summaries.shape[1], device=k.device)
                scores = torch.einsum("bqhd,bkd->bqhk", q[:, chunk], summaries)
                scores = scores.relu().sum(dim=-2) * self.head_weight
                # Incomplete groups compete with a zero score
                scores = scores.masked_fill(blocks >= chunk_lengths // group_size, 0)
                group_end = (chunk_counts + group_size - 1) // group_size
                scores = scores.masked_fill(blocks >= group_end, float("-inf"))
                pool = _selection_mask(_topk_stable(scores, self.pool_size // group_size), summaries.shape[1])
                pools.append(pool)

            scores = torch.einsum("bqhd,bkd->bqhk", q[:, chunk], k)
            scores = scores.relu().sum(dim=-2) * self.head_weight

            # Restrict selection to the pool, except for short contexts
            if pool is not None:
                token_pool = pool.repeat_interleave(group_size, dim=-1)[..., :kv_length]
                scores = scores.masked_fill(~token_pool & (chunk_lengths > budget), float("-inf"))

            # Always select sink and local tokens
            mandatory = (positions < self.num_sink_tokens) | (positions >= chunk_lengths - self.num_local_tokens)
            scores = scores.masked_fill(mandatory, float("inf"))

            scores = scores.masked_fill(positions >= chunk_counts, float("-inf"))
            selected = _topk_stable(scores, budget)
            selected = _pad(selected.masked_fill(selected >= chunk_counts, -1), budget)
            indices.append(_ranks_to_kv_indices(attention_mask, selected))

        return torch.cat(indices, dim=1), torch.cat(pools, dim=1) if pools else index_pool


class Kolibri1_1IndexerSelector(Bienenelfe1_1IndexerSelector):
    pass
