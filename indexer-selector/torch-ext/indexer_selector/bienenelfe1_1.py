import torch

from . import _common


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


def bienenelfe1_1_select(
    q,
    k,
    summaries,
    attention_mask,
    index_pool,
    compression,
    topk,
    num_sink_tokens,
    num_local_tokens,
    head_weight,
    pool_size,
):
    """Bienenelfe-1.1 and Kolibri-1.1: a pool of key groups, then the top tokens of each query inside the pool."""
    seq_length, kv_length = q.shape[1], k.shape[1]
    group_size = compression
    budget = topk + num_sink_tokens + num_local_tokens
    positions = torch.arange(kv_length, device=k.device)
    lengths = attention_mask[:, -seq_length:].unsqueeze(-1)
    counts = attention_mask[:, -(seq_length + 1) :, None]
    query_counts = counts[:, 1:].masked_fill(counts.diff(dim=1) == 0, 0)

    indices, pools = [], []
    for chunk in _common.chunks(seq_length, 4 * q.shape[0] * q.shape[2] * kv_length):
        chunk_lengths, chunk_counts = lengths[:, chunk], query_counts[:, chunk]
        pool = None if index_pool is None else index_pool[:, chunk]

        if summaries is not None:
            blocks = torch.arange(summaries.shape[1], device=k.device)
            scores = torch.einsum("bqhd,bkd->bqhk", q[:, chunk], summaries)
            scores = scores.relu().sum(dim=-2) * head_weight
            # Incomplete groups compete with a zero score
            scores = scores.masked_fill(blocks >= chunk_lengths // group_size, 0)
            group_end = (chunk_counts + group_size - 1) // group_size
            scores = scores.masked_fill(blocks >= group_end, float("-inf"))
            pool = _selection_mask(_topk_stable(scores, pool_size // group_size), summaries.shape[1])
            pools.append(pool)

        scores = torch.einsum("bqhd,bkd->bqhk", q[:, chunk], k)
        scores = scores.relu().sum(dim=-2) * head_weight

        # Restrict selection to the pool, except for short contexts
        if pool is not None:
            token_pool = pool.repeat_interleave(group_size, dim=-1)[..., :kv_length]
            scores = scores.masked_fill(~token_pool & (chunk_lengths > budget), float("-inf"))

        # Always select sink and local tokens
        mandatory = (positions < num_sink_tokens) | (positions >= chunk_lengths - num_local_tokens)
        scores = scores.masked_fill(mandatory, float("inf"))

        scores = scores.masked_fill(positions >= chunk_counts, float("-inf"))
        selected = _topk_stable(scores, budget)
        selected = _common.pad(selected.masked_fill(selected >= chunk_counts, -1), budget)
        indices.append(_common.ranks_to_kv_indices(attention_mask, selected))

    return torch.cat(indices, dim=1), torch.cat(pools, dim=1) if pools else index_pool
