import torch
import torch.nn.functional as F


# Each chunk keeps its fp32 `[B, chunk, H, T]` scores under this many bytes (vLLM caps its indexer logits at 512 MiB)
MAX_SCORES_BYTES = 512 * 1024**2


def chunks(seq_len: int, bytes_per_query: int) -> list[slice]:
    chunk_size = max(1, MAX_SCORES_BYTES // bytes_per_query)
    # One chunk without a loop, so that a compiled forward is reused for every length that fits
    if seq_len <= chunk_size:
        return [slice(None)]
    return [slice(start, min(start + chunk_size, seq_len)) for start in range(0, seq_len, chunk_size)]


def query_rows(attention_mask: torch.Tensor, seq_len: int):
    """Valid-token count and packed-sequence start of every query, over the whole sequence."""
    counts = attention_mask[:, -(seq_len + 1) :, None]
    increments = counts.diff(dim=1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)
    # A jump in the counts marks a new packed sequence
    sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]
    return query_counts, sequence_starts


def topk(scores: torch.Tensor, budget: int) -> torch.Tensor:
    top_scores, indices = scores.topk(min(budget, scores.shape[-1]), dim=-1)
    return indices.masked_fill(top_scores == float("-inf"), -1)


def pad(indices: torch.Tensor, budget: int) -> torch.Tensor:
    if indices.shape[-1] < budget:
        indices = F.pad(indices, (0, budget - indices.shape[-1]), value=-1)
    return indices


def ranks_to_kv_indices(attention_mask: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    return (
        torch.searchsorted(attention_mask, indices.flatten(1), right=True, out_int32=True).reshape_as(indices)
        - 1
        + attention_mask[0, 0]
    )


def select_tokens(scores, query_counts, sequence_starts, budget):
    candidates = torch.arange(scores.shape[-1], device=scores.device)
    invalid = (candidates < sequence_starts) | (candidates >= query_counts)
    return topk(scores.masked_fill(invalid, float("-inf")), budget)


def select_groups(scores, query_counts, sequence_starts, budget, group_size, include_tail):
    complete_groups = query_counts // group_size
    candidates = torch.arange(scores.shape[-1], device=scores.device)
    invalid = (candidates < sequence_starts // group_size) | (candidates >= complete_groups)
    groups = topk(scores.masked_fill(invalid, float("-inf")), budget // group_size)

    # Expand groups into valid-token ranks, keeping -1 for unavailable selections
    offsets = torch.arange(group_size, device=scores.device)
    indices = (groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
    indices = pad(indices, budget)
    if include_tail:
        tail = complete_groups * group_size + offsets[:-1]
        indices = torch.cat((indices, tail.masked_fill(tail >= query_counts, -1)), dim=-1)
    return indices


def head_weights(weights_proj, hidden_states, n_heads):
    # Over the whole sequence: in bf16, the projection rounds differently with another number of queries
    return weights_proj(hidden_states.to(weights_proj.weight.dtype)).float() * n_heads**-0.5


def dsa_scores(q, k, weights, scale):
    scores = F.relu(torch.einsum("bqhd,bkd->bqhk", q.float(), k.float()) * scale)
    return torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)


def select_dsa_tokens(q, k, weights, scale, attention_mask, budget):
    attention_mask = torch.atleast_2d(attention_mask)
    query_counts, sequence_starts = query_rows(attention_mask, q.shape[1])
    indices = []
    for chunk in chunks(q.shape[1], 4 * q.shape[0] * q.shape[2] * k.shape[-2]):
        scores = dsa_scores(q[:, chunk], k, weights[:, chunk], scale)
        ranks = select_tokens(scores, query_counts[:, chunk], sequence_starts[:, chunk], budget)
        indices.append(ranks_to_kv_indices(attention_mask, pad(ranks, budget)))
    return torch.cat(indices, dim=1)
