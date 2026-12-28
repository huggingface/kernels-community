import math

import torch

from . import _common


def qwen4_select(q, k, attention_mask, index_head_dim, token_budget, compress_ratio):
    """Qwen4 and Qwen4-Exp: scores compressed groups of keys and expands the top groups into tokens."""
    attention_mask = torch.atleast_2d(attention_mask)
    query_counts, sequence_starts = _common.query_rows(attention_mask, q.shape[1])
    indices = []
    for chunk in _common.chunks(q.shape[1], 4 * q.shape[0] * q.shape[2] * k.shape[-2]):
        scores = torch.einsum("bqhd,bkd->bqhk", q[:, chunk].float(), k.float())
        scores = scores.relu().sum(dim=-2) / math.sqrt(index_head_dim)
        ranks = _common.select_groups(
            scores, query_counts[:, chunk], sequence_starts[:, chunk], token_budget, compress_ratio, True
        )
        indices.append(_common.ranks_to_kv_indices(attention_mask, ranks))
    return torch.cat(indices, dim=1)
