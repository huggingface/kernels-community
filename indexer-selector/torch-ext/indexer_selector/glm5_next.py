import torch

from . import _common


def glm5_next_select(
    q, k, hidden_states, attention_mask, weights_proj, n_heads, softmax_scale, index_topk, kpool, select_tail
):
    """GLM-5-Next: scores pooled groups of keys and expands the top groups into tokens."""
    attention_mask = torch.atleast_2d(attention_mask)
    query_counts, sequence_starts = _common.query_rows(attention_mask, q.shape[1])
    weights = _common.head_weights(weights_proj, hidden_states, n_heads)
    indices = []
    for chunk in _common.chunks(q.shape[1], 4 * q.shape[0] * q.shape[2] * k.shape[-2]):
        scores = _common.dsa_scores(q[:, chunk], k, weights[:, chunk], softmax_scale)
        ranks = _common.select_groups(
            scores, query_counts[:, chunk], sequence_starts[:, chunk], index_topk, kpool, select_tail
        )
        indices.append(_common.ranks_to_kv_indices(attention_mask, ranks))
    return torch.cat(indices, dim=1)
