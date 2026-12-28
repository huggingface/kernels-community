from . import _common


def hy_v4_select(q, k, hidden_states, attention_mask, weights_proj, n_heads, softmax_scale, index_topk):
    """HY-V4: as DeepSeek-V3.2, but the softmax scale applies to the head weights, not to the scores."""
    weights = _common.head_weights(weights_proj, hidden_states, n_heads) * softmax_scale
    return _common.select_dsa_tokens(q, k, weights, 1.0, attention_mask, index_topk)
