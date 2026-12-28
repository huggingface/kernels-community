from . import _common


def deepseek_v32_select(q, k, hidden_states, attention_mask, weights_proj, n_heads, softmax_scale, index_topk):
    """DeepSeek-V3.2 and the models built on its indexer: the top tokens of each query."""
    weights = _common.head_weights(weights_proj, hidden_states, n_heads)
    return _common.select_dsa_tokens(q, k, weights, softmax_scale, attention_mask, index_topk)
