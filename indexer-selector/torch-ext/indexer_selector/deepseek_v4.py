import torch
import torch.nn.functional as F

from . import _common


def deepseek_v4_select(
    q,
    compressed_kv,
    hidden_states,
    attention_mask,
    weights_proj,
    weights_scaling,
    softmax_scale,
    compress_rate,
    index_topk,
):
    """DeepSeek-V4: the top compressed entries of each query."""
    query_counts, _ = _common.query_rows(attention_mask, q.shape[1])
    candidates = torch.arange(compressed_kv.shape[-2], device=q.device)
    weights = weights_proj(hidden_states).float() * weights_scaling
    indices = []
    for chunk in _common.chunks(q.shape[1], 4 * q.shape[0] * q.shape[2] * compressed_kv.shape[-2]):
        scores = torch.einsum("bshd,btd->bsht", q[:, chunk].float(), compressed_kv.float())
        scores = F.relu(scores) * softmax_scale
        scores = (scores * weights[:, chunk].unsqueeze(-1)).sum(dim=2)
        # Only complete groups are visible
        scores = scores.masked_fill(candidates >= query_counts[:, chunk] // compress_rate, float("-inf"))
        indices.append(_common.topk(scores, index_topk))
    return torch.cat(indices, dim=1)
