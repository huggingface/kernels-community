import torch
import torch.nn as nn

from .bienenelfe1_1 import bienenelfe1_1_select
from .deepseek_v4 import deepseek_v4_select
from .deepseek_v32 import deepseek_v32_select
from .glm5_next import glm5_next_select
from .hy_v4 import hy_v4_select
from .minimax_m3_vl import minimax_m3_vl_select
from .qwen4 import qwen4_select


# Each layer replaces the forward of the `transformers` layer with the same name. It scores and selects a chunk of
# queries at a time, so that the scores grow linearly with the sequence.


class DeepseekV32IndexerSelector(nn.Module):
    can_torch_compile = True

    @torch.no_grad()
    def forward(self, q, k, hidden_states, attention_mask, **kwargs):
        return deepseek_v32_select(
            q, k, hidden_states, attention_mask, self.weights_proj, self.n_heads, self.softmax_scale, self.index_topk
        )


class AXK2IndexerSelector(nn.Module):
    can_torch_compile = True

    @torch.no_grad()
    def forward(self, q, k, hidden_states, attention_mask, **kwargs):
        return deepseek_v32_select(
            q, k, hidden_states, attention_mask, self.weights_proj, self.n_heads, self.softmax_scale, self.index_topk
        )


class GlmMoeDsaIndexerSelector(nn.Module):
    can_torch_compile = True

    @torch.no_grad()
    def forward(self, q, k, hidden_states, attention_mask, **kwargs):
        return deepseek_v32_select(
            q, k, hidden_states, attention_mask, self.weights_proj, self.n_heads, self.softmax_scale, self.index_topk
        )


class MistralLarge4TextIndexerSelector(nn.Module):
    can_torch_compile = True

    @torch.no_grad()
    def forward(self, q, k, hidden_states, attention_mask, **kwargs):
        return deepseek_v32_select(
            q, k, hidden_states, attention_mask, self.weights_proj, self.n_heads, self.softmax_scale, self.index_topk
        )


class Dots3NoteTextIndexerSelector(nn.Module):
    can_torch_compile = True

    @torch.no_grad()
    def forward(self, q, k, hidden_states, attention_mask, **kwargs):
        return deepseek_v32_select(
            q, k, hidden_states, attention_mask, self.weights_proj, self.n_heads, self.softmax_scale, self.index_topk
        )


class HYV4IndexerSelector(nn.Module):
    can_torch_compile = True

    @torch.no_grad()
    def forward(self, q, k, hidden_states, attention_mask, **kwargs):
        return hy_v4_select(
            q, k, hidden_states, attention_mask, self.weights_proj, self.n_heads, self.softmax_scale, self.index_topk
        )


class HYV4VLIndexerSelector(nn.Module):
    can_torch_compile = True

    @torch.no_grad()
    def forward(self, q, k, hidden_states, attention_mask, **kwargs):
        return hy_v4_select(
            q, k, hidden_states, attention_mask, self.weights_proj, self.n_heads, self.softmax_scale, self.index_topk
        )


class Glm5NextTextIndexerSelector(nn.Module):
    can_torch_compile = True

    @torch.no_grad()
    def forward(self, q, k, hidden_states, attention_mask, **kwargs):
        return glm5_next_select(
            q,
            k,
            hidden_states,
            attention_mask,
            self.weights_proj,
            self.n_heads,
            self.softmax_scale,
            self.index_topk,
            self.index_kpool,
            self.index_kpool_always_select_tail,
        )


class Qwen4ExpTextIndexerSelector(nn.Module):
    can_torch_compile = True

    @torch.no_grad()
    def forward(self, q, k, attention_mask, **kwargs):
        return qwen4_select(q, k, attention_mask, self.index_head_dim, self.token_budget, self.compress_ratio)


class Qwen4TextIndexerSelector(nn.Module):
    can_torch_compile = True

    @torch.no_grad()
    def forward(self, q, k, attention_mask, **kwargs):
        return qwen4_select(q, k, attention_mask, self.index_head_dim, self.token_budget, self.compress_ratio)


class Qwen4MoeTextIndexerSelector(nn.Module):
    can_torch_compile = True

    @torch.no_grad()
    def forward(self, q, k, attention_mask, **kwargs):
        return qwen4_select(q, k, attention_mask, self.index_head_dim, self.token_budget, self.compress_ratio)


class DeepseekV4IndexerSelector(nn.Module):
    can_torch_compile = True

    @torch.no_grad()
    def forward(self, q, compressed_kv, hidden_states, attention_mask, **kwargs):
        return deepseek_v4_select(
            q,
            compressed_kv,
            hidden_states,
            attention_mask,
            self.weights_proj,
            self.weights_scaling,
            self.softmax_scale,
            self.compress_rate,
            self.index_topk,
        )


class MiniMaxM3VLIndexerSelector(nn.Module):
    can_torch_compile = True

    @torch.no_grad()
    def forward(self, idx_q, idx_k, attention_mask, **kwargs):
        return minimax_m3_vl_select(
            idx_q,
            idx_k,
            attention_mask,
            self.block_size,
            self.local_blocks,
            self.topk_blocks,
            self.num_heads,
            self.config._attn_implementation in ("eager", "sdpa"),
        )


class Bienenelfe1_1IndexerSelector(nn.Module):
    can_torch_compile = True

    @torch.no_grad()
    def forward(self, q, k, summaries, attention_mask, index_pool=None, **kwargs):
        return bienenelfe1_1_select(
            q,
            k,
            summaries,
            attention_mask,
            index_pool,
            self.compression,
            self.topk,
            self.num_sink_tokens,
            self.num_local_tokens,
            self.head_weight,
            self.pool_size,
        )


class Kolibri1_1IndexerSelector(nn.Module):
    can_torch_compile = True

    @torch.no_grad()
    def forward(self, q, k, summaries, attention_mask, index_pool=None, **kwargs):
        return bienenelfe1_1_select(
            q,
            k,
            summaries,
            attention_mask,
            index_pool,
            self.compression,
            self.topk,
            self.num_sink_tokens,
            self.num_local_tokens,
            self.head_weight,
            self.pool_size,
        )
