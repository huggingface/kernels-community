"""Every selector layer against transformers' default implementation, copied below.

The indices must match exactly, with one query per chunk and with all of them in a single chunk. With thousands of
candidates, they can only differ between scores that are equal up to float32 rounding.
"""

import copy
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._dynamo.testing import CompileCounter

import kernels
from kernels import LayerRepository, Mode, kernelize, use_kernel_forward_from_hub, use_kernel_mapping


if not (torch.cuda.is_available() or torch.xpu.is_available()):
    pytest.skip("needs a CUDA, ROCm or XPU device", allow_module_level=True)

# ROCm GPUs are "cuda" devices in PyTorch, but "rocm" devices for kernelize
DEVICE = "xpu" if torch.xpu.is_available() else "cuda"
KERNEL_DEVICE = "rocm" if torch.version.hip else DEVICE

REPO_ID = "kernels-community/indexer-selector"
kernel = kernels.get_kernel("kernels-community/indexer-selector", version=1)
layers, common = kernel.layers, kernel._common

HIDDEN, HEADS, HEAD_DIM, GROUP_SIZE = 64, 16, 32, 4
SEQ_LEN = 37


def select_topk_indices(scores, budget, deterministic=False):
    k = min(budget, scores.shape[-1])
    if deterministic:
        top_scores, indices = scores.sort(dim=-1, descending=True, stable=True)
        top_scores, indices = top_scores[..., :k], indices[..., :k]
    else:
        top_scores, indices = scores.topk(k, dim=-1)
    return indices.masked_fill(top_scores == float("-inf"), -1)


def query_rows(scores, attention_mask):
    counts = attention_mask[:, -(scores.shape[-2] + 1) :, None]
    increments = counts.diff(dim=1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)
    sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]
    return query_counts, sequence_starts


def ranks_to_kv_indices(attention_mask, indices, budget):
    if indices.shape[-1] < budget:
        indices = F.pad(indices, (0, budget - indices.shape[-1]), value=-1)
    ranks = indices.flatten(1)
    return torch.searchsorted(attention_mask, ranks, right=True).reshape_as(indices) - 1 + attention_mask[0, 0]


def select_tokens(scores, attention_mask, budget):
    """`select_indexer_tokens` of DeepSeek-V3.2."""
    attention_mask = torch.atleast_2d(attention_mask)
    query_counts, first_token = query_rows(scores, attention_mask)
    candidates = torch.arange(scores.shape[-1], device=scores.device)
    invalid = (candidates < first_token) | (candidates >= query_counts)
    indices = select_topk_indices(scores.masked_fill(invalid, float("-inf")), budget)
    return ranks_to_kv_indices(attention_mask, indices, budget)


def select_complete_groups(scores, attention_mask, budget, group_size, include_tail=True):
    """`select_compression_indices` of GLM-5-Next and Qwen4."""
    attention_mask = torch.atleast_2d(attention_mask)
    query_counts, sequence_starts = query_rows(scores, attention_mask)
    complete_groups = query_counts // group_size
    candidates = torch.arange(scores.shape[-1], device=scores.device)
    invalid = (candidates < sequence_starts // group_size) | (candidates >= complete_groups)
    groups = select_topk_indices(scores.masked_fill(invalid, float("-inf")), budget // group_size)

    offsets = torch.arange(group_size, device=scores.device)
    indices = (groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
    if indices.shape[-1] < budget:
        indices = F.pad(indices, (0, budget - indices.shape[-1]), value=-1)
    if include_tail:
        tail = complete_groups * group_size + offsets[:-1]
        indices = torch.cat((indices, tail.masked_fill(tail >= query_counts, -1)), dim=-1)
    return ranks_to_kv_indices(attention_mask, indices, budget)


def select_any_groups(scores, attention_mask, budget, group_size=1, return_groups=False):
    """`select_compression_indices` of Bienenelfe-1.1."""
    query_counts, _ = query_rows(scores, attention_mask)
    candidates = torch.arange(scores.shape[-1], device=scores.device)
    scores = scores.masked_fill(candidates >= (query_counts + group_size - 1) // group_size, float("-inf"))
    indices = select_topk_indices(scores, budget, deterministic=True)
    if return_groups:
        return indices
    return ranks_to_kv_indices(attention_mask, indices.masked_fill(indices >= query_counts, -1), budget)


def nvfp4_fake_quantize(hidden_states):
    blocks = hidden_states.float().unflatten(-1, (-1, 16))
    scale = (blocks.abs().amax(-1, keepdim=True) / 6).clamp(2**-9, 448).to(torch.float8_e4m3fn).float()
    scaled = blocks / scale
    magnitude = scaled.abs().clamp(max=6)
    step = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1.0, 2.0))
    rounded = torch.round(magnitude / step) * step
    return (rounded.copysign(scaled) * scale).flatten(-2).to(hidden_states.dtype)


class DSASelector(nn.Module):
    """DeepSeek-V3.2 and the models that inherit its selector."""

    def __init__(self):
        super().__init__()
        self.n_heads, self.index_topk, self.softmax_scale = HEADS, 12, HEAD_DIM**-0.5
        self.weights_proj = nn.Linear(HIDDEN, HEADS, bias=False)

    def score(self, q, k, hidden_states):
        scores = F.relu(torch.einsum("bqhd,bkd->bqhk", q.float(), k.float()) * self.softmax_scale)
        weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float() * self.n_heads**-0.5
        return torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)

    def forward(self, q, k, hidden_states, attention_mask, **kwargs):
        return select_tokens(self.score(q, k, hidden_states), attention_mask, self.index_topk)


class HYV4Selector(DSASelector):
    def forward(self, q, k, hidden_states, attention_mask, **kwargs):
        scores = F.relu(torch.einsum("bqhd,bkd->bqhk", q.float(), k.float()))
        weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float()
        weights = weights * (self.n_heads**-0.5) * self.softmax_scale
        scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)
        return select_tokens(scores, attention_mask, self.index_topk)


class Glm5NextSelector(DSASelector):
    def __init__(self, include_tail=True):
        super().__init__()
        self.index_kpool, self.index_kpool_always_select_tail = GROUP_SIZE, include_tail

    def forward(self, q, k, hidden_states, attention_mask, **kwargs):
        return select_complete_groups(
            self.score(q, k, hidden_states),
            attention_mask,
            self.index_topk,
            self.index_kpool,
            self.index_kpool_always_select_tail,
        )


class Qwen4Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.index_head_dim, self.token_budget, self.compress_ratio = HEAD_DIM, 12, GROUP_SIZE

    def score(self, q, k):
        scores = torch.einsum("bqhd,bkd->bqhk", q.float(), k.float())
        return scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)

    def forward(self, q, k, attention_mask, **kwargs):
        return select_complete_groups(self.score(q, k), attention_mask, self.token_budget, self.compress_ratio)


class DeepseekV4Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.compress_rate, self.index_topk = GROUP_SIZE, 5
        self.softmax_scale, self.weights_scaling = HEAD_DIM**-0.5, HEADS**-0.5
        self.weights_proj = nn.Linear(HIDDEN, HEADS, bias=False)

    def score(self, q, compressed_kv, hidden_states):
        scores = F.relu(torch.einsum("bshd,btd->bsht", q.float(), compressed_kv.float())) * self.softmax_scale
        weights = self.weights_proj(hidden_states).float() * self.weights_scaling
        return (scores * weights.unsqueeze(-1)).sum(dim=2)

    def forward(self, q, compressed_kv, hidden_states, attention_mask, **kwargs):
        scores = self.score(q, compressed_kv, hidden_states)
        query_counts, _ = query_rows(scores, attention_mask)
        candidates = torch.arange(scores.shape[-1], device=scores.device)
        scores = scores.masked_fill(candidates >= query_counts // self.compress_rate, float("-inf"))
        return select_topk_indices(scores, self.index_topk)


class MiniMaxM3Selector(nn.Module):
    def __init__(self, attn_implementation="sdpa"):
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation=attn_implementation)
        self.num_heads, self.block_size, self.topk_blocks, self.local_blocks = HEADS, GROUP_SIZE, 4, 1

    def forward(self, idx_q, idx_k, attention_mask, **kwargs):
        q_len, k_len = idx_q.shape[2], idx_k.shape[2]
        physical_counts = torch.arange(attention_mask.shape[-1], device=idx_q.device) + attention_mask[:, :1]
        query_positions = physical_counts[:, -q_len:] - 1
        key_positions = torch.arange(k_len, device=idx_k.device)
        mask_positions = (key_positions - attention_mask[:, :1]).clamp_max(attention_mask.shape[-1] - 2)
        key_valid = attention_mask.diff(dim=-1).gather(1, mask_positions) > 0
        visible = (key_positions <= query_positions[..., None]) & key_valid[:, None, :]

        scores = torch.matmul(idx_q.float(), idx_k.float().transpose(-1, -2))
        scores = scores.masked_fill(~visible[:, None], float("-inf"))
        num_blocks = -(-k_len // self.block_size)
        scores = F.pad(scores, (0, num_blocks * self.block_size - k_len), value=float("-inf"))
        block_scores = scores.unflatten(-1, (num_blocks, self.block_size)).amax(dim=-1)

        distance = query_positions[..., None] // self.block_size - torch.arange(num_blocks, device=idx_k.device)
        local = (distance >= 0) & (distance < self.local_blocks)
        block_scores = block_scores.masked_fill(local[:, None] & (block_scores != float("-inf")), float("inf"))
        block_indices = select_topk_indices(block_scores, self.topk_blocks)
        if self.config._attn_implementation not in ("eager", "sdpa"):
            return block_indices, None

        offsets = torch.arange(self.block_size, device=idx_k.device)
        indices = (block_indices[..., None] * self.block_size + offsets).flatten(-2).clamp_min(-1)
        visible = visible[:, None].expand(-1, self.num_heads, -1, -1)
        valid = visible.gather(-1, indices.clamp(0, k_len - 1)) & (indices < k_len)
        return block_indices, indices.masked_fill(~valid, -1)


class BienenelfeSelector(nn.Module):
    def __init__(self):
        super().__init__()
        self.topk, self.pool_size, self.compression = 6, 16, GROUP_SIZE
        self.num_local_tokens, self.num_sink_tokens = 2, 1
        self.head_weight = HEAD_DIM**-0.5 / HEADS

    def forward(self, q, k, summaries, attention_mask, index_pool=None, **kwargs):
        kv_length, group_size = k.shape[1], self.compression
        budget = self.topk + self.num_sink_tokens + self.num_local_tokens
        positions = torch.arange(kv_length, device=k.device)
        lengths = attention_mask[:, -q.shape[1] :].unsqueeze(-1)
        if summaries is not None:
            scores = torch.einsum("bqhd,bkd->bqhk", q, summaries).relu().sum(dim=-2) * self.head_weight
            blocks = torch.arange(summaries.shape[1], device=k.device)
            scores = scores.masked_fill(blocks >= lengths // group_size, 0)
            groups = select_any_groups(
                scores, attention_mask, self.pool_size // group_size, group_size, return_groups=True
            )
            index_pool = (groups[..., None] == blocks).any(dim=-2)

        scores = torch.einsum("bqhd,bkd->bqhk", q, k).relu().sum(dim=-2) * self.head_weight
        if index_pool is not None:
            pool = index_pool.repeat_interleave(group_size, dim=-1)[..., :kv_length]
            scores = scores.masked_fill(~pool & (lengths > budget), float("-inf"))
        mandatory = (positions < self.num_sink_tokens) | (positions >= lengths - self.num_local_tokens)
        scores = scores.masked_fill(mandatory, float("inf"))
        return select_any_groups(scores, attention_mask, budget), index_pool


REFERENCES = {
    "DeepseekV32IndexerSelector": DSASelector,
    "AXK2IndexerSelector": DSASelector,
    "GlmMoeDsaIndexerSelector": DSASelector,
    "MistralLarge4TextIndexerSelector": DSASelector,
    "Dots3NoteTextIndexerSelector": DSASelector,
    "HYV4IndexerSelector": HYV4Selector,
    "HYV4VLIndexerSelector": HYV4Selector,
    "Glm5NextTextIndexerSelector": Glm5NextSelector,
    "Qwen4ExpTextIndexerSelector": Qwen4Selector,
    "Qwen4TextIndexerSelector": Qwen4Selector,
    "Qwen4MoeTextIndexerSelector": Qwen4Selector,
    "DeepseekV4IndexerSelector": DeepseekV4Selector,
    "MiniMaxM3VLIndexerSelector": MiniMaxM3Selector,
    "Bienenelfe1_1IndexerSelector": BienenelfeSelector,
    "Kolibri1_1IndexerSelector": BienenelfeSelector,
}
# These read packed sequences off the jumps in the mask
PACKED = [
    name for name, cls in REFERENCES.items() if cls in (DSASelector, HYV4Selector, Glm5NextSelector, Qwen4Selector)
]


def make_mask(case, group_size):
    """transformers' `create_compression_mask`: the query length, the number of keys and the valid-token counts."""
    if case == "packed":
        # Each sequence starts on a group boundary, after at least one unused slot
        counts, end = [], 0
        for length in (9, 5, 23):
            counts += range(end + 1, end + length + 1)
            end = (end // group_size + length // group_size + 1) * group_size
        mask = torch.cat((torch.arange(-2 * group_size, 1), torch.tensor(counts)))
        return SEQ_LEN, counts[-1], mask.to(DEVICE)

    padding_mask = torch.ones(2, SEQ_LEN, dtype=torch.long)
    if case != "unpadded":
        padding_mask[1, :9] = 0
    counts = F.pad(padding_mask.cumsum(-1), (1, 0))
    if case == "static_cache":
        # 10 more tokens, in a cache with 11 slots still unused
        return 10, SEQ_LEN + 11, torch.cat((torch.arange(-11, 0).expand(2, -1), counts), dim=1).to(DEVICE)
    return SEQ_LEN, SEQ_LEN, counts.to(DEVICE)


def make_inputs(module, case, dtype=torch.bfloat16):
    torch.manual_seed(0)
    q_len, k_len, mask = make_mask(case, GROUP_SIZE)
    batch = mask.shape[0] if mask.ndim == 2 else 1

    def randn(*shape):
        return torch.randn(batch, *shape, device=DEVICE, dtype=dtype)

    if isinstance(module, MiniMaxM3Selector):
        return randn(HEADS, q_len, HEAD_DIM), randn(1, k_len, HEAD_DIM), mask
    if isinstance(module, BienenelfeSelector):
        # As the indexer prepares them: rounded to NVFP4, with a summary per group of keys
        q, k = nvfp4_fake_quantize(randn(q_len, HEADS, HEAD_DIM)).float(), randn(k_len, HEAD_DIM)
        groups = F.pad(k.float(), (0, 0, 0, (-k_len) % GROUP_SIZE)).unflatten(1, (-1, GROUP_SIZE))
        return q, nvfp4_fake_quantize(k).float(), nvfp4_fake_quantize(groups.mean(dim=2)), mask
    if isinstance(module, (Glm5NextSelector, Qwen4Selector, DeepseekV4Selector)):
        k_len = -(-k_len // GROUP_SIZE)
    q, k = randn(q_len, HEADS, HEAD_DIM), randn(k_len, HEAD_DIM)
    return (q, k, mask) if isinstance(module, Qwen4Selector) else (q, k, randn(q_len, HIDDEN), mask)


def with_kernel_forward(name, module):
    module = copy.copy(module)
    module.forward = getattr(layers, name).forward.__get__(module)
    return module


def assert_same(actual, expected):
    if isinstance(expected, tuple):
        for a, b in zip(actual, expected, strict=True):
            assert_same(a, b)
    elif expected is None:
        assert actual is None
    else:
        assert torch.equal(actual, expected)


CASES = [
    (name, case)
    for name in REFERENCES
    for case in ("unpadded", "left_padded", "static_cache", "packed")
    if case != "packed" or name in PACKED
]


@pytest.mark.kernels_ci
@pytest.mark.parametrize("max_scores_bytes", [1, 2**29], ids=["one_query_per_chunk", "single_chunk"])
@pytest.mark.parametrize(("name", "case"), CASES)
def test_matches_reference(name, case, max_scores_bytes, monkeypatch):
    monkeypatch.setattr(common, "MAX_SCORES_BYTES", max_scores_bytes)
    torch.manual_seed(1)
    module = REFERENCES[name]().to(DEVICE, torch.bfloat16)
    inputs = make_inputs(module, case)
    expected = module(*inputs)
    first = expected[0] if isinstance(expected, tuple) else expected
    assert (first >= 0).any()
    assert_same(with_kernel_forward(name, module)(*inputs), expected)


@pytest.mark.kernels_ci
@pytest.mark.parametrize(
    ("name", "module"),
    [
        ("Glm5NextTextIndexerSelector", Glm5NextSelector(include_tail=False)),
        ("MiniMaxM3VLIndexerSelector", MiniMaxM3Selector("flash_attention_4")),
    ],
    ids=["without_tail", "flash_attention"],
)
def test_options(name, module, monkeypatch):
    monkeypatch.setattr(common, "MAX_SCORES_BYTES", 1)
    module = module.to(DEVICE, torch.bfloat16)
    inputs = make_inputs(module, "left_padded")
    assert_same(with_kernel_forward(name, module)(*inputs), module(*inputs))


@pytest.mark.kernels_ci
def test_shared_index_pool(monkeypatch):
    monkeypatch.setattr(common, "MAX_SCORES_BYTES", 1)
    module = BienenelfeSelector()
    q, k, summaries, mask = make_inputs(module, "left_padded")
    _, index_pool = module(q, k, summaries, mask)
    expected = module(q, k, None, mask, index_pool)
    assert_same(with_kernel_forward("Bienenelfe1_1IndexerSelector", module)(q, k, None, mask, index_pool), expected)


@pytest.mark.kernels_ci
def test_budget_larger_than_sequence(monkeypatch):
    monkeypatch.setattr(common, "MAX_SCORES_BYTES", 1)
    module = DSASelector().to(DEVICE, torch.bfloat16)
    module.index_topk = 2 * SEQ_LEN
    inputs = make_inputs(module, "left_padded")
    assert_same(with_kernel_forward("DeepseekV32IndexerSelector", module)(*inputs), module(*inputs))


@pytest.mark.kernels_ci
@pytest.mark.parametrize(
    "name",
    [
        "DeepseekV32IndexerSelector",
        "HYV4IndexerSelector",
        "Glm5NextTextIndexerSelector",
        "Qwen4TextIndexerSelector",
        "DeepseekV4IndexerSelector",
    ],
)
def test_matches_reference_at_real_sizes(name, monkeypatch):
    torch.manual_seed(0)
    seq_len, hidden, heads, head_dim, budget = 2048, 7168, 64, 128, 1024
    module = REFERENCES[name]().to(DEVICE, torch.bfloat16)
    if isinstance(module, Qwen4Selector):
        module.index_head_dim, module.token_budget = head_dim, budget
    else:
        module.weights_proj = nn.Linear(hidden, heads, bias=False, device=DEVICE, dtype=torch.bfloat16)
        module.n_heads, module.index_topk, module.softmax_scale = heads, budget, head_dim**-0.5
        module.weights_scaling = heads**-0.5
    if isinstance(module, DeepseekV4Selector):
        module.index_topk = budget // GROUP_SIZE
    k_len = (
        seq_len if isinstance(module, DSASelector) and name != "Glm5NextTextIndexerSelector" else seq_len // GROUP_SIZE
    )
    monkeypatch.setattr(common, "MAX_SCORES_BYTES", 7 * 4 * heads * k_len)  # 7 queries per chunk
    q = torch.randn(1, seq_len, heads, head_dim, device=DEVICE, dtype=torch.bfloat16)
    k = torch.randn(1, k_len, head_dim, device=DEVICE, dtype=torch.bfloat16)
    hidden_states = torch.randn(1, seq_len, hidden, device=DEVICE, dtype=torch.bfloat16)
    mask = torch.arange(seq_len + 1, device=DEVICE)[None]
    inputs = (q, k) if isinstance(module, Qwen4Selector) else (q, k, hidden_states)
    with torch.no_grad():
        actual, expected = with_kernel_forward(name, module)(*inputs, mask), module(*inputs, mask)
        scores = module.score(*inputs)

    # float32 scores round differently in a chunk, so nearly equal ones can swap: compare the selected scores
    tokens_per_score = 1 if isinstance(module, DeepseekV4Selector) else seq_len // k_len

    def selected_scores(indices):
        return scores.gather(-1, indices.long().clamp_min(0) // tokens_per_score)

    assert_same(actual < 0, expected < 0)
    torch.testing.assert_close(selected_scores(actual), selected_scores(expected), rtol=1e-5, atol=1e-5)


@pytest.mark.kernels_ci
def test_memory_stays_under_the_full_scores(monkeypatch):
    monkeypatch.setattr(common, "MAX_SCORES_BYTES", 16 * 1024**2)
    seq_len = 4096
    module = with_kernel_forward("DeepseekV32IndexerSelector", DSASelector().to(DEVICE, torch.bfloat16))
    q = torch.randn(1, seq_len, HEADS, HEAD_DIM, device=DEVICE, dtype=torch.bfloat16)
    k = torch.randn(1, seq_len, HEAD_DIM, device=DEVICE, dtype=torch.bfloat16)
    hidden_states = torch.randn(1, seq_len, HIDDEN, device=DEVICE, dtype=torch.bfloat16)
    mask = torch.arange(seq_len + 1, device=DEVICE)[None]
    memory = torch.get_device_module(DEVICE)
    memory.reset_peak_memory_stats()
    base = memory.memory_allocated()
    module(q, k, hidden_states, mask)
    full_scores = 4 * seq_len * HEADS * seq_len  # 1 GiB
    assert memory.max_memory_allocated() - base < full_scores / 8


@pytest.mark.kernels_ci
@pytest.mark.parametrize("mode", [Mode.INFERENCE, Mode.TRAINING])
@pytest.mark.parametrize("name", REFERENCES)
def test_kernelize(name, mode):
    reference = REFERENCES[name]().to(DEVICE, torch.bfloat16)
    cls = use_kernel_forward_from_hub(name)(type(name, (REFERENCES[name],), {"forward": REFERENCES[name].forward}))
    module = cls().to(DEVICE, torch.bfloat16)
    module.load_state_dict(reference.state_dict())
    mapping = {name: {KERNEL_DEVICE: LayerRepository(REPO_ID, layer_name=name, version=1)}}
    with use_kernel_mapping(mapping, inherit_mapping=False):
        module = kernelize(module.train(mode == Mode.TRAINING), mode=mode, device=KERNEL_DEVICE, use_fallback=False)
    assert module.forward.__func__ is getattr(layers, name).forward
    inputs = make_inputs(reference, "left_padded")
    assert_same(module(*inputs), reference(*inputs))


@pytest.mark.kernels_ci
@pytest.mark.parametrize("max_scores_bytes", [4 * 2 * HEADS * SEQ_LEN * 12, 2**29], ids=["chunked", "single_chunk"])
@pytest.mark.parametrize("name", REFERENCES)
def test_torch_compile(name, max_scores_bytes, monkeypatch):
    """Every layer declares `can_torch_compile`: it compiles into one graph (`fullgraph=True` raises on any graph
    break) with the eager indices."""
    monkeypatch.setattr(common, "MAX_SCORES_BYTES", max_scores_bytes)
    torch.manual_seed(1)
    module = with_kernel_forward(name, REFERENCES[name]().to(DEVICE, torch.bfloat16))
    torch.compiler.reset()
    compiled = torch.compile(module, fullgraph=True, dynamic=True)
    for case in ("left_padded", "static_cache"):
        inputs = make_inputs(module, case)
        assert_same(compiled(*inputs), module(*inputs))


@pytest.mark.kernels_ci
@pytest.mark.parametrize("name", REFERENCES)
def test_torch_compile_recompiles_like_the_default(name):
    """In a single chunk, other input lengths recompile the layer no more often than the default one."""
    reference = REFERENCES[name]().to(DEVICE, torch.bfloat16)
    graphs = []
    for module in (reference, with_kernel_forward(name, reference)):
        torch.compiler.reset()
        counter = CompileCounter()
        compiled = torch.compile(module, fullgraph=True, dynamic=True, backend=counter)
        for case in ("unpadded", "left_padded", "static_cache"):
            compiled(*make_inputs(reference, case))
        graphs.append(counter.frame_count)
    assert graphs[1] <= graphs[0]
