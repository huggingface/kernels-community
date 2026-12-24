import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark
from kernels.benchmarks import (
    FlashAttentionBenchmark,
    FlashAttentionCausalBenchmark,
    FlashAttentionVarlenBenchmark,
)


class FlashAttn(FlashAttentionBenchmark):
    pass


class FlashAttnCausal(FlashAttentionCausalBenchmark):
    pass


class FlashAttnVarlen(FlashAttentionVarlenBenchmark):
    pass


class QwenPrefill(Benchmark):
    """Causal grouped-query attention, using full-attention layers from Qwen configs."""

    seed = 42

    def _setup(self, model, batch, seq_len, heads, kv_heads, head_dim):
        self.params = dict(
            model=model,
            phase="prefill",
            batch=batch,
            seq_len=seq_len,
            heads=heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            causal=True,
            dtype="float16",
            reference="torch_sdpa_default",
        )
        kw = dict(device=self.device, dtype=torch.float16)
        self.q = torch.randn(batch, seq_len, heads, head_dim, **kw)
        self.k = torch.randn(batch, seq_len, kv_heads, head_dim, **kw)
        self.v = torch.randn_like(self.k)
        self.out = torch.empty_like(self.q)

    def _run(self):
        result = self.kernel.flash_attn_func(self.q, self.k, self.v, causal=True)
        self.out = result[0] if isinstance(result, tuple) else result

    def _reference(self):
        # Let PyTorch choose its production SDPA backend, including fused kernels.
        out = F.scaled_dot_product_attention(
            self.q.transpose(1, 2),
            self.k.transpose(1, 2),
            self.v.transpose(1, 2),
            is_causal=True,
            enable_gqa=True,
        )
        return out.transpose(1, 2)

    def setup_qwen3_0_6b(self):
        self._setup("Qwen3-0.6B", 1, 512, 16, 8, 128)

    def setup_qwen3_8b(self):
        self._setup("Qwen3-8B", 4, 2048, 32, 8, 128)

    def setup_qwen3_32b(self):
        self._setup("Qwen3-32B", 2, 4096, 64, 8, 128)

    def setup_qwen3_5_27b(self):
        self._setup("Qwen3.5-27B", 1, 4096, 24, 4, 256)

    benchmark_qwen3_0_6b = benchmark_qwen3_8b = _run
    benchmark_qwen3_32b = benchmark_qwen3_5_27b = _run
    verify_qwen3_0_6b = verify_qwen3_8b = _reference
    verify_qwen3_32b = verify_qwen3_5_27b = _reference
