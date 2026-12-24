import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark


def _reference(q, k, v, causal):
    g = q.shape[2] // k.shape[2]
    q, k, v = (x.transpose(1, 2) for x in (q, k.repeat_interleave(g, 2), v.repeat_interleave(g, 2)))
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal).transpose(1, 2)


class AiterFlashAttnCKBenchmark(Benchmark):
    seed: int = 42

    def _qkv(self, B, S_q, S_kv, H, H_kv, D=128):
        self.q = torch.randn(B, S_q, H, D, device=self.device, dtype=torch.bfloat16)
        self.k = torch.randn(B, S_kv, H_kv, D, device=self.device, dtype=torch.bfloat16)
        self.v = 0.25 * torch.randn(B, S_kv, H_kv, D, device=self.device, dtype=torch.bfloat16)
        self.cache_seqlens = torch.full((B,), S_kv, device=self.device, dtype=torch.int32)
        self.out = torch.empty_like(self.q)

    def setup_base(self):
        self._qkv(2, 2048, 2048, 32, 8)

    def benchmark_base(self):
        self.out = self.kernel.flash_attn_func(self.q, self.k, self.v, causal=True)

    def verify_base(self) -> torch.Tensor:
        return _reference(self.q, self.k, self.v, causal=True)

    def setup_large(self):
        self._qkv(4, 4096, 4096, 64, 8)

    def benchmark_large(self):
        self.out = self.kernel.flash_attn_func(self.q, self.k, self.v, causal=True)

    def verify_large(self) -> torch.Tensor:
        return _reference(self.q, self.k, self.v, causal=True)

    def setup_decode_base(self):
        self._qkv(16, 1, 4096, 32, 8)

    def benchmark_decode_base(self):
        self.out = self.kernel.flash_attn_with_kvcache(
            self.q, self.k, self.v, cache_seqlens=self.cache_seqlens, causal=True
        )

    def verify_decode_base(self) -> torch.Tensor:
        return _reference(self.q, self.k, self.v, causal=False)

    def setup_decode_large(self):
        self._qkv(64, 1, 8192, 64, 8)

    def benchmark_decode_large(self):
        self.out = self.kernel.flash_attn_with_kvcache(
            self.q, self.k, self.v, cache_seqlens=self.cache_seqlens, causal=True
        )

    def verify_decode_large(self) -> torch.Tensor:
        return _reference(self.q, self.k, self.v, causal=False)
