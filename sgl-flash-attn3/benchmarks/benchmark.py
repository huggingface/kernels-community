import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark


def _sdpa_ref(q, k, v, causal):
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)
    return out.transpose(1, 2)


class SglFlashAttn3Benchmark(Benchmark):
    seed: int = 42

    def _setup_varlen(self, batch, seqlen, nheads, nheads_k, headdim=128):
        total = batch * seqlen
        kw = dict(device=self.device, dtype=torch.bfloat16)
        self.shape = (batch, seqlen)
        self.q = torch.randn(total, nheads, headdim, **kw)
        self.k = torch.randn(total, nheads_k, headdim, **kw)
        self.v = torch.randn(total, nheads_k, headdim, **kw)
        self.cu_seqlens = torch.arange(0, total + 1, seqlen, device=self.device, dtype=torch.int32)
        self.max_seqlen = seqlen
        self.out = torch.empty_like(self.q)

    def _run_varlen(self):
        self.out = self.kernel.flash_attn_varlen_func(
            self.q, self.k, self.v,
            cu_seqlens_q=self.cu_seqlens, cu_seqlens_k=self.cu_seqlens,
            max_seqlen_q=self.max_seqlen, max_seqlen_k=self.max_seqlen,
            causal=True,
        )

    def _ref_varlen(self):
        q, k, v = (x.view(*self.shape, *x.shape[1:]) for x in (self.q, self.k, self.v))
        return _sdpa_ref(q, k, v, causal=True).flatten(0, 1)

    def setup_varlen_base(self):
        self._setup_varlen(4, 1024, 32, 8)

    def benchmark_varlen_base(self):
        self._run_varlen()

    def verify_varlen_base(self) -> torch.Tensor:
        return self._ref_varlen()

    def setup_varlen_large(self):
        self._setup_varlen(8, 4096, 64, 8)

    def benchmark_varlen_large(self):
        self._run_varlen()

    def verify_varlen_large(self) -> torch.Tensor:
        return self._ref_varlen()

    def _setup_decode(self, batch, seqlen_k, nheads, nheads_k, headdim=128):
        kw = dict(device=self.device, dtype=torch.bfloat16)
        self.q = torch.randn(batch, 1, nheads, headdim, **kw)
        self.k_cache = torch.randn(batch, seqlen_k, nheads_k, headdim, **kw)
        self.v_cache = torch.randn(batch, seqlen_k, nheads_k, headdim, **kw)
        self.cache_seqlens = torch.full((batch,), seqlen_k, device=self.device, dtype=torch.int32)
        self.out = torch.empty_like(self.q)

    def _run_decode(self):
        self.out = self.kernel.flash_attn_with_kvcache(
            self.q, self.k_cache, self.v_cache, cache_seqlens=self.cache_seqlens, causal=True
        )

    def setup_decode_base(self):
        self._setup_decode(16, 2048, 32, 8)

    def benchmark_decode_base(self):
        self._run_decode()

    def verify_decode_base(self) -> torch.Tensor:
        return _sdpa_ref(self.q, self.k_cache, self.v_cache, causal=False)

    def setup_decode_large(self):
        self._setup_decode(64, 8192, 32, 8)

    def benchmark_decode_large(self):
        self._run_decode()

    def verify_decode_large(self) -> torch.Tensor:
        return _sdpa_ref(self.q, self.k_cache, self.v_cache, causal=False)
