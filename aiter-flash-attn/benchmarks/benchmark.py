import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark


def _reference(q, k, v, causal=True):
    g = q.shape[2] // k.shape[2]
    q, k, v = (x.transpose(1, 2) for x in (q, k.repeat_interleave(g, 2), v.repeat_interleave(g, 2)))
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal).transpose(1, 2)


def _varlen_reference(q, k, v, cu_seqlens):
    out = torch.empty_like(q)
    for s, e in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
        out[s:e] = _reference(q[None, s:e], k[None, s:e], v[None, s:e])[0]
    return out


class AiterFlashAttnBenchmark(Benchmark):
    seed: int = 42

    def _dense(self, B, S, H, H_kv, D):
        self.q = torch.randn(B, S, H, D, device=self.device, dtype=torch.bfloat16)
        self.k = torch.randn(B, S, H_kv, D, device=self.device, dtype=torch.bfloat16)
        self.v = torch.randn(B, S, H_kv, D, device=self.device, dtype=torch.bfloat16)
        self.out = torch.empty_like(self.q)

    def _varlen(self, seqlens, H, H_kv, D):
        total = sum(seqlens)
        self.q = torch.randn(total, H, D, device=self.device, dtype=torch.bfloat16)
        self.k = torch.randn(total, H_kv, D, device=self.device, dtype=torch.bfloat16)
        self.v = torch.randn(total, H_kv, D, device=self.device, dtype=torch.bfloat16)
        self.cu_seqlens = torch.tensor([0] + seqlens, device=self.device).cumsum(0).to(torch.int32)
        self.max_seqlen = max(seqlens)
        self.out = torch.empty_like(self.q)

    def _run_varlen(self):
        self.out = self.kernel.flash_attn_varlen_func(
            self.q, self.k, self.v, self.cu_seqlens, self.cu_seqlens,
            self.max_seqlen, self.max_seqlen, causal=True,
        )

    def setup_base(self):
        self._dense(2, 2048, 32, 8, 128)

    def benchmark_base(self):
        self.out = self.kernel.flash_attn_func(self.q, self.k, self.v, causal=True)

    def verify_base(self) -> torch.Tensor:
        return _reference(self.q, self.k, self.v)

    def setup_large(self):
        self._dense(4, 4096, 64, 8, 128)

    def benchmark_large(self):
        self.out = self.kernel.flash_attn_func(self.q, self.k, self.v, causal=True)

    def verify_large(self) -> torch.Tensor:
        return _reference(self.q, self.k, self.v)

    def setup_varlen_base(self):
        self._varlen([512, 1024, 2048, 768], 32, 8, 128)

    def benchmark_varlen_base(self):
        self._run_varlen()

    def verify_varlen_base(self) -> torch.Tensor:
        return _varlen_reference(self.q, self.k, self.v, self.cu_seqlens)

    def setup_varlen_large(self):
        self._varlen(torch.randint(1024, 4097, (16,)).tolist(), 64, 8, 128)

    def benchmark_varlen_large(self):
        self._run_varlen()

    def verify_varlen_large(self) -> torch.Tensor:
        return _varlen_reference(self.q, self.k, self.v, self.cu_seqlens)
