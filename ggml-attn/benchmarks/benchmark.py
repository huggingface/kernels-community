import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark


class GgmlAttnBenchmark(Benchmark):
    seed = 42

    def _setup(self, n_seqs, n_q, n_kv, n_heads=32, n_heads_kv=8, head_dim=128):
        self.q = torch.randn(n_seqs, n_heads, n_q, head_dim, device=self.device)
        self.k = torch.randn(n_seqs, n_heads_kv, n_kv, head_dim, device=self.device, dtype=torch.float16)
        self.v = torch.randn_like(self.k)
        self.mask = None
        if n_q > 1:
            future = torch.ones(n_q, n_kv, dtype=torch.bool, device=self.device).triu(1 + n_kv - n_q)
            self.mask = torch.zeros(1, 1, n_q, n_kv, device=self.device, dtype=torch.float16)
            self.mask.masked_fill_(future, float("-inf"))
        self.scale = head_dim**-0.5
        self.out = torch.empty(n_seqs, n_q, n_heads, head_dim, device=self.device)

    def _run(self):
        self.out = self.kernel.flash_attn(self.q, self.k, self.v, self.mask, self.scale)

    def _reference(self):
        mask = None if self.mask is None else self.mask.float()
        out = F.scaled_dot_product_attention(
            self.q, self.k.float(), self.v.float(), attn_mask=mask, scale=self.scale, enable_gqa=True
        )
        return out.transpose(1, 2)

    # Llama-3-8B decode against a 4k f16 cache.
    def setup_decode(self):
        self._setup(n_seqs=4, n_q=1, n_kv=4096)

    def benchmark_decode(self):
        self._run()

    def verify_decode(self):
        return self._reference()

    # Chunked prefill: 512 new tokens on top of a 3.5k cache.
    def setup_prefill_large(self):
        self._setup(n_seqs=1, n_q=512, n_kv=4096)

    def benchmark_prefill_large(self):
        self._run()

    def verify_prefill_large(self):
        return self._reference()
