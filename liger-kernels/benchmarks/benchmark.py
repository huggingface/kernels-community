import torch

from kernels.benchmark import Benchmark


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class LigerKernelsBenchmark(Benchmark):
    seed: int = 42

    def _setup_rms_norm(self, tokens, hidden):
        self.x = torch.randn(tokens, hidden, device=self.device, dtype=torch.float16)
        self.norm = self.kernel.layers.LigerRMSNorm()
        self.norm.weight = torch.rand(hidden, device=self.device, dtype=torch.float16) + 0.5
        self.norm.variance_epsilon = 1e-6
        self.out = torch.empty_like(self.x)

    def _rms_norm(self):
        self.out = self.norm(self.x)

    def _verify_rms_norm(self):
        x = self.x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.norm.variance_epsilon)
        return self.norm.weight * x.to(self.x.dtype)

    def _setup_rope(self, batch, seq, q_heads, kv_heads, head_dim):
        dtype = torch.float16
        self.q = torch.randn(batch, q_heads, seq, head_dim, device=self.device, dtype=dtype)
        self.k = torch.randn(batch, kv_heads, seq, head_dim, device=self.device, dtype=dtype)
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device=self.device).float() / head_dim))
        freqs = torch.outer(torch.arange(seq, device=self.device).float(), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)[None]
        self.cos, self.sin = emb.cos().to(dtype), emb.sin().to(dtype)
        self.out = torch.empty(batch, q_heads + kv_heads, seq, head_dim, device=self.device, dtype=dtype)

    def _rope(self):
        q, k = self.kernel.liger_rotary_pos_emb(self.q, self.k, self.cos, self.sin)
        self.out = torch.cat([q, k], dim=1)

    def _verify_rope(self):
        cos, sin = self.cos.unsqueeze(1), self.sin.unsqueeze(1)
        q = self.q * cos + rotate_half(self.q) * sin
        k = self.k * cos + rotate_half(self.k) * sin
        return torch.cat([q, k], dim=1)

    def _setup_loss(self, tokens, hidden, vocab):
        dtype = torch.bfloat16
        self.hidden_size, self.vocab = hidden, vocab
        self.h = torch.randn(1, tokens, hidden, device=self.device, dtype=dtype)
        self.w = torch.randn(vocab, hidden, device=self.device, dtype=dtype) * 0.02
        self.labels = torch.randint(0, vocab, (1, tokens), device=self.device)
        self.out = torch.empty((), device=self.device, dtype=torch.float32)

    def _loss(self):
        self.out = self.kernel.LigerForCausalLMLoss(
            None, self.labels, self.vocab,
            hidden_states=self.h, lm_head_weight=self.w, hidden_size=self.hidden_size,
        )

    def _verify_loss(self):
        h, w = self.h.view(-1, self.hidden_size).float(), self.w.float()
        labels = torch.nn.functional.pad(self.labels, (0, 1), value=-100)[..., 1:].reshape(-1)
        total = sum(
            torch.nn.functional.cross_entropy(h[i:i + 4096] @ w.T, labels[i:i + 4096], reduction="sum")
            for i in range(0, h.shape[0], 4096)
        )
        return (total / (labels != -100).sum()).to(self.out.dtype)

    def setup_rms_norm_base(self):
        self._setup_rms_norm(tokens=2048, hidden=2048)

    def benchmark_rms_norm_base(self):
        self._rms_norm()

    def verify_rms_norm_base(self) -> torch.Tensor:
        return self._verify_rms_norm()

    def setup_rms_norm_large(self):
        self._setup_rms_norm(tokens=16384, hidden=8192)

    def benchmark_rms_norm_large(self):
        self._rms_norm()

    def verify_rms_norm_large(self) -> torch.Tensor:
        return self._verify_rms_norm()

    def setup_rope_base(self):
        self._setup_rope(batch=1, seq=2048, q_heads=32, kv_heads=8, head_dim=128)

    def benchmark_rope_base(self):
        self._rope()

    def verify_rope_base(self) -> torch.Tensor:
        return self._verify_rope()

    def setup_rope_large(self):
        self._setup_rope(batch=4, seq=8192, q_heads=64, kv_heads=8, head_dim=128)

    def benchmark_rope_large(self):
        self._rope()

    def verify_rope_large(self) -> torch.Tensor:
        return self._verify_rope()

    def setup_loss_base(self):
        self._setup_loss(tokens=4096, hidden=2048, vocab=32000)

    def benchmark_loss_base(self):
        self._loss()

    def verify_loss_base(self) -> torch.Tensor:
        return self._verify_loss()

    def setup_loss_large(self):
        self._setup_loss(tokens=16384, hidden=4096, vocab=128256)

    def benchmark_loss_large(self):
        self._loss()

    def verify_loss_large(self) -> torch.Tensor:
        return self._verify_loss()
