import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark


def _rotary_ref(x, cos, sin):
    cos, sin = cos[None, :, None, :], sin[None, :, None, :]
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


class FlashAttnOpsBenchmark(Benchmark):
    seed: int = 42

    def _setup_norm(self, tokens, hidden):
        self.x = torch.randn(tokens, hidden, device=self.device, dtype=torch.float16)
        self.weight = torch.ones(hidden, device=self.device, dtype=torch.float16)
        self.out = torch.empty_like(self.x)

    def _rms_ref(self):
        x = self.x.float()
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)).to(self.x.dtype)

    def setup_rms_norm_base(self):
        self._setup_norm(4096, 4096)

    def benchmark_rms_norm_base(self):
        self.out = self.kernel.rms_norm_fn(self.x, self.weight, None, eps=1e-6)

    def verify_rms_norm_base(self) -> torch.Tensor:
        return self._rms_ref()

    def setup_rms_norm_large(self):
        self._setup_norm(16384, 8192)

    def benchmark_rms_norm_large(self):
        self.out = self.kernel.rms_norm_fn(self.x, self.weight, None, eps=1e-6)

    def verify_rms_norm_large(self) -> torch.Tensor:
        return self._rms_ref()

    def _setup_rotary(self, batch, seqlen, nheads, headdim):
        self.x = torch.randn(batch, seqlen, nheads, headdim, device=self.device, dtype=torch.float16)
        angle = torch.randn(seqlen, headdim // 2, device=self.device, dtype=torch.float32)
        self.cos, self.sin = torch.cos(angle).half(), torch.sin(angle).half()
        self.out = torch.empty_like(self.x)

    def setup_rotary_base(self):
        self._setup_rotary(2, 2048, 32, 128)

    def benchmark_rotary_base(self):
        self.out = self.kernel.apply_rotary(self.x, self.cos, self.sin)

    def verify_rotary_base(self) -> torch.Tensor:
        return _rotary_ref(self.x, self.cos.float(), self.sin.float())

    def setup_rotary_large(self):
        self._setup_rotary(8, 8192, 32, 128)

    def benchmark_rotary_large(self):
        self.out = self.kernel.apply_rotary(self.x, self.cos, self.sin)

    def verify_rotary_large(self) -> torch.Tensor:
        return _rotary_ref(self.x, self.cos.float(), self.sin.float())

    def _setup_xent(self, tokens, vocab):
        self.logits = torch.randn(tokens, vocab, device=self.device, dtype=torch.bfloat16)
        self.labels = torch.randint(0, vocab, (tokens,), device=self.device)
        self.out = torch.empty(tokens, device=self.device, dtype=torch.float32)

    def setup_cross_entropy_base(self):
        self._setup_xent(4096, 32000)

    def benchmark_cross_entropy_base(self):
        self.out = self.kernel.cross_entropy_loss(self.logits, self.labels)[0]

    def verify_cross_entropy_base(self) -> torch.Tensor:
        return F.cross_entropy(self.logits.float(), self.labels, reduction="none")

    def setup_cross_entropy_large(self):
        self._setup_xent(8192, 128256)

    def benchmark_cross_entropy_large(self):
        self.out = self.kernel.cross_entropy_loss(self.logits, self.labels)[0]

    def verify_cross_entropy_large(self) -> torch.Tensor:
        return F.cross_entropy(self.logits.float(), self.labels, reduction="none")
