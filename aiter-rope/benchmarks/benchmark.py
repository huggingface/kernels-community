import torch

from kernels.benchmark import Benchmark


class AiterRopeBenchmark(Benchmark):
    seed: int = 42

    def _setup(self, B, H, H_kv, S, D):
        self.q = torch.randn(B, H, S, D, device=self.device, dtype=torch.float16)
        self.k = torch.randn(B, H_kv, S, D, device=self.device, dtype=torch.float16)
        inv_freq = 1.0 / (10000 ** (torch.arange(0, D, 2, device=self.device).float() / D))
        freqs = torch.arange(S, device=self.device).float()[:, None] * inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)[None]
        self.cos, self.sin = emb.cos().half(), emb.sin().half()
        self.out = torch.empty(B, H + H_kv, S, D, device=self.device, dtype=torch.float16)

    def _run(self):
        self.q_out, self.k_out = self.kernel.apply_rotary_transformers(self.q, self.k, self.cos, self.sin)

    def _reference(self):
        self.out = torch.cat((self.q_out, self.k_out), dim=1)
        cos, sin = self.cos.unsqueeze(1).float(), self.sin.unsqueeze(1).float()
        x = torch.cat((self.q, self.k), dim=1).float()
        x1, x2 = x.chunk(2, dim=-1)
        return (x * cos + torch.cat((-x2, x1), dim=-1) * sin).half()

    def setup_base(self):
        self._setup(1, 32, 8, 2048, 128)

    def benchmark_base(self):
        self._run()

    def verify_base(self) -> torch.Tensor:
        return self._reference()

    def setup_large(self):
        self._setup(4, 64, 8, 8192, 128)

    def benchmark_large(self):
        self._run()

    def verify_large(self) -> torch.Tensor:
        return self._reference()
