import torch

from kernels.benchmark import Benchmark


class TopKBenchmark(Benchmark):
    seed: int = 42
    n_experts: int = 256
    k: int = 8

    def _setup(self, rows):
        self.logits = torch.randn(rows, self.n_experts, device=self.device, dtype=torch.float32)
        self.out = torch.empty(rows, self.k, device=self.device, dtype=torch.float32)

    def setup_base(self):
        self._setup(1)

    def benchmark_base(self):
        self.out, _ = self.kernel.top_k(self.logits, self.k)

    def verify_base(self) -> torch.Tensor:
        return torch.topk(self.logits, self.k, dim=-1).values

    def setup_large(self):
        self._setup(4096)

    def benchmark_large(self):
        self.out, _ = self.kernel.top_k(self.logits, self.k, softmax=True)

    def verify_large(self) -> torch.Tensor:
        return torch.softmax(torch.topk(self.logits, self.k, dim=-1).values, dim=-1)
