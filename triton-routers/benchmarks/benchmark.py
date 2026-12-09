import torch

from kernels.benchmark import Benchmark


class SoftmaxTopKBenchmark(Benchmark):
    seed: int = 42
    experts: int = 128
    top_k: int = 8

    def _setup(self, rows):
        self.logits = torch.randn(rows, self.experts, device=self.device, dtype=torch.bfloat16)
        self.out = torch.empty(rows, self.top_k, device=self.device, dtype=torch.bfloat16)

    def _softmax_topk(self):
        self.out, _ = self.kernel.softmax_topk(self.logits, self.top_k, True)

    def _verify(self):
        probs = torch.softmax(self.logits, dim=-1, dtype=torch.float32)
        values = torch.topk(probs, self.top_k, dim=-1).values
        return (values / values.sum(dim=-1, keepdim=True)).to(self.logits.dtype)

    def setup_decode(self):
        self._setup(64)

    def benchmark_decode(self):
        self._softmax_topk()

    def verify_decode(self) -> torch.Tensor:
        return self._verify()

    def setup_prefill(self):
        self._setup(16384)

    def benchmark_prefill(self):
        self._softmax_topk()

    def verify_prefill(self) -> torch.Tensor:
        return self._verify()
