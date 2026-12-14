import torch

from kernels.benchmark import Benchmark


class SoftmaxTopKBenchmark(Benchmark):
    seed: int = 42
    hidden: int = 2048
    experts: int = 128
    top_k: int = 8

    def _setup(self, rows):
        self.hidden_states = torch.randn(rows, self.hidden, device=self.device, dtype=torch.bfloat16)
        self.router = self.kernel.layers.SoftmaxTopKRouter()
        self.router.weight = torch.randn(self.experts, self.hidden, device=self.device, dtype=torch.bfloat16) * 0.02
        self.router.hidden_dim, self.router.top_k = self.hidden, self.top_k
        self.out = torch.empty(rows, self.top_k, device=self.device, dtype=torch.bfloat16)

    def _softmax_topk(self):
        _, self.out, _ = self.router(self.hidden_states)

    def _verify(self):
        logits = torch.nn.functional.linear(self.hidden_states, self.router.weight)
        probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
        values = torch.topk(probs, self.top_k, dim=-1).values
        return (values / values.sum(dim=-1, keepdim=True)).to(logits.dtype)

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
