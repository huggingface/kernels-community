import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark


def moe_reference(x, w1, w2, weights, experts):
    out = torch.zeros(x.shape, device=x.device, dtype=torch.float32)
    for e in range(w1.shape[0]):
        tok, slot = torch.where(experts == e)
        if tok.numel() == 0:
            continue
        gate, up = (x[tok].float() @ w1[e].float().t()).chunk(2, dim=-1)
        y = (F.silu(gate) * up) @ w2[e].float().t()
        out.index_add_(0, tok, y * weights[tok, slot, None].float())
    return out.to(x.dtype)


class ScatterMoEBenchmark(Benchmark):
    seed: int = 42

    def _setup(self, tokens, hidden, inter, num_experts, top_k):
        dtype = torch.bfloat16
        self.top_k, self.num_experts = top_k, num_experts
        self.x = torch.randn(tokens, hidden, device=self.device, dtype=dtype) * 0.5
        self.w1 = torch.randn(num_experts, 2 * inter, hidden, device=self.device, dtype=dtype) * 0.02
        self.w2 = torch.randn(num_experts, hidden, inter, device=self.device, dtype=dtype) * 0.005
        logits = torch.randn(tokens, num_experts, device=self.device, dtype=torch.float32)
        weights, self.experts = torch.topk(logits.softmax(dim=-1), top_k, dim=-1)
        self.weights = (weights / weights.sum(dim=-1, keepdim=True)).to(dtype)
        self.out = torch.empty_like(self.x)

    def _forward(self):
        k = self.kernel
        sei, ssi, offsets = k.flatten_sort_count(self.experts, num_experts=self.num_experts)
        gate, up = k.parallel_linear(
            self.x, self.w1.transpose(2, 1), self.top_k, sei, ssi, offsets,
            grouped_in=False, grouped_out=True,
        ).chunk(2, dim=-1)
        self.out = k.parallel_linear(
            F.silu(gate) * up, self.w2.transpose(2, 1), 1, sei, ssi, offsets,
            gates=self.weights, grouped_in=True, grouped_out=False,
        )

    def _verify(self):
        return moe_reference(self.x, self.w1, self.w2, self.weights, self.experts)

    def setup_base(self):
        self._setup(tokens=512, hidden=2048, inter=1024, num_experts=64, top_k=8)

    def benchmark_base(self):
        self._forward()

    def verify_base(self) -> torch.Tensor:
        return self._verify()

    def setup_large(self):
        self._setup(tokens=4096, hidden=4096, inter=14336, num_experts=8, top_k=2)

    def benchmark_large(self):
        self._forward()

    def verify_large(self) -> torch.Tensor:
        return self._verify()
