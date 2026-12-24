import torch

from kernels.benchmark import Benchmark


def unpack_4bit(w, block_n=32):
    N, K_half = w.shape
    qw = w.reshape(-1, block_n)
    q = torch.cat([qw & 0x0F, qw >> 4], dim=1).reshape(N // block_n, K_half, block_n, 2)
    return q.transpose(-3, -2).reshape(N, K_half * 2)


class GemmInt4Benchmark(Benchmark):
    seed: int = 42
    group_size: int = 128

    def _setup(self, M, K, N):
        num_groups = K // self.group_size
        self.x = torch.randn(M, K, device=self.device, dtype=torch.bfloat16) * 0.001
        self.w = torch.randint(0, 15, (N, K // 2), device=self.device, dtype=torch.uint8)
        self.scales = torch.rand(
            num_groups, N, device=self.device, dtype=torch.bfloat16
        ).pow(4.0)
        self.zeros = torch.randint(
            0, 15, (num_groups, N), device=self.device, dtype=torch.uint8
        )
        self.out = torch.empty(M, N, device=self.device, dtype=torch.bfloat16)

    def _ref(self):
        g = lambda t: t.float().T.repeat_interleave(self.group_size, 1)
        w = (unpack_4bit(self.w).float() - g(self.zeros)) * g(self.scales)
        return (self.x.float() @ w.T).to(torch.bfloat16)

    def setup_base(self):
        self._setup(16, 4096, 4096)

    def benchmark_base(self):
        self.out = self.kernel.gemm_int4_forward(
            self.x, self.w, self.zeros, self.scales, self.group_size
        )

    def verify_base(self) -> torch.Tensor:
        return self._ref()

    def setup_large(self):
        self._setup(1024, 4096, 4096)

    def benchmark_large(self):
        self.out = self.kernel.gemm_int4_forward(
            self.x, self.w, self.zeros, self.scales, self.group_size
        )

    def verify_large(self) -> torch.Tensor:
        return self._ref()
