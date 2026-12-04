import torch

from kernels.benchmark import Benchmark

NF4 = [
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
]


def unpack_4bit(w, block_n=32):
    N, K_half = w.shape
    qw = w.reshape(-1, block_n)
    q = torch.cat([qw & 0x0F, qw >> 4], dim=1).reshape(N // block_n, K_half, block_n, 2)
    return q.transpose(-3, -2).reshape(N, K_half * 2)


class Gemm4bitBenchmark(Benchmark):
    seed: int = 42
    group_size: int = 64

    def _setup(self, M, K, N):
        self.x = torch.randn(M, K, device=self.device, dtype=torch.bfloat16) * 0.01
        self.w = torch.randint(0, 15, (N, K // 2), device=self.device, dtype=torch.uint8)
        self.scales = torch.rand(
            K // self.group_size, N, device=self.device, dtype=torch.bfloat16
        ).pow(4.0)
        self.out = torch.empty(M, N, device=self.device, dtype=torch.bfloat16)

    def _ref(self):
        table = torch.tensor(NF4, device=self.device)
        w = table[unpack_4bit(self.w).long()] * self.scales.float().T.repeat_interleave(self.group_size, 1)
        return (self.x.float() @ w.T).to(torch.bfloat16)

    def setup_base(self):
        self._setup(16, 4096, 4096)

    def benchmark_base(self):
        self.out = self.kernel.gemm_4bit_forward(
            self.x, self.w, self.scales, self.group_size, 0
        )

    def verify_base(self) -> torch.Tensor:
        return self._ref()

    def setup_large(self):
        self._setup(1024, 4096, 4096)

    def benchmark_large(self):
        self.out = self.kernel.gemm_4bit_forward(
            self.x, self.w, self.scales, self.group_size, 0
        )

    def verify_large(self) -> torch.Tensor:
        return self._ref()
