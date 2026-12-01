import torch

from kernels.benchmark import Benchmark


class W8A16GemmBenchmark(Benchmark):
    seed: int = 42

    def _setup(self, M, K, N):
        w = torch.randn(K, N, dtype=torch.float16) * 0.02
        w_int8, w_processed, scale = self.kernel.quant_weights(w, torch.int8, True)
        self.w = w_processed.to(self.device)
        self.scale = scale.to(self.device)
        self.w_deq = w_int8.to(self.device).half() * self.scale
        self.x = torch.randn(M, K, device=self.device, dtype=torch.float16)
        self.out = torch.empty(M, N, device=self.device, dtype=torch.float16)

    def setup_base(self):
        self._setup(16, 4096, 4096)

    def benchmark_base(self):
        self.out = self.kernel.w8_a16_gemm(self.x, self.w, self.scale)

    def verify_base(self) -> torch.Tensor:
        return (self.x.float() @ self.w_deq.float()).half()

    def setup_large(self):
        self._setup(4096, 4096, 4096)

    def benchmark_large(self):
        self.out = self.kernel.w8_a16_gemm(self.x, self.w, self.scale)

    def verify_large(self) -> torch.Tensor:
        return (self.x.float() @ self.w_deq.float()).half()
