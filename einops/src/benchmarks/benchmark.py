import torch

from kernels.benchmark import Benchmark


class RearrangeBenchmark(Benchmark):
    seed: int = 42

    def setup(self):
        self.x = torch.randn(8, 64, 56, 56, device=self.device, dtype=torch.float32)

    def benchmark_base(self):
        self.out = self.kernel.rearrange(self.x, "b c h w -> b (h w) c")

    def verify_base(self) -> torch.Tensor:
        return self.x.flatten(2).transpose(1, 2)

    def setup_large(self):
        self.x = torch.randn(4, 4096, 32, 128, device=self.device, dtype=torch.float16)

    def benchmark_large(self):
        self.out = self.kernel.rearrange(self.x, "b n (g h) d -> b g h n d", g=4).contiguous()

    def verify_large(self) -> torch.Tensor:
        return self.x.view(4, 4096, 4, 8, 128).permute(0, 2, 3, 1, 4).contiguous()


class ReduceBenchmark(Benchmark):
    seed: int = 42

    def setup(self):
        self.x = torch.randn(8, 64, 56, 56, device=self.device, dtype=torch.float32)

    def benchmark_base(self):
        self.out = self.kernel.reduce(self.x, "b c (h h2) (w w2) -> b c h w", "max", h2=2, w2=2)

    def verify_base(self) -> torch.Tensor:
        return torch.nn.functional.max_pool2d(self.x, 2)

    def setup_large(self):
        self.x = torch.randn(32, 4096, 1024, device=self.device, dtype=torch.float32)

    def benchmark_large(self):
        self.out = self.kernel.reduce(self.x, "b n d -> b d", "mean")

    def verify_large(self) -> torch.Tensor:
        return self.x.mean(dim=1)
