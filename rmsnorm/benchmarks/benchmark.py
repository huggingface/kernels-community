import torch

from kernels.benchmark import Benchmark


def rms_norm_ref(x, weight, eps):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * weight.float()).to(x.dtype)


class RMSNormBenchmark(Benchmark):
    seed: int = 42
    eps: float = 1e-6

    def _setup(self, M, H, dtype, w_scale=1.0):
        self.x = torch.randn(M, H, device=self.device, dtype=dtype)
        self.weight = (torch.randn(H, device=self.device) * w_scale).to(dtype)
        self.out = torch.empty_like(self.x)

    def setup_base(self):
        self._setup(16, 4096, torch.float32)

    def benchmark_base(self):
        self.out = self.kernel.apply_rms_norm(self.x, self.weight, self.eps)

    def verify_base(self) -> torch.Tensor:
        return rms_norm_ref(self.x, self.weight, self.eps)

    def setup_large(self):
        self._setup(4096, 4096, torch.bfloat16, w_scale=0.1)

    def benchmark_large(self):
        self.out = self.kernel.apply_rms_norm(self.x, self.weight, self.eps)

    def verify_large(self) -> torch.Tensor:
        return rms_norm_ref(self.x, self.weight, self.eps)
