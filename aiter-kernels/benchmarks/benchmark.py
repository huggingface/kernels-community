import importlib
import math

import torch

from kernels.benchmark import Benchmark


class AiterKernelsBenchmark(Benchmark):
    seed: int = 42
    eps: float = 1e-6

    def _module(self, name):
        return importlib.import_module(f"{self.kernel.__name__}.{name}")

    def _setup_gemm(self, M, N, K):
        self.gemm = self._module("gemm.basic.gemm_a16w16").gemm_a16w16
        self.x = torch.randn(M, K, device=self.device, dtype=torch.bfloat16) / math.sqrt(K)
        self.w = torch.randn(N, K, device=self.device, dtype=torch.bfloat16) * 0.1
        self.out = torch.empty(M, N, device=self.device, dtype=torch.bfloat16)

    def _gemm_ref(self):
        return (self.x.float() @ self.w.float().T).bfloat16()

    def _setup_rmsnorm(self, M, N):
        self.rms_norm = self._module("normalization.rmsnorm").rms_norm
        self.x = torch.randn(M, N, device=self.device, dtype=torch.float16)
        self.weight = torch.rand(N, device=self.device, dtype=torch.float16) + 0.5
        self.out = torch.empty_like(self.x)

    def _rmsnorm_ref(self):
        x = self.x.float()
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).half()

    def _setup_rope(self, S, B, H, D):
        self.x = torch.randn(S, B, H, D, device=self.device, dtype=torch.float16)
        inv_freq = 1.0 / (10000 ** (torch.arange(0, D, 2, device=self.device).float() / D))
        freqs = torch.arange(S, device=self.device).float()[:, None] * inv_freq
        self.cos = freqs.cos().half().view(S, 1, 1, D // 2)
        self.sin = freqs.sin().half().view(S, 1, 1, D // 2)
        self.out = torch.empty_like(self.x)

    def _rope(self):
        self.out = self.kernel.rope.rope_cached_fwd(
            self.x, self.cos, self.sin,
            rotate_style=int(self.kernel.RotateStyle.NEOX),
            reuse_freqs_front_part=True, nope_first=False,
        )

    def _rope_ref(self):
        x1, x2 = self.x.float().chunk(2, dim=-1)
        cos, sin = self.cos.float(), self.sin.float()
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).half()

    def setup_gemm_base(self):
        self._setup_gemm(2048, 4096, 4096)

    def benchmark_gemm_base(self):
        self.out = self.gemm(self.x, self.w)

    def verify_gemm_base(self) -> torch.Tensor:
        return self._gemm_ref()

    def setup_gemm_large(self):
        self._setup_gemm(8192, 14336, 4096)

    def benchmark_gemm_large(self):
        self.out = self.gemm(self.x, self.w)

    def verify_gemm_large(self) -> torch.Tensor:
        return self._gemm_ref()

    def setup_rmsnorm_base(self):
        self._setup_rmsnorm(4096, 4096)

    def benchmark_rmsnorm_base(self):
        self.out = self.rms_norm(self.x, self.weight, self.eps)

    def verify_rmsnorm_base(self) -> torch.Tensor:
        return self._rmsnorm_ref()

    def setup_rmsnorm_large(self):
        self._setup_rmsnorm(32768, 8192)

    def benchmark_rmsnorm_large(self):
        self.out = self.rms_norm(self.x, self.weight, self.eps)

    def verify_rmsnorm_large(self) -> torch.Tensor:
        return self._rmsnorm_ref()

    def setup_rope_base(self):
        self._setup_rope(2048, 1, 32, 128)

    def benchmark_rope_base(self):
        self._rope()

    def verify_rope_base(self) -> torch.Tensor:
        return self._rope_ref()

    def setup_rope_large(self):
        self._setup_rope(8192, 4, 64, 128)

    def benchmark_rope_large(self):
        self._rope()

    def verify_rope_large(self) -> torch.Tensor:
        return self._rope_ref()
