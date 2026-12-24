import torch

from kernels.benchmark import Benchmark

FP8 = torch.float8_e4m3fn
BLOCK = [128, 128]


def make_block_fp8_weight(N, K, device):
    w = torch.randn(N, K, device=device, dtype=torch.float32)
    blocks = w.reshape(N // BLOCK[0], BLOCK[0], K // BLOCK[1], BLOCK[1])
    inv_scales = (blocks.abs().amax(dim=(1, 3)) / torch.finfo(FP8).max).clamp(min=1e-12)
    wq = (blocks / inv_scales[:, None, :, None]).reshape(N, K).to(FP8)
    return wq.contiguous(), inv_scales.contiguous()


class MatmulBenchmark(Benchmark):
    seed: int = 42

    def _setup(self, M, K, N):
        self.a = torch.randn(M, K, device=self.device, dtype=torch.bfloat16) / 512
        self.w, self.ws = make_block_fp8_weight(N, K, self.device)
        self.out = torch.empty(M, N, device=self.device, dtype=torch.bfloat16)

    def _ref(self):
        M, K = self.a.shape
        g = self.a.float().reshape(M, K // BLOCK[1], BLOCK[1])
        s = g.abs().amax(-1, keepdim=True) / 448.0
        a = ((g / s.clamp(min=1e-12)).to(FP8).float() * s).reshape(M, K)
        ws = self.ws.repeat_interleave(BLOCK[0], 0).repeat_interleave(BLOCK[1], 1)
        return (a @ (self.w.float() * ws).T).to(torch.bfloat16)

    def setup_base(self):
        self._setup(16, 4096, 4096)

    def benchmark_base(self):
        self.out = self.kernel.matmul_2d(self.a, self.w, self.ws, BLOCK)

    def verify_base(self) -> torch.Tensor:
        return self._ref()

    def setup_large(self):
        self._setup(4096, 4096, 4096)

    def benchmark_large(self):
        self.out = self.kernel.matmul_2d(self.a, self.w, self.ws, BLOCK)

    def verify_large(self) -> torch.Tensor:
        return self._ref()


class ActQuantBenchmark(Benchmark):
    seed: int = 42

    def _setup(self, M, K):
        self.x = torch.randn(M, K, device=self.device, dtype=torch.bfloat16)
        self.out = torch.empty(M, K // 128, device=self.device, dtype=torch.float32)

    def setup_base(self):
        self._setup(16, 4096)

    def benchmark_base(self):
        _, self.out = self.kernel.fp8_act_quant(self.x, 128)

    def verify_base(self) -> torch.Tensor:
        return self.x.float().reshape(self.x.shape[0], -1, 128).abs().amax(-1) / 448.0

    def setup_large(self):
        self._setup(4096, 4096)

    def benchmark_large(self):
        _, self.out = self.kernel.fp8_act_quant(self.x, 128)

    def verify_large(self) -> torch.Tensor:
        return self.x.float().reshape(self.x.shape[0], -1, 128).abs().amax(-1) / 448.0
