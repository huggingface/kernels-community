import torch

from kernels.benchmark import Benchmark

# gpt-oss: hidden 2880, fused qkv width (64 + 2 * 8) * 64 = 5120.
HIDDEN, QKV = 2880, 5120


class GptOssMetalKernelsBenchmark(Benchmark):
    seed = 42

    def _setup_matmul(self, tokens, cols=HIDDEN, rows=QKV):
        self.x = torch.randn(tokens, cols, device=self.device)
        self.w = (torch.randn(cols, rows, device=self.device) * 0.02).to(torch.bfloat16)
        self.b = (torch.randn(rows, device=self.device) * 0.02).to(torch.bfloat16)
        self.out = torch.empty(tokens, rows, device=self.device)

    def _verify_matmul(self):
        return self.x @ self.w.float() + self.b.float()

    def _run_matmul(self):
        t, c = self.x.shape
        self.kernel.f32_bf16w_matmul(self.x, self.w, self.b, self.out, t, c, self.out.shape[1], 256)

    def setup_matmul_decode(self):
        self._setup_matmul(1)

    def benchmark_matmul_decode(self):
        self._run_matmul()

    def verify_matmul_decode(self):
        return self._verify_matmul()

    def setup_matmul_decode_large(self):
        self._setup_matmul(32)

    def benchmark_matmul_decode_large(self):
        self._run_matmul()

    def verify_matmul_decode_large(self):
        return self._verify_matmul()

    def setup_dense_qkv(self):
        self._setup_matmul(128)

    def benchmark_dense_qkv(self):
        self.kernel.f32_bf16w_dense_matmul_qkv(self.x, self.w, self.b, self.out)

    def verify_dense_qkv(self):
        return self._verify_matmul()

    def setup_dense_qkv_large(self):
        self._setup_matmul(1024)

    def benchmark_dense_qkv_large(self):
        self.kernel.f32_bf16w_dense_matmul_qkv(self.x, self.w, self.b, self.out)

    def verify_dense_qkv_large(self):
        return self._verify_matmul()

    def _setup_rmsnorm(self, tokens):
        self.x = torch.randn(tokens, HIDDEN, device=self.device)
        self.w = (torch.randn(HIDDEN, device=self.device) * 0.1 + 1.0).to(torch.bfloat16)
        self.eps = 1e-5
        self.out = torch.empty_like(self.x)

    def _verify_rmsnorm(self):
        return self.x * torch.rsqrt(self.x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w.float()

    def setup_rmsnorm(self):
        self._setup_rmsnorm(1)

    def benchmark_rmsnorm(self):
        self.kernel.f32_bf16w_rmsnorm(self.x, self.w, self.out, self.eps)

    def verify_rmsnorm(self):
        return self._verify_rmsnorm()

    def setup_rmsnorm_large(self):
        self._setup_rmsnorm(4096)

    def benchmark_rmsnorm_large(self):
        self.kernel.f32_bf16w_rmsnorm(self.x, self.w, self.out, self.eps)

    def verify_rmsnorm_large(self):
        return self._verify_rmsnorm()
