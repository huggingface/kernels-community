import torch

from kernels.benchmark import Benchmark

BLOCKSIZE = 64
NF4_CODEBOOK = [
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
    0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
    0.7229568362236023, 1.0,
]


class BitsandbytesMpsBenchmark(Benchmark):
    seed = 42

    def _quantize(self, n, k):
        w = torch.randn(n, k, device=self.device, dtype=torch.float16)
        packed, absmax = self.kernel.quantize_4bit(w.flatten(), blocksize=BLOCKSIZE, quant_type=self.kernel.NF4)
        return packed, absmax

    def _setup_dequant(self, n, k):
        self.numel = n * k
        self.packed, self.absmax = self._quantize(n, k)
        self.out = torch.empty(self.numel, device=self.device, dtype=torch.float16)

    def _run_dequant(self):
        self.out = self.kernel.dequantize_4bit(
            self.packed, self.absmax, BLOCKSIZE, self.kernel.NF4, self.numel, torch.float16
        )

    def _verify_dequant(self):
        codebook = torch.tensor(NF4_CODEBOOK, device=self.device)
        idx = torch.stack([self.packed >> 4, self.packed & 0x0F], dim=-1).flatten().long()
        absmax = self.absmax.repeat_interleave(BLOCKSIZE)
        return (codebook[idx] * absmax).half()

    def setup_dequantize(self):
        self._setup_dequant(4096, 4096)

    def benchmark_dequantize(self):
        self._run_dequant()

    def verify_dequantize(self):
        return self._verify_dequant()

    def setup_dequantize_large(self):
        self._setup_dequant(14336, 4096)

    def benchmark_dequantize_large(self):
        self._run_dequant()

    def verify_dequantize_large(self):
        return self._verify_dequant()

    # Llama-3-8B projections: decode (gemv) and prefill (gemm).
    def _setup_matmul(self, m, n, k):
        self.n = n
        packed, absmax = self._quantize(n, k)
        self.w, self.w_absmax = packed.view(n, k // 2), absmax.view(n, -1)
        self.x = torch.randn(m, k, device=self.device, dtype=torch.float16) / 256

    def _dequant_w(self):
        codebook = torch.tensor(NF4_CODEBOOK, device=self.device)
        idx = torch.stack([self.w >> 4, self.w & 0x0F], dim=-1).flatten(-2).long()
        return (codebook[idx].unflatten(-1, (-1, BLOCKSIZE)) * self.w_absmax.float()[..., None]).flatten(-2)

    def _verify_gemv(self):
        return (self._dequant_w() @ self.x[0].float()).half()

    def _verify_gemm(self):
        return (self.x.float() @ self._dequant_w().T).half()

    def _run_gemv(self):
        self.out = self.kernel.gemv_4bit(self.x[0], self.w, self.w_absmax, self.n, BLOCKSIZE, self.kernel.NF4)

    def _run_gemm(self):
        self.out = self.kernel.gemm_4bit(self.x, self.w, self.w_absmax, self.n, BLOCKSIZE, self.kernel.NF4)

    def setup_gemv(self):
        self._setup_matmul(1, 4096, 4096)

    def benchmark_gemv(self):
        self._run_gemv()

    def verify_gemv(self):
        return self._verify_gemv()

    def setup_gemv_large(self):
        self._setup_matmul(1, 14336, 4096)

    def benchmark_gemv_large(self):
        self._run_gemv()

    def verify_gemv_large(self):
        return self._verify_gemv()

    def setup_gemm(self):
        self._setup_matmul(128, 4096, 4096)

    def benchmark_gemm(self):
        self._run_gemm()

    def verify_gemm(self):
        return self._verify_gemm()

    def setup_gemm_large(self):
        self._setup_matmul(2048, 14336, 4096)

    def benchmark_gemm_large(self):
        self._run_gemm()

    def verify_gemm_large(self):
        return self._verify_gemm()
