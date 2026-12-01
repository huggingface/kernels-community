import torch

from kernels.benchmark import Benchmark

GROUP_SIZE, BITS = 64, 4


def _dequant_affine_4bit(wq, scales, biases):
    w = wq.view(torch.int32)
    q = torch.stack([(w >> (4 * i)) & 0xF for i in range(8)], dim=-1).flatten(-2).float()
    q = q.unflatten(-1, (scales.shape[-1], GROUP_SIZE))
    return (q * scales.float()[..., None] + biases.float()[..., None]).flatten(-2)


class MlxQuantizationBenchmark(Benchmark):
    seed = 42

    def _quantize(self, *shape, dtype=torch.float16):
        w = torch.randn(*shape, device=self.device, dtype=dtype) * 0.02
        return self.kernel.quantize(w, GROUP_SIZE, BITS)

    def _setup_dequant(self, n, k):
        self.wq, self.scales, self.biases = self._quantize(n, k)
        self.out = torch.empty(n, k, device=self.device, dtype=torch.float16)

    def _run_dequant(self):
        self.out = self.kernel.dequantize(self.wq, self.scales, self.biases, GROUP_SIZE, BITS)

    def setup_dequantize(self):
        self._setup_dequant(4096, 4096)

    def benchmark_dequantize(self):
        self._run_dequant()

    def verify_dequantize(self):
        return _dequant_affine_4bit(self.wq, self.scales, self.biases).half()

    def setup_dequantize_large(self):
        self._setup_dequant(14336, 4096)

    def benchmark_dequantize_large(self):
        self._run_dequant()

    def verify_dequantize_large(self):
        return _dequant_affine_4bit(self.wq, self.scales, self.biases).half()

    # Llama-3-8B projections: decode (qmv) and prefill (qmm).
    def _setup_qmm(self, m, n, k, dtype=torch.bfloat16):
        self.wq, self.scales, self.biases = self._quantize(n, k, dtype=dtype)
        self.x = torch.randn(m, k, device=self.device, dtype=dtype) * 0.1

    def _run_qmm(self):
        self.out = self.kernel.quantized_matmul(self.x, self.wq, self.scales, self.biases, True, GROUP_SIZE, BITS)

    def setup_qmv(self):
        self._setup_qmm(1, 4096, 4096)

    def benchmark_qmv(self):
        self._run_qmm()

    def verify_qmv(self):
        return self._verify_qmm()

    def setup_qmm_large(self):
        self._setup_qmm(2048, 14336, 4096)

    def benchmark_qmm_large(self):
        self._run_qmm()

    def verify_qmm_large(self):
        return self._verify_qmm()

    # Qwen3-30B-A3B experts: 128 experts, top-8, hidden 2048, routed rows sorted by expert.
    def _setup_gather(self, tokens, n, n_experts=128, top_k=8, k=2048, dtype=torch.bfloat16):
        self.wq, self.scales, self.biases = self._quantize(n_experts, n, k, dtype=dtype)
        ids = torch.rand(tokens, n_experts, device=self.device).topk(top_k, dim=-1).indices.flatten()
        self.rhs = ids.sort().values
        self.x = torch.randn(self.rhs.numel(), 1, k, device=self.device, dtype=dtype) * 0.1

    def _verify_qmm(self):
        return (self.x.float() @ _dequant_affine_4bit(self.wq, self.scales, self.biases).T).to(self.x.dtype)

    def _verify_gather(self):
        out = torch.empty(*self.x.shape[:2], self.wq.shape[1], device=self.device)
        for e in self.rhs.unique().tolist():
            m = self.rhs == e
            out[m] = self.x[m].float() @ _dequant_affine_4bit(self.wq[e], self.scales[e], self.biases[e]).T
        return out.to(self.x.dtype)

    def _run_gather(self):
        self.out = self.kernel.gather_qmm(
            self.x, self.wq, self.scales, self.biases, rhs_indices=self.rhs,
            group_size=GROUP_SIZE, bits=BITS, sorted_indices=True,
        )

    def setup_gather_qmm(self):
        self._setup_gather(1, 768)

    def benchmark_gather_qmm(self):
        self._run_gather()

    def verify_gather_qmm(self):
        return self._verify_gather()

    def setup_gather_qmm_large(self):
        self._setup_gather(512, 1536)

    def benchmark_gather_qmm_large(self):
        self._run_gather()

    def verify_gather_qmm_large(self):
        return self._verify_gather()
