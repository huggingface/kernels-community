import torch

from kernels.benchmark import Benchmark

# ggml type id -> (values per block, bytes per block)
Q8_0, Q4_K = 8, 12
BLOCKS = {Q8_0: (32, 34), Q4_K: (256, 144)}


def _random_blocks(shape, cols, ggml_type, device):
    values, nbytes = BLOCKS[ggml_type]
    blocks = torch.randint(0, 256, (*shape, cols // values * nbytes), dtype=torch.uint8)
    # Keep every fp16 scale finite: clear the top exponent bit of each odd byte.
    blocks[..., 1::2] &= 0xBF
    return blocks.to(device)


def _q4_k_blocks(shape, cols, device):
    # Small d/dmin so outputs stay O(0.1-1).
    blocks = _random_blocks(shape, cols, Q4_K, device).unflatten(-1, (-1, 144))
    blocks[..., :4] = (torch.rand(*blocks.shape[:-1], 2, device=device) * 1e-3).half().view(torch.uint8)
    return blocks.flatten(-2)


def _dequant_q8_0(blocks, rows, cols):
    b = blocks.view(rows, cols // 32, 34)
    d = b[..., :2].contiguous().view(torch.float16).float()
    q = b[..., 2:].contiguous().view(torch.int8).float()
    return (d * q).reshape(rows, cols)


class GgmlQuantizationBenchmark(Benchmark):
    seed = 42

    def _setup_dequant(self, rows, cols):
        self.rows, self.cols = rows, cols
        self.blocks = _random_blocks((rows,), cols, Q8_0, self.device)
        self.out = torch.empty(rows, cols, device=self.device)

    def _run_dequant(self):
        self.out = self.kernel.dequantize(self.blocks, Q8_0, self.rows, self.cols, torch.float32)

    def setup_dequantize_q8_0(self):
        self._setup_dequant(4096, 4096)

    def benchmark_dequantize_q8_0(self):
        self._run_dequant()

    def verify_dequantize_q8_0(self):
        return _dequant_q8_0(self.blocks, self.rows, self.cols)

    def setup_dequantize_q8_0_large(self):
        self._setup_dequant(14336, 4096)

    def benchmark_dequantize_q8_0_large(self):
        self._run_dequant()

    def verify_dequantize_q8_0_large(self):
        return _dequant_q8_0(self.blocks, self.rows, self.cols)

    # Llama-3-8B decode projections, Q4_K weights.
    def _setup_gemv(self, tokens, out_features, in_features):
        self.out_features = out_features
        self.in_features = in_features
        self.blocks = _q4_k_blocks((out_features,), in_features, self.device)
        self.x = torch.randn(tokens, in_features, device=self.device) * 0.02

    def _run_gemv(self):
        self.out = self.kernel.mul_mat_vec(self.blocks, self.x, Q4_K, self.out_features)

    def _dequant_q4_k(self, blocks):
        return self.kernel.dequantize(blocks, Q4_K, self.out_features, self.in_features, torch.float32)

    def _verify_gemv(self):
        return self.x @ self._dequant_q4_k(self.blocks).T

    def setup_gemv_q4_k(self):
        self._setup_gemv(1, 4096, 4096)

    def benchmark_gemv_q4_k(self):
        self._run_gemv()

    def verify_gemv_q4_k(self):
        return self._verify_gemv()

    def setup_gemv_q4_k_large(self):
        self._setup_gemv(self.kernel.MAX_GEMV_ROWS, 14336, 4096)

    def benchmark_gemv_q4_k_large(self):
        self._run_gemv()

    def verify_gemv_q4_k_large(self):
        return self._verify_gemv()

    # Qwen3-30B-A3B experts: 128 experts, top-8, hidden 2048.
    def _setup_moe(self, tokens, out_features, n_experts=128, top_k=8, in_features=2048):
        self.out_features = out_features
        self.in_features = in_features
        self.blocks = _q4_k_blocks((n_experts, out_features), in_features, self.device)
        self.x = torch.randn(tokens, in_features, device=self.device) * 0.02
        self.ids = torch.rand(tokens, n_experts, device=self.device).topk(top_k, dim=-1).indices.int()

    def _run_moe(self):
        self.out = self.kernel.mul_mat_id(self.blocks, self.x, self.ids, Q4_K, self.out_features)

    def _verify_moe(self):
        out = torch.empty(*self.ids.shape, self.out_features, device=self.device)
        for e in self.ids.unique().tolist():
            m = self.ids == e
            out[m] = self.x[m.nonzero()[:, 0]] @ self._dequant_q4_k(self.blocks[e]).T
        return out

    def setup_mul_mat_id_q4_k(self):
        self._setup_moe(1, 768)

    def benchmark_mul_mat_id_q4_k(self):
        self._run_moe()

    def verify_mul_mat_id_q4_k(self):
        return self._verify_moe()

    def setup_mul_mat_id_q4_k_large(self):
        self._setup_moe(8, 1536)

    def benchmark_mul_mat_id_q4_k_large(self):
        self._run_moe()

    def verify_mul_mat_id_q4_k_large(self):
        return self._verify_moe()
