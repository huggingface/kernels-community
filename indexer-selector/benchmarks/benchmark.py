import torch
import torch.nn.functional as F
from kernels.benchmark import Benchmark


class DeepseekV32IndexerSelectorBenchmark(Benchmark):
    """DeepSeek-V3.2's selector: 64 heads of 128 channels, top 2048 tokens."""

    seed: int = 42

    def _setup(self, seq_len):
        self.q = torch.randn(1, seq_len, 64, 128, device=self.device, dtype=torch.bfloat16)
        self.k = torch.randn(1, seq_len, 128, device=self.device, dtype=torch.bfloat16)
        self.hidden_states = torch.randn(1, seq_len, 7168, device=self.device, dtype=torch.bfloat16)
        self.mask = torch.arange(seq_len + 1, device=self.device)[None]
        self.layer = self.kernel.layers.DeepseekV32IndexerSelector()
        self.layer.n_heads, self.layer.index_topk, self.layer.softmax_scale = 64, 2048, 128**-0.5
        self.layer.weights_proj = torch.nn.Linear(7168, 64, bias=False, device=self.device, dtype=torch.bfloat16)

    def _select(self):
        self.out = self.layer(self.q, self.k, self.hidden_states, self.mask)

    def setup_base(self):
        self._setup(4096)

    def benchmark_base(self):
        self._select()

    def verify_base(self) -> torch.Tensor:
        # transformers' default: all the scores at once (12 GiB)
        with torch.no_grad():
            scores = F.relu(torch.einsum("bqhd,bkd->bqhk", self.q.float(), self.k.float()) * 128**-0.5)
            weights = self.layer.weights_proj(self.hidden_states).float() * 64**-0.5
            scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)
        future = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device).triu(1)
        values, indices = scores.masked_fill(future, float("-inf")).topk(2048, dim=-1)
        return indices.masked_fill(values == float("-inf"), -1)

    def setup_large(self):
        self._setup(16384)

    def benchmark_large(self):
        self._select()
