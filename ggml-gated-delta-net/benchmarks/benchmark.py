import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark


def _reference_gdn(q, k, v, g, beta, state):
    q, k, v, g, beta = (t.transpose(1, 2).float() for t in (q, k, v, g, beta))
    n_seqs, n_heads, n_tokens, head_dim = k.shape
    q = q * head_dim**-0.5
    out = torch.empty(n_seqs, n_heads, n_tokens, head_dim, device=v.device)
    s = state.float().transpose(-1, -2)
    for i in range(n_tokens):
        s = s * g[:, :, i].exp()[..., None, None]
        kv_mem = (k[:, :, i, :, None] * s).sum(-2)
        delta = (v[:, :, i] - kv_mem) * beta[:, :, i, None]
        s = s + k[:, :, i, :, None] * delta[:, :, None, :]
        out[:, :, i] = (q[:, :, i, :, None] * s).sum(-2)
    return out.transpose(1, 2)


class GgmlGatedDeltaNetBenchmark(Benchmark):
    seed = 42

    # Qwen3-Next linear attention: 32 value heads, head_dim 128 (q/k pre-expanded).
    def _setup_gdn(self, n_seqs, n_tokens, n_heads=32, head_dim=128):
        shape = (n_seqs, n_tokens, n_heads, head_dim)
        self.q = F.normalize(torch.randn(shape, device=self.device), dim=-1)
        self.k = F.normalize(torch.randn(shape, device=self.device), dim=-1)
        self.v = torch.randn(shape, device=self.device)
        self.g = -torch.randn(n_seqs, n_tokens, n_heads, device=self.device).abs()
        self.beta = torch.randn(n_seqs, n_tokens, n_heads, device=self.device).sigmoid()
        self.state = torch.randn(n_seqs, n_heads, head_dim, head_dim, device=self.device) * 0.1
        self.out = torch.empty(shape, device=self.device)

    def _run_gdn(self):
        self.out, _ = self.kernel.gated_delta_net(self.q, self.k, self.v, self.g, self.beta, self.state)

    def _verify_gdn(self):
        return _reference_gdn(self.q, self.k, self.v, self.g, self.beta, self.state)

    def setup_gdn_decode(self):
        self._setup_gdn(n_seqs=8, n_tokens=1)

    def benchmark_gdn_decode(self):
        self._run_gdn()

    def verify_gdn_decode(self):
        return self._verify_gdn()

    def setup_gdn_large(self):
        self._setup_gdn(n_seqs=16, n_tokens=64)

    def benchmark_gdn_large(self):
        self._run_gdn()

    def verify_gdn_large(self):
        return self._verify_gdn()

    def _setup_l2(self, n_tokens, n_heads=32, head_dim=128):
        self.x = torch.randn(n_tokens, n_heads, head_dim, device=self.device)
        self.out = torch.empty_like(self.x)

    def setup_l2_norm_base(self):
        self._setup_l2(8)

    def benchmark_l2_norm_base(self):
        self.out = self.kernel.l2_norm(self.x, 1e-6)

    def verify_l2_norm_base(self):
        return F.normalize(self.x, dim=-1, eps=1e-6)

    def setup_l2_norm_large(self):
        self._setup_l2(4096)

    def benchmark_l2_norm_large(self):
        self.out = self.kernel.l2_norm(self.x, 1e-6)

    def verify_l2_norm_large(self):
        return F.normalize(self.x, dim=-1, eps=1e-6)
