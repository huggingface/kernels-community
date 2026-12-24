import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark


def _gather(states):
    pad = torch.zeros_like(states[:, :1])
    padded = torch.cat([pad, states, pad], dim=1)
    return torch.cat([padded[:, :-2], padded[:, 1:-1], padded[:, 2:]], dim=3)


class BandedAttentionBenchmark(Benchmark):
    seed: int = 42

    def _setup(self, batch, blocks, heads, block_size, head_dim=128, density=0.05):
        shape = (batch, blocks, block_size, heads, head_dim)
        self.q, self.k, self.v = (
            torch.randn(shape, device=self.device, dtype=torch.float32).transpose(2, 3) for _ in range(3)
        )
        mask = torch.rand(blocks, block_size, 3 * block_size, device=self.device) < density
        mask[0, :, :block_size] = False
        mask[-1, :, 2 * block_size :] = False
        mask[:, :, block_size : 2 * block_size] |= torch.eye(block_size, dtype=torch.bool, device=self.device)
        self.mask = mask
        self.scaling = head_dim**-0.5
        self.out = torch.empty_like(self.q)

    def _run(self):
        self.out = self.kernel.banded_attention(self.q, self.k, self.v, self.mask, self.scaling)

    def _ref(self):
        batch, blocks, heads, block_size, head_dim = self.q.shape
        n = batch * blocks
        k = _gather(self.k).reshape(n, heads, 3 * block_size, head_dim)
        v = _gather(self.v).reshape(n, heads, 3 * block_size, head_dim)
        q = self.q.reshape(n, heads, block_size, head_dim)
        mask = self.mask[None, :, None].expand(batch, -1, -1, -1, -1).reshape(n, 1, block_size, 3 * block_size)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scaling)
        return out.reshape(self.q.shape)

    def setup_base(self):
        self._setup(1, 161, 4, 256)

    def benchmark_base(self):
        self._run()

    def verify_base(self) -> torch.Tensor:
        return self._ref()

    def setup_large(self):
        self._setup(2, 640, 8, 256)

    def benchmark_large(self):
        self._run()

    def verify_large(self) -> torch.Tensor:
        return self._ref()
