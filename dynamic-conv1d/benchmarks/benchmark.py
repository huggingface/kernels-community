import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark


def reference(hidden_states, static_weight, dynamic_weights):
    """transformers' `dynamic_causal_conv1d_forward` (Inkling 2), without a cache."""
    batch_size, seq_len, channels = hidden_states.shape
    num_heads, kernel_size = dynamic_weights.shape[-2:]
    weights = static_weight.float().T.view(
        num_heads, -1, kernel_size
    ) + dynamic_weights.float().unsqueeze(-2)
    context = F.pad(hidden_states.transpose(1, 2), (kernel_size - 1, 0))
    windows = (
        context.unfold(-1, kernel_size, 1)
        .flip(-1)
        .transpose(1, 2)
        .reshape(*weights.shape)
    )
    return (windows * weights).sum(-1).reshape(batch_size, seq_len, channels)


class DynamicConv1dBenchmark(Benchmark):
    """Inkling 2's key/value convolution: 8 heads of 128 channels, 4 taps."""

    seed: int = 42

    def _setup(self, seq_len):
        self.x = torch.randn(1, seq_len, 8 * 128, device=self.device)
        self.static = torch.randn(4, 8 * 128, device=self.device)
        self.dyn = torch.randn(1, seq_len, 8, 4, device=self.device)
        self.layer = self.kernel.layers.dynamic_causal_conv1d_forward()

    def setup_base(self):
        self._setup(2048)

    def benchmark_base(self):
        self.out = self.layer(self.x, self.static, self.dyn, None, 0)

    def verify_base(self) -> torch.Tensor:
        return reference(self.x, self.static, self.dyn)

    def setup_large(self):
        self._setup(32768)

    def benchmark_large(self):
        self.out = self.layer(self.x, self.static, self.dyn, None, 0)

    def verify_large(self) -> torch.Tensor:
        return reference(self.x, self.static, self.dyn)
