import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark


def reference(hidden_states, static_weight, dynamic_weights):
    """transformers' Inkling 2 dynamic short conv, without a cache."""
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
        self.layer = self.kernel.layers.dynamic_causal_conv1d_fn()

    def setup_base(self):
        self._setup(2048)

    def benchmark_base(self):
        self.out = self.layer(self.x.transpose(1, 2), self.static, self.dyn)

    def verify_base(self) -> torch.Tensor:
        return reference(self.x, self.static, self.dyn)

    def setup_large(self):
        self._setup(32768)

    def benchmark_large(self):
        self.out = self.layer(self.x.transpose(1, 2), self.static, self.dyn)

    def verify_large(self) -> torch.Tensor:
        return reference(self.x, self.static, self.dyn)

    def setup_decode(self):
        # One decode step at batch 64, from a conv state of `kernel_size` inputs
        self.x = torch.randn(64, 8 * 128, device=self.device)
        self.state = torch.randn(64, 8 * 128, 4, device=self.device)
        self.static = torch.randn(4, 8 * 128, device=self.device)
        self.dyn = torch.randn(64, 8, 4, device=self.device)
        self.layer = self.kernel.layers.dynamic_causal_conv1d_update()

    def benchmark_decode(self):
        self.out = self.layer(self.x, self.state.clone(), self.static, self.dyn)

    def verify_decode(self) -> torch.Tensor:
        # Taps newest first: the token, then the state's last columns
        window = torch.cat([self.state, self.x[..., None]], -1)[..., -4:].flip(-1)
        taps = self.static.T.view(8, 128, 4) + self.dyn[:, :, None, :]
        return (window.view(64, 8, 128, 4) * taps).sum(-1).view(64, -1)
