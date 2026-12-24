import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark


class TriMulBenchmark(Benchmark):
    seed: int = 42

    def _setup(self, batch, seq_len, c_z=128):
        def w(*shape, scale):
            return (torch.randn(*shape, device=self.device) * scale).to(torch.bfloat16)

        self.weights = dict(
            norm_in_weight=w(c_z, scale=0.2),
            norm_in_bias=w(c_z, scale=0.1),
            p_in_weight=w(2 * c_z, c_z, scale=0.1),
            g_in_weight=w(2 * c_z, c_z, scale=0.1),
            norm_out_weight=w(c_z, scale=0.2),
            norm_out_bias=w(c_z, scale=0.1),
            p_out_weight=w(c_z, c_z, scale=0.1),
            g_out_weight=w(c_z, c_z, scale=0.1),
        )
        shape = (batch, seq_len, seq_len, c_z)
        self.pair = torch.randn(shape, device=self.device, dtype=torch.bfloat16)
        self.residual = torch.randn(shape, device=self.device, dtype=torch.bfloat16) * 0.1
        self.mask = torch.ones(batch, seq_len, seq_len, device=self.device, dtype=torch.bfloat16)

    def _run(self, direction):
        with torch.no_grad():
            self.out = self.kernel.triangle_multiplicative_update_with_residual(
                self.pair, direction, self.residual, None, mask=self.mask, **self.weights
            )

    def _ref(self):
        w = {k: v.float() for k, v in self.weights.items()}
        c_z = self.pair.shape[-1]
        x = F.layer_norm(self.pair.float(), (c_z,), w["norm_in_weight"], w["norm_in_bias"], 1e-5)
        d = torch.sigmoid(x @ w["g_in_weight"].T) * (x @ w["p_in_weight"].T) * self.mask.float()[..., None]
        a, b = d.permute(3, 0, 1, 2).split(c_z, dim=0)
        y = torch.einsum("dbik,dbjk->dbij", a, b).permute(1, 2, 3, 0)
        y = F.layer_norm(y, (c_z,), w["norm_out_weight"], w["norm_out_bias"], 1e-5)
        out = torch.sigmoid(x @ w["g_out_weight"].T) * (y @ w["p_out_weight"].T)
        return (self.residual.float() + out).to(torch.bfloat16)

    def setup_base(self):
        self._setup(1, 256)

    def benchmark_base(self):
        self._run("outgoing")

    def verify_base(self) -> torch.Tensor:
        return self._ref()

    def setup_large(self):
        self._setup(1, 768)

    def benchmark_large(self):
        self._run("outgoing")

    def verify_large(self) -> torch.Tensor:
        return self._ref()
