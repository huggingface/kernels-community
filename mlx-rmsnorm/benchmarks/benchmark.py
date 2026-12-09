import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark


class MlxRmsnormBenchmark(Benchmark):
    seed = 42

    def _setup(self, tokens, hidden, dtype=torch.float16):
        self.x = torch.randn(tokens, hidden, device=self.device, dtype=dtype)
        self.weight = (torch.randn(hidden, device=self.device) * 0.05 + 0.5).to(dtype)
        self.eps = 1e-5
        self.out = torch.empty_like(self.x)

    def _run(self):
        self.out = self.kernel.rmsnorm_forward(self.x, self.weight, self.eps)

    def _reference(self):
        return F.rms_norm(self.x.float(), (self.x.shape[-1],), self.weight.float(), self.eps).to(self.x.dtype)

    def setup_base(self):
        self._setup(16, 4096)

    def benchmark_base(self):
        self._run()

    def verify_base(self):
        return self._reference()

    def setup_large(self):
        self._setup(4096, 8192)

    def benchmark_large(self):
        self._run()

    def verify_large(self):
        return self._reference()
