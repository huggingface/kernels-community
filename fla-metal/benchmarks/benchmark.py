import torch
from kernels.benchmark import Benchmark


class FlaMetalBenchmark(Benchmark):
    seed = 42

    def _setup(self, tokens, kda=False):
        shape = (1, tokens, 16, 128)
        self.q, self.k, self.v = torch.randn(3, *shape, device=self.device).unbind()
        self.g = -torch.rand(shape if kda else shape[:-1], device=self.device)
        self.beta = torch.rand(shape[:-1], device=self.device)
        self.state = torch.randn(1, 16, 128, 128, device=self.device) * 0.1
        self.out = torch.empty_like(self.v)

    def _run(self):
        self.out, self.last = self.op(
            self.q,
            self.k,
            self.v,
            self.g,
            self.beta,
            initial_state=self.state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )

    def _reference(self):
        q, k = (
            x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
            for x in (self.q, self.k)
        )
        g = self.g if self.g.ndim == 4 else self.g.unsqueeze(-1)
        state = self.state
        outputs = []
        for i in range(q.size(1)):
            key = k[:, i].unsqueeze(-1)
            state = state * g[:, i].exp().unsqueeze(-1)
            error = self.v[:, i] - (key * state).sum(-2)
            state = state + key * (error * self.beta[:, i].unsqueeze(-1)).unsqueeze(-2)
            outputs.append((q[:, i].unsqueeze(-1) * state).sum(-2) * 128**-0.5)
        return torch.stack(outputs, 1)

    def setup_decode(self):
        self._setup(1)
        self.op = self.kernel.layers.recurrent_gated_delta_rule()

    def benchmark_decode(self):
        self._run()

    def verify_decode(self):
        return self._reference()

    def setup_kda(self):
        self._setup(64, kda=True)
        self.op = self.kernel.layers.chunk_kimi_delta_attention()

    def benchmark_kda(self):
        self._run()

    def verify_kda(self):
        return self._reference()

    def setup_prefill(self):
        self._setup(2048)
        self.op = self.kernel.layers.tensorops_gated_delta_rule()

    def benchmark_prefill(self):
        self._run()

    def verify_prefill(self):
        return self._reference()
