import torch

from kernels.benchmark import Benchmark


class TritonKernelsMoEBenchmark(Benchmark):
    seed: int = 42

    def _setup_routing(self, tokens, num_experts, top_k):
        self.top_k = top_k
        rank = torch.rand(tokens, num_experts, device=self.device).argsort(1) - num_experts // 2
        scale = (4 / num_experts) * (0.75 + 0.5 * torch.rand(tokens, 1, device=self.device))
        self.logits = (rank * scale).to(torch.bfloat16)
        self.out = torch.empty(tokens * top_k + num_experts, device=self.device)

    def _setup(self, tokens, hidden, inter, num_experts, top_k):
        dtype = torch.bfloat16
        self._setup_routing(tokens, num_experts, top_k)
        self.x = torch.randn(tokens, hidden, device=self.device, dtype=dtype) * 0.5
        self.w1 = torch.randn(num_experts, hidden, 2 * inter, device=self.device, dtype=dtype) * 0.02
        self.b1 = torch.zeros(num_experts, 2 * inter, device=self.device, dtype=torch.float32)
        self.w2 = torch.randn(num_experts, inter, hidden, device=self.device, dtype=dtype) * 0.02
        self.b2 = torch.zeros(num_experts, hidden, device=self.device, dtype=torch.float32)
        mo = self.kernel.matmul_ogs
        self.act = mo.FusedActivation(
            mo.FnSpecs("swiglu", self.kernel.swiglu.swiglu_fn, ("alpha", "limit")), (1.702, 7.0), 2
        )
        self.out = torch.empty_like(self.x)

    def _moe(self):
        mo = self.kernel.matmul_ogs.matmul_ogs
        rdata, gather, scatter = self.kernel.routing.routing(self.logits, self.top_k)
        h = mo(self.x, self.w1, self.b1, rdata, gather_indx=gather, fused_activation=self.act)
        self.out = mo(h, self.w2, self.b2, rdata, scatter_indx=scatter, gammas=rdata.gate_scal)

    def _routing(self):
        self._r = self.kernel.routing.routing(self.logits, self.top_k)

    def _ref_routing(self):
        vals, idx = self.logits.float().topk(self.top_k, dim=1)
        return vals.softmax(-1), idx

    def _verify_routing(self):
        rdata, gather, _ = self._r
        out = rdata.gate_scal[gather.dst_indx].view(-1, self.top_k).sort(dim=1).values
        self.out = torch.cat([out.flatten().float(), rdata.expt_hist.float()])
        gates, idx = self._ref_routing()
        gates = gates.to(torch.bfloat16).sort(dim=1).values.flatten().float()
        return torch.cat([gates, torch.bincount(idx.flatten(), minlength=self.logits.shape[1]).float()])

    def _verify_moe(self):
        gates, idx = self._ref_routing()
        x = self.x.float()
        out = torch.zeros_like(x)
        for e in range(self.w1.shape[0]):
            t, j = (idx == e).nonzero(as_tuple=True)
            if t.numel() == 0:
                continue
            h = x[t] @ self.w1[e].float() + self.b1[e]
            gelu, lin = h[:, 0::2].clamp(max=7.0), h[:, 1::2].clamp(-7.0, 7.0)
            h = gelu * torch.sigmoid(1.702 * gelu) * (lin + 1)
            out.index_add_(0, t, (h @ self.w2[e].float() + self.b2[e]) * gates[t, j, None])
        return out.to(self.out.dtype)

    def setup_moe_base(self):
        self._setup(tokens=512, hidden=2048, inter=768, num_experts=128, top_k=8)

    def benchmark_moe_base(self):
        self._moe()

    def verify_moe_base(self):
        return self._verify_moe()

    def setup_moe_large(self):
        self._setup(tokens=4096, hidden=4096, inter=1536, num_experts=128, top_k=8)

    def benchmark_moe_large(self):
        self._moe()

    def verify_moe_large(self):
        return self._verify_moe()

    def setup_routing_base(self):
        self._setup_routing(tokens=512, num_experts=128, top_k=8)

    def benchmark_routing_base(self):
        self._routing()

    def verify_routing_base(self):
        return self._verify_routing()

    def setup_routing_large(self):
        self._setup_routing(tokens=4096, num_experts=128, top_k=8)

    def benchmark_routing_large(self):
        self._routing()

    def verify_routing_large(self):
        return self._verify_routing()
