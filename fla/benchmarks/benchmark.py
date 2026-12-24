import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark


class FlaBenchmark(Benchmark):
    seed: int = 42

    def _setup(self, model, batch, seq, heads, v_heads, head_dim, kda=False):
        self.params = dict(
            model=model,
            phase="prefill",
            batch=batch,
            seq_len=seq,
            heads=heads,
            v_heads=v_heads,
            head_dim=head_dim,
            dtype="bfloat16",
            operation="kda" if kda else "gdn",
        )
        dtype = torch.bfloat16
        self.q = torch.randn(
            batch, seq, heads, head_dim, device=self.device, dtype=dtype
        )
        self.k = torch.randn(
            batch, seq, heads, head_dim, device=self.device, dtype=dtype
        )
        self.v = (
            torch.randn(batch, seq, v_heads, head_dim, device=self.device, dtype=dtype)
            * 4
        )
        g_shape = (batch, seq, v_heads, head_dim) if kda else (batch, seq, v_heads)
        self.g = F.logsigmoid(
            torch.randn(g_shape, device=self.device, dtype=torch.float32)
        )
        self.beta = torch.rand(batch, seq, v_heads, device=self.device, dtype=dtype)
        self.out = torch.empty_like(self.v)

    def _gdn(self):
        self.out, _ = self.kernel.chunk_gated_delta_rule(
            self.q, self.k, self.v, self.g, self.beta, use_qk_l2norm_in_kernel=True
        )

    def _kda(self):
        self.out, _ = self.kernel.chunk_kda(
            self.q, self.k, self.v, self.g, self.beta, use_qk_l2norm_in_kernel=True
        )

    def _ref(self, chunk=64):
        q, k, v, beta = (x.float() for x in (self.q, self.k, self.v, self.beta))
        B, T, H, K = q.shape
        HV, V, NT = v.shape[2], v.shape[3], T // chunk
        q, k = (
            F.normalize(x, dim=-1, eps=1e-6).repeat_interleave(HV // H, dim=2)
            for x in (q, k)
        )
        g = self.g if self.g.dim() == 4 else self.g[..., None].expand(B, T, HV, K)

        def ch(x):
            return x.reshape(B, NT, chunk, HV, -1).permute(0, 3, 1, 2, 4).contiguous()

        q, k, v, g, beta = ch(q) * K**-0.5, ch(k), ch(v), ch(g).cumsum(-2), ch(beta)
        A = torch.empty(*g.shape[:-1], chunk, device=q.device)
        Aq = torch.empty_like(A)
        for i in range(chunk):
            e = (g - g[..., i : i + 1, :]).clamp(max=0).exp()
            ki = k[..., i, :, None]
            A[..., i] = ((k * e) @ ki)[..., 0]
            Aq[..., i] = ((q * e) @ ki)[..., 0]
        M = torch.eye(chunk, device=q.device) + (A * beta).tril(-1)
        Aq = Aq.tril()
        u = torch.linalg.solve_triangular(M, v * beta, upper=False, unitriangular=True)
        w = torch.linalg.solve_triangular(
            M, k * beta * g.exp(), upper=False, unitriangular=True
        )
        qg, gl = q * g.exp(), g[..., -1:, :]
        kd = ((gl - g).exp() * k).transpose(-1, -2)
        S = q.new_zeros(B, HV, K, V)
        o = torch.empty_like(v)
        for n in range(NT):
            vn = u[:, :, n] - w[:, :, n] @ S
            o[:, :, n] = qg[:, :, n] @ S + Aq[:, :, n] @ vn
            S = S * gl[:, :, n].transpose(-1, -2).exp() + kd[:, :, n] @ vn
        return o.permute(0, 2, 3, 1, 4).reshape(B, T, HV, V).to(self.out.dtype)

    def setup_gdn_qwen3_5_9b(self):
        self._setup("Qwen3.5-9B", batch=1, seq=2048, heads=16, v_heads=32, head_dim=128)

    def benchmark_gdn_qwen3_5_9b(self):
        self._gdn()

    def verify_gdn_qwen3_5_9b(self):
        return self._ref()

    def setup_gdn_qwen3_5_27b(self):
        self._setup(
            "Qwen3.5-27B", batch=1, seq=2048, heads=16, v_heads=48, head_dim=128
        )

    def benchmark_gdn_qwen3_5_27b(self):
        self._gdn()

    def verify_gdn_qwen3_5_27b(self):
        return self._ref()

    def setup_kda_kimi_linear_1k(self):
        self._setup(
            "Kimi-Linear-48B-A3B",
            batch=2,
            seq=1024,
            heads=32,
            v_heads=32,
            head_dim=128,
            kda=True,
        )

    def benchmark_kda_kimi_linear_1k(self):
        self._kda()

    def verify_kda_kimi_linear_1k(self):
        return self._ref()

    def setup_kda_kimi_linear_2k(self):
        self._setup(
            "Kimi-Linear-48B-A3B",
            batch=1,
            seq=2048,
            heads=32,
            v_heads=32,
            head_dim=128,
            kda=True,
        )

    def benchmark_kda_kimi_linear_2k(self):
        self._kda()

    def verify_kda_kimi_linear_2k(self):
        return self._ref()
