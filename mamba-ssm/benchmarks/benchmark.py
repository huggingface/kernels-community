import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark


class MambaSsmBenchmark(Benchmark):
    seed: int = 42

    def _setup_scan(self, model, batch, dim, seqlen, dstate=16):
        self.params = dict(
            model=model,
            phase="prefill",
            batch=batch,
            seq_len=seqlen,
            dim=dim,
            dstate=dstate,
            dtype="bfloat16",
            operation="selective_scan",
        )
        kw = dict(device=self.device, dtype=torch.bfloat16)
        self.u = torch.randn(batch, dim, seqlen, **kw) * 0.04
        self.delta = 0.5 * torch.rand(batch, dim, seqlen, **kw)
        self.z = torch.randn(batch, dim, seqlen, **kw)
        self.B = torch.randn(batch, dstate, seqlen, **kw) * 0.5
        self.C = torch.randn(batch, dstate, seqlen, **kw) * 0.5
        self.A = -torch.arange(
            1, dstate + 1, device=self.device, dtype=torch.float32
        ).repeat(dim, 1)
        self.D = torch.rand(dim, device=self.device, dtype=torch.float32)
        self.delta_bias = 0.5 * torch.rand(dim, device=self.device, dtype=torch.float32)
        self.out = torch.empty_like(self.u)

    def _scan(self):
        self.out = self.kernel.selective_scan_fn(
            self.u,
            self.delta,
            self.A,
            self.B,
            self.C,
            self.D,
            z=self.z,
            delta_bias=self.delta_bias,
            delta_softplus=True,
        )

    def _scan_ref(self, chunk=256):
        u, z = self.u.float(), self.z.float()
        delta = F.softplus(self.delta.float() + self.delta_bias[:, None])
        B, C = self.B.float(), self.C.float()
        x = u.new_zeros(u.shape[0], u.shape[1], self.A.shape[1])
        ys = []
        for s in range(0, u.shape[2], chunk):
            d = delta[:, :, s : s + chunk]
            dA = torch.exp(d[..., None] * self.A[:, None])
            dBu = (d * u[:, :, s : s + chunk])[..., None] * B[
                :, None, :, s : s + chunk
            ].transpose(-1, -2)
            xs = torch.empty_like(dA)
            for i in range(dA.shape[2]):
                x = torch.addcmul(dBu[:, :, i], dA[:, :, i], x)
                xs[:, :, i] = x
            ys.append(torch.einsum("bdln,bnl->bdl", xs, C[:, :, s : s + chunk]))
        y = torch.cat(ys, 2) + u * self.D[:, None]
        return (y * F.silu(z)).to(self.out.dtype)

    def setup_selective_scan_mamba_130m(self):
        self._setup_scan("Mamba-130M", 2, 1536, 2048)

    def benchmark_selective_scan_mamba_130m(self):
        self._scan()

    def verify_selective_scan_mamba_130m(self):
        return self._scan_ref()

    def setup_selective_scan_mamba_2_8b(self):
        self._setup_scan("Mamba-2.8B", 1, 5120, 2048)

    def benchmark_selective_scan_mamba_2_8b(self):
        self._scan()

    def verify_selective_scan_mamba_2_8b(self):
        return self._scan_ref()

    def _setup_ssd(self, model, batch, seqlen, nheads, headdim=64, dstate=128):
        # The state-spaces Mamba2 configs use one B/C group and 2x expansion.
        ngroups = 1
        self.params = dict(
            model=model,
            phase="prefill",
            batch=batch,
            seq_len=seqlen,
            heads=nheads,
            head_dim=headdim,
            dstate=dstate,
            groups=ngroups,
            chunk=256,
            dtype="bfloat16",
            operation="chunk_scan",
        )
        kw = dict(device=self.device, dtype=torch.bfloat16)
        self.x = torch.randn(batch, seqlen, nheads, headdim, **kw) * 0.1
        self.dt = torch.randn(batch, seqlen, nheads, **kw)
        self.B = torch.randn(batch, seqlen, ngroups, dstate, **kw) * 0.25
        self.C = torch.randn(batch, seqlen, ngroups, dstate, **kw) * 0.25
        self.A = -1 - 15 * torch.rand(nheads, device=self.device, dtype=torch.float32)
        self.D = torch.rand(nheads, device=self.device, dtype=torch.float32)
        self.dt_bias = torch.rand(nheads, device=self.device, dtype=torch.float32) - 4
        self.out = torch.empty_like(self.x)

    def _ssd(self):
        self.out = self.kernel.mamba_chunk_scan_combined(
            self.x,
            self.dt,
            self.A,
            self.B,
            self.C,
            256,
            D=self.D,
            dt_bias=self.dt_bias,
            dt_softplus=True,
        )

    def _ssd_ref(self, chunk=256):
        outs = []
        for b in range(self.x.shape[0]):
            x = self.x[b].float()
            L, H, P = x.shape
            NC = L // chunk
            dt = F.softplus(self.dt[b].float() + self.dt_bias)
            cum = (dt * self.A).view(NC, chunk, H).permute(0, 2, 1).cumsum(-1)
            xd = (x * dt[..., None]).view(NC, chunk, H, P).permute(0, 2, 1, 3)
            Bc = self.B[b, :, 0].float().view(NC, chunk, -1)
            Cc = self.C[b, :, 0].float().view(NC, chunk, -1)
            seg = (cum[..., :, None] - cum[..., None, :]).masked_fill(
                ~torch.ones(chunk, chunk, dtype=torch.bool, device=x.device).tril(),
                -torch.inf,
            )
            y = ((Cc @ Bc.transpose(-1, -2))[:, None] * seg.exp()) @ xd
            st = ((cum[..., -1:] - cum).exp()[..., None] * xd).transpose(-1, -2) @ Bc[
                :, None
            ]
            h = torch.zeros_like(st[0])
            for c in range(NC):
                y[c] += (Cc[c][None] @ h.transpose(-1, -2)) * cum[c].exp()[..., None]
                h = h * cum[c, :, -1].exp()[:, None, None] + st[c]
            outs.append(y.permute(0, 2, 1, 3).reshape(L, H, P) + x * self.D[:, None])
        return torch.stack(outs).to(self.out.dtype)

    def setup_chunk_scan_mamba2_130m(self):
        self._setup_ssd("Mamba2-130M", 2, 2048, 24)

    def benchmark_chunk_scan_mamba2_130m(self):
        self._ssd()

    def verify_chunk_scan_mamba2_130m(self):
        return self._ssd_ref()

    def setup_chunk_scan_mamba2_2_7b(self):
        self._setup_ssd("Mamba2-2.7B", 1, 4096, 80)

    def benchmark_chunk_scan_mamba2_2_7b(self):
        self._ssd()

    def verify_chunk_scan_mamba2_2_7b(self):
        return self._ssd_ref()
