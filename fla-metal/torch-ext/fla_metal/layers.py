"""Inference subset of FLA's fused recurrent gated delta rule for Apple GPUs."""

import torch
from torch import nn

from ._ops import add_op_namespace_prefix, ops


@torch.library.register_fake(add_op_namespace_prefix("delta"))
def _fake_delta(query, key, value, g, beta, initial, normalize, tensorops):
    return query.new_empty(value.shape), initial.new_empty(
        initial.shape, dtype=torch.float32
    )


@torch.library.register_fake(add_op_namespace_prefix("norm_gate"))
def _fake_norm(x, gate, weight, eps, silu):
    return x.new_empty(x.shape)


def _reference(q, k, v, g, beta, state, normalize):
    # An auto-sharded model can execute a layer on CPU after kernelization.
    dtype = q.dtype
    q, k, v, g, beta, state = (x.float() for x in (q, k, v, g, beta, state))
    if normalize:
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    ratio = v.size(2) // q.size(2)
    q, k = (x.repeat_interleave(ratio, dim=2) for x in (q, k))
    if g.ndim == 3:
        g = g.unsqueeze(-1)
    outputs = []
    for i in range(q.size(1)):
        state = state * g[:, i].exp().unsqueeze(-1)
        key = k[:, i].unsqueeze(-1)
        delta = (v[:, i] - (state * key).sum(-2)) * beta[:, i].unsqueeze(-1)
        state = state + key * delta.unsqueeze(-2)
        outputs.append((state * q[:, i].unsqueeze(-1)).sum(-2) * (q.size(-1) ** -0.5))
    return torch.stack(outputs, 1).to(dtype), state


def _run(
    query,
    key,
    value,
    g,
    beta,
    initial_state,
    output_final_state,
    use_qk_l2norm_in_kernel,
    kwargs,
    *,
    kda=False,
    tensorops=False,
):
    if any(
        kwargs.get(name) is not None
        for name in ("cu_seqlens", "cu_seq_lens_q", "seq_idx")
    ):
        raise NotImplementedError("Packed sequences are unsupported")
    b, t, h, k = query.shape
    hv, v = value.shape[-2:]
    if (
        value.ndim != 4
        or k == 0
        or min(b, t, h, hv, v) == 0
        or hv % h
        or key.shape != query.shape
        or value.shape[:2] != (b, t)
        or g.shape != ((b, t, hv, k) if kda else (b, t, hv))
        or beta.shape != (b, t, hv)
    ):
        raise ValueError("Invalid dense delta attention shapes or head ratio")
    shape = (b, hv, k, v)
    if initial_state is None:
        initial_state = query.new_zeros(shape, dtype=torch.float32)
    inputs = (query, key, value, g, beta, initial_state)
    if initial_state.shape != shape or any(x.device != query.device for x in inputs):
        raise ValueError("Expected colocated inputs and [B,HV,K,V] state")
    if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
        raise RuntimeError("Metal gated delta rule only supports inference")
    if query.device.type == "mps" and k in (32, 64, 96, 128) and v % 4 == 0:
        tensorops = tensorops and k == 128 and v % 16 == 0 and not kda
        out, state = ops.delta(*inputs, use_qk_l2norm_in_kernel, tensorops)
    else:
        out, state = _reference(*inputs, use_qk_l2norm_in_kernel)
    return out, state if output_final_state else None


class chunk_gated_delta_rule(nn.Module):
    can_torch_compile = True
    has_backward = False

    def forward(
        self,
        query,
        key,
        value,
        g,
        beta,
        chunk_size=64,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        **kwargs,
    ):
        return _run(
            query,
            key,
            value,
            g,
            beta,
            initial_state,
            output_final_state,
            use_qk_l2norm_in_kernel,
            kwargs,
        )


class recurrent_gated_delta_rule(nn.Module):
    can_torch_compile = True
    has_backward = False

    def forward(
        self,
        query,
        key,
        value,
        g,
        beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        **kwargs,
    ):
        return _run(
            query,
            key,
            value,
            g,
            beta,
            initial_state,
            output_final_state,
            use_qk_l2norm_in_kernel,
            kwargs,
        )


class chunk_kimi_delta_attention(nn.Module):
    can_torch_compile = True
    has_backward = False

    def forward(
        self,
        query,
        key,
        value,
        g,
        beta,
        chunk_size=64,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        **kwargs,
    ):
        return _run(
            query,
            key,
            value,
            g,
            beta,
            initial_state,
            output_final_state,
            use_qk_l2norm_in_kernel,
            kwargs,
            kda=True,
        )


class recurrent_kimi_delta_attention(nn.Module):
    can_torch_compile = True
    has_backward = False

    def forward(
        self,
        query,
        key,
        value,
        g,
        beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        **kwargs,
    ):
        return _run(
            query,
            key,
            value,
            g,
            beta,
            initial_state,
            output_final_state,
            use_qk_l2norm_in_kernel,
            kwargs,
            kda=True,
        )


class tensorops_gated_delta_rule(nn.Module):
    can_torch_compile = True
    has_backward = False

    def forward(
        self,
        query,
        key,
        value,
        g,
        beta,
        chunk_size=64,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        **kwargs,
    ):
        return _run(
            query,
            key,
            value,
            g,
            beta,
            initial_state,
            output_final_state,
            use_qk_l2norm_in_kernel,
            kwargs,
            tensorops=True,
        )


class FusedRMSNormGated(nn.Module):
    can_torch_compile = True
    has_backward = False

    def forward(self, hidden_states, gate):
        x = hidden_states
        if (
            gate.shape != x.shape
            or self.weight.shape != (x.shape[-1],)
            or gate.device != x.device
            or self.weight.device != x.device
        ):
            raise ValueError(
                "Expected colocated gate matching input and one weight per channel"
            )
        if self.activation not in ("silu", "sigmoid"):
            raise ValueError(f"Unsupported gate {self.activation}")
        silu = self.activation == "silu"
        if (
            x.device.type == "mps"
            and x.numel() > 0
            and not (
                torch.is_grad_enabled()
                and any(a.requires_grad for a in (x, gate, self.weight))
            )
        ):
            return ops.norm_gate(x, gate, self.weight, self.variance_epsilon, silu)
        norm = x.float() * torch.rsqrt(
            x.float().square().mean(-1, keepdim=True) + self.variance_epsilon
        )
        act = torch.nn.functional.silu(gate.float()) if silu else gate.float().sigmoid()
        return (norm * self.weight.float() * act).to(x.dtype)
