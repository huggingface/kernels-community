import torch
import torch.nn as nn

from .rope import (
    RotateStyle,
    rope_cached_bwd,
    rope_cached_fwd,
    rope_cached_positions_bwd,
    rope_cached_positions_fwd,
)


_COMMON = dict(
    rotate_style=int(RotateStyle.NEOX),
    reuse_freqs_front_part=True,
    nope_first=False,
)


class _RoPECachedFunction(torch.autograd.Function):
    """RoPE on a `(seq, batch, heads, head_dim)` tensor, with AITER's backward kernels.

    The rotation is linear in `x`, so its gradient is the inverse rotation of the output gradient. Gradients
    w.r.t. `cos` / `sin` are not computed: they come from the rotary embedding, which has no trainable
    parameters, so we error out instead of silently dropping them if they are ever needed.
    """

    @staticmethod
    def forward(ctx, x, cos, sin, positions):
        ctx.save_for_backward(cos, sin, positions)
        if positions is None:
            return rope_cached_fwd(x, cos, sin, **_COMMON)
        return rope_cached_positions_fwd(x, cos, sin, positions, **_COMMON)

    @staticmethod
    def backward(ctx, grad_out):
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            raise RuntimeError(
                "aiter-rope does not compute gradients w.r.t. `cos` / `sin`. Detach them, or use the "
                "PyTorch implementation of the rotary embedding."
            )
        cos, sin, positions = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        if positions is None:
            grad_x = rope_cached_bwd(grad_out, cos, sin, **_COMMON)
        else:
            grad_x = rope_cached_positions_bwd(grad_out, cos, sin, positions, **_COMMON)
        return grad_x, None, None, None


def _to_sbhd(t: torch.Tensor) -> torch.Tensor:
    # transformers passes attention tensors as (batch, heads, seq, head_dim);
    # AITER's kernels operate in (seq, batch, heads, head_dim).
    return t.permute(2, 0, 1, 3).contiguous()


def _to_bhsd(t: torch.Tensor) -> torch.Tensor:
    return t.permute(1, 2, 0, 3)


def _apply_rotary(q, k, cos, sin):
    q_sbhd = _to_sbhd(q)
    k_sbhd = _to_sbhd(k)

    batch, seq_len, dim = cos.shape
    if batch == 1:
        # All batch rows share the same positions: index cos / sin by sequence position.
        cos_freqs = cos[0].unsqueeze(1).unsqueeze(1).contiguous()
        sin_freqs = sin[0].unsqueeze(1).unsqueeze(1).contiguous()
        positions = None
    else:
        # Rows can have different positions (e.g. left padding). The kernel ignores the batch
        # stride of cos / sin, so flatten them into a (batch * seq, dim) table and look up row
        # `b * seq_len + s` for token `s` of batch row `b`.
        cos_freqs = cos.reshape(batch * seq_len, 1, 1, dim).contiguous()
        sin_freqs = sin.reshape(batch * seq_len, 1, 1, dim).contiguous()
        positions = (
            torch.arange(batch * seq_len, device=cos.device).view(batch, seq_len).t()
        )
    q_out_sbhd = _RoPECachedFunction.apply(q_sbhd, cos_freqs, sin_freqs, positions)
    k_out_sbhd = _RoPECachedFunction.apply(k_sbhd, cos_freqs, sin_freqs, positions)

    return _to_bhsd(q_out_sbhd), _to_bhsd(k_out_sbhd)


def _apply_rotary_transformers(q, k, cos, sin, unsqueeze_dim=1):
    # Follow the broadcasting of transformers' `apply_rotary_pos_emb`, where `cos.unsqueeze(unsqueeze_dim)` must
    # broadcast against q / k, and bring everything to the layout `_apply_rotary` expects.
    if cos.dim() == 2:
        # (seq, head_dim) without a batch dimension, e.g. Pixtral's 2D RoPE called with unsqueeze_dim=0
        cos, sin = cos[None], sin[None]
        unsqueeze_dim += 1
    if unsqueeze_dim == 1:
        # q / k as (batch, heads, seq, head_dim)
        return _apply_rotary(q, k, cos, sin)
    if unsqueeze_dim == 2:
        # q / k as (batch, seq, heads, head_dim)
        q_out, k_out = _apply_rotary(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
        return q_out.transpose(1, 2), k_out.transpose(1, 2)
    raise ValueError(f"Unsupported layout: cos of shape {tuple(cos.shape)} with unsqueeze_dim={unsqueeze_dim}")


class apply_rotary_transformers(nn.Module):
    can_torch_compile: bool = True

    def forward(self, q, k, cos, sin, unsqueeze_dim=1):
        return _apply_rotary_transformers(q, k, cos, sin, unsqueeze_dim)


__all__ = ["apply_rotary_transformers"]
