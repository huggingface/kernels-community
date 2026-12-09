# The kernels follow `causal_conv1d_fwd_kernel` and `causal_conv1d_bwd_kernel` of flash-linear-attention
# (fla/modules/causal_conv1d/ops.py, MIT, Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li), with the taps of
# vLLM's Inkling 2 short convolution (vllm/models/inkling2/nvidia/ops/sconv.py, Apache-2.0, Copyright contributors to
# the vLLM project): the static tap of each channel plus the token's dynamic tap of its head,
#
#     y[t, c] = sum_lag (weight[lag, c] + dyn[t, head(c), lag]) * x[t - lag, c]
#
# Packed sequences are kept apart with `seq_idx` as in transformers: a tap only reads tokens of its own sequence, and
# the history inputs before the first token count as the first token's sequence.
#
# `x` is read through its strides and missing history is zero, so neither the layout nor the padding is copied.

import torch
import triton
import triton.language as tl


@triton.heuristics({"HAS_SEQ_IDX": lambda args: args["seq_idx"] is not None})
@triton.jit
def dynamic_conv1d_fwd_kernel(
    x,  # [B, C, P + T], strided: `P` history inputs, then the tokens
    y,  # [B, T, C]
    weight,  # [W, C], `weight[lag]` weighting the token `lag` steps back
    dyn,  # [B, T, H, W]
    seq_idx,  # [B, T]
    T,
    P,
    stride_xb,
    stride_xc,
    stride_xl,
    C: tl.constexpr,
    H: tl.constexpr,
    HD: tl.constexpr,
    W: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
):
    i_h, i_t, i_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b = i_b.to(tl.int64)

    o_d = tl.arange(0, BD)
    o_c = i_h * HD + o_d
    o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
    m_d = o_d < HD
    m_t = o_t < T
    m_y = m_t[:, None] & m_d[None, :]
    p_x = x + i_b * stride_xb + o_c[None, :] * stride_xc

    if HAS_SEQ_IDX:
        b_s = tl.load(seq_idx + i_b * T + o_t, mask=m_t, other=0)

    b_y = tl.zeros((BT, BD), dtype=tl.float32)
    for i_w in tl.static_range(0, W):
        o_l = P + o_t - i_w
        b_x = tl.load(
            p_x + o_l[:, None] * stride_xl,
            mask=m_y & (o_l >= 0)[:, None],
            other=0.0,
        ).to(tl.float32)
        if HAS_SEQ_IDX:
            b_sx = tl.load(
                seq_idx + i_b * T + tl.maximum(o_t - i_w, 0), mask=m_t, other=0
            )
            b_x = tl.where((b_sx == b_s)[:, None], b_x, 0.0)
        b_w = tl.load(weight + i_w * C + o_c, mask=m_d, other=0.0).to(tl.float32)[
            None, :
        ]
        b_w += tl.load(
            dyn + ((i_b * T + o_t) * H + i_h) * W + i_w, mask=m_t, other=0.0
        ).to(tl.float32)[:, None]
        b_y += b_x * b_w

    tl.store(
        y + (i_b * T + o_t)[:, None] * C + o_c[None, :],
        b_y.to(y.dtype.element_ty),
        mask=m_y,
    )


@triton.heuristics({"HAS_SEQ_IDX": lambda args: args["seq_idx"] is not None})
@triton.jit
def dynamic_conv1d_bwd_kernel(
    x,
    weight,
    dyn,
    seq_idx,
    dy,  # [B, T, C]
    dx,  # [B, P + T, C]
    dw,  # [B * NT, W, C], one partial sum per tile
    ddyn,  # [B, T, H, W]
    T,
    P,
    stride_xb,
    stride_xc,
    stride_xl,
    C: tl.constexpr,
    H: tl.constexpr,
    HD: tl.constexpr,
    W: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
):
    i_h, i_t, i_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_tg = i_b * tl.num_programs(1) + i_t
    i_b = i_b.to(tl.int64)

    o_d = tl.arange(0, BD)
    o_c = i_h * HD + o_d
    o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
    m_d = o_d < HD
    m_t = o_t < T
    p_x = x + i_b * stride_xb + o_c[None, :] * stride_xc

    # Taps: the tile's tokens `o_t` read the inputs `P + o_t - lag`
    b_dy = tl.load(
        dy + (i_b * T + o_t)[:, None] * C + o_c[None, :],
        mask=m_t[:, None] & m_d[None, :],
        other=0.0,
    )
    b_dy = b_dy.to(tl.float32)
    if HAS_SEQ_IDX:
        b_s = tl.load(seq_idx + i_b * T + o_t, mask=m_t, other=0)
    for i_w in tl.static_range(0, W):
        o_l = P + o_t - i_w
        b_x = tl.load(
            p_x + o_l[:, None] * stride_xl,
            mask=(m_t & (o_l >= 0))[:, None] & m_d[None, :],
            other=0.0,
        ).to(tl.float32)
        if HAS_SEQ_IDX:
            b_sx = tl.load(
                seq_idx + i_b * T + tl.maximum(o_t - i_w, 0), mask=m_t, other=0
            )
            b_x = tl.where((b_sx == b_s)[:, None], b_x, 0.0)
        b_xdy = b_x * b_dy
        tl.store(
            ddyn + ((i_b * T + o_t) * H + i_h) * W + i_w,
            tl.sum(b_xdy, 1).to(ddyn.dtype.element_ty),
            mask=m_t,
        )
        tl.store(dw + (i_tg * W + i_w) * C + o_c, tl.sum(b_xdy, 0), mask=m_d)

    # Inputs: the tile covers the last `T + W - 1` inputs, the row `r` being the input `P - (W - 1) + r`, read by the
    # tokens `r - (W - 1) + lag`
    b_dx = tl.zeros((BT, BD), dtype=tl.float32)
    for i_w in tl.static_range(0, W):
        o_dy = o_t - (W - 1) + i_w
        m_dy = (o_dy >= 0) & (o_dy < T)
        b_dyi = tl.load(
            dy + (i_b * T + o_dy)[:, None] * C + o_c[None, :],
            mask=m_dy[:, None] & m_d[None, :],
            other=0.0,
        )
        b_w = tl.load(weight + i_w * C + o_c, mask=m_d, other=0.0).to(tl.float32)[
            None, :
        ]
        b_w += tl.load(
            dyn + ((i_b * T + o_dy) * H + i_h) * W + i_w, mask=m_dy, other=0.0
        ).to(tl.float32)[:, None]
        b_wdy = b_dyi.to(tl.float32) * b_w
        if HAS_SEQ_IDX:
            b_sy = tl.load(seq_idx + i_b * T + o_dy, mask=m_dy, other=0)
            b_sx = tl.load(
                seq_idx + i_b * T + tl.maximum(o_dy - i_w, 0), mask=m_dy, other=0
            )
            b_wdy = tl.where((b_sx == b_sy)[:, None], b_wdy, 0.0)
        b_dx += b_wdy
    o_l = P - (W - 1) + o_t
    m_x = ((o_t < T + W - 1) & (o_l >= 0))[:, None] & m_d[None, :]
    tl.store(
        dx + (i_b * (P + T) + o_l)[:, None] * C + o_c[None, :],
        b_dx.to(dx.dtype.element_ty),
        mask=m_x,
    )


@triton.jit
def dynamic_conv1d_update_kernel(
    x,  # [B, C], strided: the token
    conv_state,  # [B, C, L], strided: the last `L >= W - 1` inputs, updated in place
    y,  # [B, C]
    weight,  # [W, C]
    dyn,  # [B, H, W]
    stride_xb,
    stride_xc,
    stride_sb,
    stride_sc,
    stride_sl,
    C: tl.constexpr,
    H: tl.constexpr,
    HD: tl.constexpr,
    W: tl.constexpr,
    L: tl.constexpr,
    BD: tl.constexpr,
):
    i_h, i_b = tl.program_id(0), tl.program_id(1)
    i_b = i_b.to(tl.int64)

    o_d = tl.arange(0, BD)
    o_c = i_h * HD + o_d
    m_d = o_d < HD
    p_s = conv_state + i_b * stride_sb + o_c * stride_sc

    # The token is tap 0, the state's last `W - 1` columns are taps `1..W - 1`
    b_xt = tl.load(x + i_b * stride_xb + o_c * stride_xc, mask=m_d, other=0.0)
    b_y = tl.zeros((BD,), dtype=tl.float32)
    for i_w in tl.static_range(0, W):
        if i_w == 0:
            b_x = b_xt.to(tl.float32)
        else:
            b_x = tl.load(p_s + (L - i_w) * stride_sl, mask=m_d, other=0.0).to(
                tl.float32
            )
        b_w = tl.load(weight + i_w * C + o_c, mask=m_d, other=0.0).to(tl.float32)
        b_w += tl.load(dyn + (i_b * H + i_h) * W + i_w).to(tl.float32)
        b_y += b_x * b_w
    tl.store(y + i_b * C + o_c, b_y, mask=m_d)

    # Shift the state left by one and append the token
    for i_l in tl.static_range(0, L - 1):
        tl.store(
            p_s + i_l * stride_sl,
            tl.load(p_s + (i_l + 1) * stride_sl, mask=m_d, other=0.0),
            mask=m_d,
        )
    tl.store(p_s + (L - 1) * stride_sl, b_xt.to(conv_state.dtype.element_ty), mask=m_d)


def _launch(x, dyn, rows, block_t):
    batch_size, channels, length = x.shape
    seq_len, num_heads, kernel_size = dyn.shape[1:]
    head_dim = channels // num_heads
    return dict(
        T=seq_len,
        P=length - seq_len,
        stride_xb=x.stride(0),
        stride_xc=x.stride(1),
        stride_xl=x.stride(2),
        C=channels,
        H=num_heads,
        HD=head_dim,
        W=kernel_size,
        BT=block_t,
        BD=triton.next_power_of_2(head_dim),
    ), (num_heads, triton.cdiv(rows, block_t), batch_size)


class DynamicCausalConv1dFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, dyn, seq_idx, block_t=32):
        weight, dyn = weight.contiguous(), dyn.contiguous()
        if seq_idx is not None:
            seq_idx = seq_idx.to(device=x.device, dtype=torch.int32).contiguous()
        batch_size, seq_len = dyn.shape[:2]
        y = x.new_empty(batch_size, seq_len, x.shape[1], dtype=torch.float32)
        meta, grid = _launch(x, dyn, seq_len, block_t)
        dynamic_conv1d_fwd_kernel[grid](x, y, weight, dyn, seq_idx, **meta)
        ctx.save_for_backward(x, weight, dyn, seq_idx)
        ctx.block_t = block_t
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, dyn, seq_idx = ctx.saved_tensors
        batch_size, channels, length = x.shape
        seq_len, kernel_size = dyn.shape[1], dyn.shape[-1]
        meta, grid = _launch(x, dyn, seq_len + kernel_size - 1, ctx.block_t)
        # Inputs before the last `T + W - 1` get no gradient
        new = torch.zeros if length > seq_len + kernel_size - 1 else torch.empty
        dx = new(batch_size, length, channels, dtype=x.dtype, device=x.device)
        dw = x.new_empty(grid[2] * grid[1], *weight.shape, dtype=torch.float32)
        ddyn = torch.empty_like(dyn)
        dynamic_conv1d_bwd_kernel[grid](
            x, weight, dyn, seq_idx, dy.contiguous(), dx, dw, ddyn, **meta
        )
        return dx.transpose(1, 2), dw.sum(0).to(weight.dtype), ddyn, None, None


def dynamic_causal_conv1d(x, weight, dyn, seq_idx=None):
    """
    Causal depthwise convolution whose taps are `weight` (`[W, C]`) plus each token's `dyn` (`[B, T, H, W]`), shared
    within each of the `H` heads. `x` (`[B, C, P + T]`, any strides) holds `P >= 0` history inputs before the tokens;
    taps before them read zeros. Returns the `[B, T, C]` output in float32.
    """
    return DynamicCausalConv1dFunction.apply(x, weight, dyn, seq_idx)


def dynamic_causal_conv1d_update(x, conv_state, weight, dyn):
    """
    One decode step of `dynamic_causal_conv1d`, forward only. `x` (`[B, C]`) is the token, `conv_state`
    (`[B, C, L]`, `L >= W - 1`) holds the inputs before it and is shifted by one in place, `dyn` is `[B, H, W]`.
    Returns the `[B, C]` output in float32.
    """
    batch_size, num_heads, kernel_size = dyn.shape
    channels, state_len = conv_state.shape[-2:]
    if state_len < kernel_size - 1:
        raise ValueError(
            f"conv_state holds {state_len} inputs, the kernel needs at least {kernel_size - 1}"
        )
    head_dim = channels // num_heads
    y = x.new_empty(batch_size, channels, dtype=torch.float32)
    dynamic_conv1d_update_kernel[(num_heads, batch_size)](
        x,
        conv_state,
        y,
        weight.contiguous(),
        dyn.contiguous(),
        x.stride(0),
        x.stride(1),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        C=channels,
        H=num_heads,
        HD=head_dim,
        W=kernel_size,
        L=state_len,
        BD=triton.next_power_of_2(head_dim),
    )
    return y
