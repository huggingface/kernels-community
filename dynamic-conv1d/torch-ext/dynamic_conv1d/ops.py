# The kernels follow `causal_conv1d_fwd_kernel` and `causal_conv1d_bwd_kernel` of flash-linear-attention
# (fla/modules/causal_conv1d/ops.py, MIT, Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li), with the taps of
# vLLM's Inkling 2 short convolution (vllm/models/inkling2/nvidia/ops/sconv.py, Apache-2.0, Copyright contributors to
# the vLLM project): the static tap of each channel plus the token's dynamic tap of its head,
#
#     y[t, c] = sum_lag (weight[lag, c] + dyn[t, head(c), lag]) * x[t - lag, c]
#
# Packed sequences are kept apart with `seq_idx` as in transformers: a tap only reads tokens of its own sequence, and
# the `W - 1` history rows before the first token count as the first token's sequence.

import torch
import triton
import triton.language as tl


@triton.heuristics({"HAS_SEQ_IDX": lambda args: args["seq_idx"] is not None})
@triton.jit
def dynamic_conv1d_fwd_kernel(
    x,  # [B, T + W - 1, C]: `W - 1` history rows, then the tokens
    y,  # [B, T, C]
    weight,  # [W, C], `weight[lag]` weighting the token `lag` steps back
    dyn,  # [B, T, H, W]
    seq_idx,  # [B, T]
    T,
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
    p_x = x + i_b * (T + W - 1) * C

    if HAS_SEQ_IDX:
        b_s = tl.load(seq_idx + i_b * T + o_t, mask=m_t, other=0)

    b_y = tl.zeros((BT, BD), dtype=tl.float32)
    for i_w in tl.static_range(0, W):
        b_x = tl.load(
            p_x + (o_t + W - 1 - i_w)[:, None] * C + o_c[None, :], mask=m_y, other=0.0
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
    dx,  # [B, T + W - 1, C]
    dw,  # [B * NT, W, C], one partial sum per tile
    ddyn,  # [B, T, H, W]
    T,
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
    p_x = x + i_b * (T + W - 1) * C

    # Taps: the tile's tokens `o_t` read the rows `o_t + W - 1 - lag` of `x`
    b_dy = tl.load(
        dy + (i_b * T + o_t)[:, None] * C + o_c[None, :],
        mask=m_t[:, None] & m_d[None, :],
        other=0.0,
    )
    b_dy = b_dy.to(tl.float32)
    if HAS_SEQ_IDX:
        b_s = tl.load(seq_idx + i_b * T + o_t, mask=m_t, other=0)
    for i_w in tl.static_range(0, W):
        b_x = tl.load(
            p_x + (o_t + W - 1 - i_w)[:, None] * C + o_c[None, :],
            mask=m_t[:, None] & m_d[None, :],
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

    # Inputs: the tile's rows `o_t` of `x` are read by the tokens `o_t - (W - 1) + lag`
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
    m_x = (o_t < T + W - 1)[:, None] & m_d[None, :]
    tl.store(
        dx + (i_b * (T + W - 1) + o_t)[:, None] * C + o_c[None, :],
        b_dx.to(dx.dtype.element_ty),
        mask=m_x,
    )


@triton.jit
def dynamic_conv1d_update_kernel(
    x,  # [B, W, C], strided: the `W - 1` history rows, then the token
    y,  # [B, 1, C]
    weight,  # [W, C]
    dyn,  # [B, 1, H, W]
    stride_xb,
    stride_xt,
    stride_xc,
    C: tl.constexpr,
    H: tl.constexpr,
    HD: tl.constexpr,
    W: tl.constexpr,
    BD: tl.constexpr,
):
    i_h, i_b = tl.program_id(0), tl.program_id(1)
    i_b = i_b.to(tl.int64)

    o_d = tl.arange(0, BD)
    o_c = i_h * HD + o_d
    m_d = o_d < HD
    p_x = x + i_b * stride_xb + o_c * stride_xc

    b_y = tl.zeros((BD,), dtype=tl.float32)
    for i_w in tl.static_range(0, W):
        b_x = tl.load(p_x + (W - 1 - i_w) * stride_xt, mask=m_d, other=0.0).to(
            tl.float32
        )
        b_w = tl.load(weight + i_w * C + o_c, mask=m_d, other=0.0).to(tl.float32)
        b_w += tl.load(dyn + (i_b * H + i_h) * W + i_w).to(tl.float32)
        b_y += b_x * b_w

    tl.store(y + i_b * C + o_c, b_y, mask=m_d)


def _launch(x, dyn, block_t):
    batch_size, rows, channels = x.shape
    num_heads, kernel_size = dyn.shape[-2:]
    head_dim = channels // num_heads
    return dict(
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
        x, weight, dyn = x.contiguous(), weight.contiguous(), dyn.contiguous()
        if seq_idx is not None:
            seq_idx = seq_idx.to(device=x.device, dtype=torch.int32).contiguous()
        batch_size, seq_len, num_heads, kernel_size = dyn.shape
        y = x.new_empty(batch_size, seq_len, x.shape[-1], dtype=torch.float32)
        meta, (n_h, _, n_b) = _launch(x, dyn, block_t)
        dynamic_conv1d_fwd_kernel[(n_h, triton.cdiv(seq_len, block_t), n_b)](
            x, y, weight, dyn, seq_idx, seq_len, **meta
        )
        ctx.save_for_backward(x, weight, dyn, seq_idx)
        ctx.block_t = block_t
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, dyn, seq_idx = ctx.saved_tensors
        seq_len = dyn.shape[1]
        meta, grid = _launch(x, dyn, ctx.block_t)
        dx = torch.empty_like(x)
        dw = x.new_empty(grid[2] * grid[1], *weight.shape, dtype=torch.float32)
        ddyn = torch.empty_like(dyn)
        dynamic_conv1d_bwd_kernel[grid](
            x, weight, dyn, seq_idx, dy.contiguous(), dx, dw, ddyn, seq_len, **meta
        )
        return dx, dw.sum(0).to(weight.dtype), ddyn, None, None


def dynamic_causal_conv1d(x, weight, dyn, seq_idx=None):
    """
    Causal depthwise convolution whose taps are `weight` (`[W, C]`) plus each token's `dyn` (`[B, T, H, W]`), shared
    within each of the `H` heads. `x` (`[B, T + W - 1, C]`) holds the `W - 1` history rows before the tokens. Returns the
    `[B, T, C]` output in float32.
    """
    return DynamicCausalConv1dFunction.apply(x, weight, dyn, seq_idx)


def dynamic_causal_conv1d_update(x, weight, dyn):
    """
    Decode step of `dynamic_causal_conv1d`, forward only: `x` (`[B, W, C]`, any strides) holds the `W - 1` history rows
    and the token, `dyn` is `[B, 1, H, W]`. Returns the `[B, 1, C]` output in float32.
    """
    batch_size, _, num_heads, kernel_size = dyn.shape
    channels = x.shape[-1]
    head_dim = channels // num_heads
    y = x.new_empty(batch_size, 1, channels, dtype=torch.float32)
    dynamic_conv1d_update_kernel[(num_heads, batch_size)](
        x,
        y,
        weight.contiguous(),
        dyn.contiguous(),
        x.stride(0),
        x.stride(1),
        x.stride(2),
        C=channels,
        H=num_heads,
        HD=head_dim,
        W=kernel_size,
        BD=triton.next_power_of_2(head_dim),
    )
    return y
