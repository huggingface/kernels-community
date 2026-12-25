# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Helpers several formats share: calibrated (static) quant, scale buffers and their stores, the offline/inline act-
quant switch."""

import torch
import triton
import triton.language as tl


@triton.jit
def quantize_calibrated_act(vals, scale, OUT_DTYPE: tl.constexpr):
    """Static per-tensor activation quantization against a calibrated ``scale``, bit for bit with ModelOpt's input
    quantizer: ``vals / scale`` (a true divide; a reciprocal multiply rounds differently), clamped to the target's
    range, then INT8 rounded half-to-even (negative half-way values included; a cast would truncate) or saturating
    E4M3."""
    value = vals.to(tl.float32) / scale
    if OUT_DTYPE == tl.int8:
        value = tl.clamp(value, -128.0, 127.0)
        # Round to nearest even, including negative half-way values, on every backend.
        lower = tl.floor(value)
        fraction = value - lower
        value = lower + ((fraction > 0.5) | ((fraction == 0.5) & ((lower.to(tl.int32) & 1) != 0))).to(tl.float32)
    else:
        value = tl.clamp(value, -448.0, 448.0)
    return value.to(tl.int8 if OUT_DTYPE == tl.int8 else tl.float8e4nv)


@triton.jit
def zero_fill(Out, numel, BLOCK: tl.constexpr = 1024):
    """Zero ``numel`` int32s from one program, e.g. the consuming GEMM's split-K counters, saving it a launch."""
    for start in range(0, numel, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        tl.store(Out + offs, tl.zeros((BLOCK,), tl.int32), mask=offs < numel)


@triton.jit
def store_mx_act_scales(
    S,
    SOut,
    out_row,  # per-lane output row (any int vector: contiguous grid rows or scattered dests)
    s,
    row_mask,
    kb,
    T,
    K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWIZZLED: tl.constexpr,
    MASK: tl.constexpr,  # "rows" (per-lane), "blocks" (whole 128-row blocks past T), "none"
):
    """Store one act-quant scale tile. Row-major (``S``, per ``out_row``) or straight into the
    SWIZZLE_32_4_4 buffer (``SOut``) as PER-ELEMENT ptr arithmetic (no 128-row reshape): s[t, g]
    lands at (block*cb_total + kb*REP_K + rep)*512 + r32*16 + outer4*4 + c4, where block =
    out_row//128, r32 = out_row%32, outer4 = (out_row%128)//32, and the col-block splits g into
    rep = g//4, c4 = g%4. Byte-identical to the old reshape form at BLOCK_T=128 (grouped grid)
    but valid for any out_row vector, so the dense grid, the grouped-sorted grid, and the
    scatter (quantize-once) stores all share it. Masking is the caller\'s store policy: the
    grouped-sorted grid writes its padding rows too ("none" — quantized zeros the GEMM never
    reads), the dense grid masks whole tiles past the real row-blocks ("blocks"), scattered
    and row-major stores mask per lane ("rows")."""
    groups: tl.constexpr = BLOCK_K // SCALE_GROUP_K
    if SWIZZLED:
        cb_total = K // SCALE_GROUP_K // 4
        lg = tl.arange(0, groups)
        rep = lg // 4
        block = out_row // 128
        off = (
            (block[:, None] * cb_total + kb * (groups // 4) + rep[None, :]) * 512
            + (out_row % 32)[:, None] * 16
            + ((out_row % 128) // 32)[:, None] * 4
            + (lg % 4)[None, :]
        )
        if MASK == "rows":
            tl.store(SOut + off, s, mask=row_mask[:, None])
        elif MASK == "blocks":
            tl.store(SOut + off, s, mask=block[:, None] < tl.cdiv(T, 128))
        else:
            tl.store(SOut + off, s)
    else:
        sg = kb * groups + tl.arange(0, groups)
        tl.store(
            S + out_row.to(tl.int64)[:, None] * (K // SCALE_GROUP_K) + sg[None, :],
            s,
            mask=row_mask[:, None],
        )


def row_padded_empty(rows: int, cols: int, row_multiple: int, dtype: torch.dtype, device) -> torch.Tensor:
    """An empty ``(rows, cols)`` tensor whose storage is rounded up to ``row_multiple`` rows, so a
    descriptor box over the padded rows reads in bounds (the extra rows are never written)."""
    padded = triton.cdiv(rows, row_multiple) * row_multiple
    return torch.empty(padded * cols, device=device, dtype=dtype)[: rows * cols].view(rows, cols)


def _empty_act_scales(
    rows: int, groups: int, swizzled: bool, dtype: torch.dtype, device, row_tiles: int | None = None
) -> torch.Tensor:
    """An empty activation group-scale buffer: the ``(1, row_tiles, cdiv(groups, 4), 2, 256)`` SWIZZLE_32_4_4 tiles
    (``row_tiles`` ``None``: ``cdiv(rows, 128)``), or row-major ``(rows, groups)``."""
    if swizzled:
        tiles = triton.cdiv(rows, 128) if row_tiles is None else row_tiles
        return torch.empty(1, tiles, triton.cdiv(groups, 4), 2, 256, device=device, dtype=dtype)
    return torch.empty(rows, groups, device=device, dtype=dtype)


def maybe_act_quant(x, act_quant, offline):
    """Offline activation pre-quant: apply ``act_quant`` (a one-pass quant kernel, e.g. ``mxfp8_act_quant``) when
    ``offline``, else return ``x`` raw for the consuming GEMM to quantize inline. Inline saves a launch where the GEMM
    is weight-bandwidth-bound (M=1 attention decode: 0.66-0.85x offline), offline saves re-quantizing per N tile
    where it is compute-bound; the consumer's path tuner times both. Bit-exact either way. Returns ``(a, a_scale)``;
    the consumer kernel picks its arm off ``a``'s dtype at compile time (fp8 = pre-quantized, raw bf16/fp16 =
    quantize inline), so in the inline arm ``a_scale`` is a constexpr-dead placeholder."""
    if offline:
        return act_quant(x)
    return x, x
