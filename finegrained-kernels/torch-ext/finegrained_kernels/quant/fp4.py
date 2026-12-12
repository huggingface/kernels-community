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

"""E2M1 (FP4) values, shared by MXFP4 and NVFP4: packing on quant, decoding to bf16 / fp32 / E4M3."""

import triton
import triton.language as tl

from ..compat import is_blackwell
from ..ptx import e2m1x2_to_bf16x2, e2m1x2_to_e4m3x2, e2m1x8_scaled_to_bf16, f32x2_to_e2m1x2


# Hardware FP4 conversions exist on every Blackwell family, independently of TMEM MMA.
_E2M1_HW_CVT = tl.constexpr(is_blackwell())


@triton.jit
def _quant_e2m1_packed(v, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_K: tl.constexpr):
    """Pack signed, pre-scaled values on the E2M1 grid to ``(M, K//2)`` uint8 (first value
    of each pair in the low nibble). On Blackwell the hardware convert
    ``cvt.rn.satfinite.e2m1x2.f32`` (two f32 → one packed byte, first operand → HIGH nibble)
    does it in one instruction; elsewhere a ``>=``-threshold bucketize builds the code. The
    two agree except at exact E2M1 midpoints (0.25, 0.75, …), where the hardware rounds to
    nearest-even and the ALU form rounds half-up. Only the taken arm compiles."""
    if _E2M1_HW_CVT:
        lo, hi = tl.split(tl.reshape(v, (BLOCK_SIZE_M, BLOCK_SIZE_K // 2, 2)))
        packed = f32x2_to_e2m1x2(hi, lo)
        values = (packed & 0xFF).to(tl.uint8)
    else:
        av = tl.abs(v)
        code = (
            (av >= 0.25).to(tl.int32)
            + (av >= 0.75).to(tl.int32)
            + (av >= 1.25).to(tl.int32)
            + (av >= 1.75).to(tl.int32)
            + (av >= 2.5).to(tl.int32)
            + (av >= 3.5).to(tl.int32)
            + (av >= 5.0).to(tl.int32)
        ) | ((v < 0).to(tl.int32) << 3)
        lo, hi = tl.split(tl.reshape(code, (BLOCK_SIZE_M, BLOCK_SIZE_K // 2, 2)))
        values = (lo | (hi << 4)).to(tl.uint8)
    return values


@triton.jit
def _e2m1_code_to_e4m3_bits(code):
    """One E2M1 4-bit code -> the E4M3 byte holding the same value, in pure integer
    ops. Every E2M1 magnitude ``{0, .5, 1, 1.5, 2, 3, 4, 6}`` is exact in E4M3, and
    above the 0.5 subnormal the mapping is affine in the code: ``bits = (mag + 12) << 2``
    (exponent re-bias +6, mantissa bit lands at bit 2). No float math, no converts —
    callers bitcast the byte to ``float8e4nv``."""
    code = code.to(tl.int32)
    mag = code & 7
    bits = tl.where(mag == 0, 0, tl.where(mag == 1, 0x30, (mag + 12) << 2))
    return bits | ((code >> 3) << 7)


@triton.jit
def _e2m1_code_to_bf16_bits(code):
    """One E2M1 4-bit code -> the bf16 bit pattern (uint16) holding the same value, pure int ops.
    The 8 magnitudes ``{0,.5,1,1.5,2,3,4,6}`` are exact in bf16; above the 0.5 subnormal the mapping
    is affine in the code: ``bits = 0x3F80 + (mag - 2) * 0x40`` (each step doubles/1.5x's cleanly on
    the bf16 exponent/mantissa). Callers bitcast the uint16 to bf16 — no float convert, and no E4M3
    intermediate. bf16 is the exact intermediate for every activation dtype, not the final one: the
    caller widens the dequantized tile if the activation is wider."""
    code = code.to(tl.int32)
    mag = code & 7
    bits = tl.where(mag == 0, 0, tl.where(mag == 1, 0x3F00, 0x3F80 + (mag - 2) * 0x40))
    return bits | ((code >> 3) << 15)  # sign at bit 15


@triton.jit
def e2m1_to_bf16(b_packed):
    """Unpack packed MXFP4 (E2M1, two nibbles/byte along K) straight to bf16, doubling the K (row)
    dim: ``(R, C) uint8 -> (2R, C) bf16``. Direct (no E4M3 round-trip), and the low/high nibbles
    interleave along K with a SINGLE 3D axis-swap (``join`` -> ``[R, C, 2]`` -> swap last two ->
    reshape) instead of the three 2D transposes ``e2m1_to_e4m3`` needs — the weight-only unpack hot path
    (fp4 weight upcast in-loop, the caller widening to the activation dtype). K order low-nibble-first, matching
    ``e2m1_to_e4m3``: ``[byte0_lo, byte0_hi, byte1_lo, ...]``. On Blackwell the codes decode through
    the hardware CVT (``ptx.e2m1x2_to_bf16x2``, exact for the grid); elsewhere the integer
    bit-build. Only the taken arm compiles."""
    if _E2M1_HW_CVT:
        pair = e2m1x2_to_bf16x2(b_packed)
        lo = (pair & 0xFFFF).to(tl.uint16)
        hi = (pair >> 16).to(tl.uint16)
        paired = tl.trans(tl.join(lo, hi), 0, 2, 1)
        return tl.reshape(paired, (2 * b_packed.shape[0], b_packed.shape[1])).to(tl.bfloat16, bitcast=True)
    lo = _e2m1_code_to_bf16_bits(b_packed & 0xF)  # [R, C] int32 (bf16 bits)
    hi = _e2m1_code_to_bf16_bits(b_packed >> 4)  # [R, C]
    paired = tl.join(lo, hi)  # [R, C, 2]  (pair in last dim)
    paired = tl.trans(paired, 0, 2, 1)  # [R, 2, C]  (pair adjacent in row dim)
    out = tl.reshape(paired, (2 * b_packed.shape[0], b_packed.shape[1]))  # [2R, C]
    return out.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def e2m1_cols_to_bf16(packed):
    """Column-unpack packed E2M1 to bf16: ``(..., C) uint8 -> (..., 2C)``, low nibble first — the
    column-axis counterpart of the row-doubling ``e2m1_to_bf16``, for the swapped weight-only
    tile (output rows leading, K contiguous). Same sm_100 hardware decode; the pair lands in
    adjacent columns, so ``tl.interleave`` places it (no axis swap)."""
    if _E2M1_HW_CVT:
        pair = e2m1x2_to_bf16x2(packed)
        lo = (pair & 0xFFFF).to(tl.uint16)
        hi = (pair >> 16).to(tl.uint16)
        return tl.interleave(lo, hi).to(tl.bfloat16, bitcast=True)
    bits = tl.interleave(_e2m1_code_to_bf16_bits(packed & 0xF), _e2m1_code_to_bf16_bits(packed >> 4))
    return bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def e2m1_words_to_bf16(words, scale):
    """Packed E2M1 words ``(R, W)`` uint32 (8 values each, low nibble first) times their per-word bf16 ``scale``
    ``(R, W)`` as ``(R, 8 W)`` bf16, in value order: ``e2m1_cols_to_bf16`` then the scale multiply, without its
    per-byte unpacking or a scale broadcast (each word lies inside one scale group). sm_100
    (``ptx.e2m1x8_scaled_to_bf16``)."""
    o0, o1, o2, o3, o4, o5, o6, o7 = e2m1x8_scaled_to_bf16(words, scale)
    # [..., a, b, c] = value 4a + 2b + c: join puts its pair on a new last axis
    even = tl.join(tl.join(o0, o4), tl.join(o2, o6))
    odd = tl.join(tl.join(o1, o5), tl.join(o3, o7))
    vals = tl.join(even, odd)
    return vals.reshape(words.shape[0], words.shape[1] * 8).to(tl.bfloat16, bitcast=True)


@triton.jit
def e2m1_cols_to_f32(packed):
    """Column-unpack packed E2M1 straight to fp32, for the CUDA-core reduces: ``(..., C) uint8 ->
    (..., 2C)``. The narrow-float hop its siblings owe their MMA callers (bf16 for ``tl.dot``, E4M3
    for the scaled MMA) is pure work for a reduce that widens to fp32 anyway — measured 12.6 ->
    15.4us on the gpt-oss decode tile for the bf16 round trip alone. Bit-identical to going via
    either: every E2M1 value is exact in f16, bf16, E4M3 and fp32."""
    if _E2M1_HW_CVT:
        # bf16 is the top half of an fp32: placing each half of the bf16 pair high widens it with no convert
        pair = e2m1x2_to_bf16x2(packed)
        lo = (pair << 16).to(tl.float32, bitcast=True)
        hi = (pair & 0xFFFF0000).to(tl.float32, bitcast=True)
        return tl.interleave(lo, hi)
    bits = tl.interleave(_e2m1_code_to_bf16_bits(packed & 0xF), _e2m1_code_to_bf16_bits(packed >> 4))
    return bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)


@triton.jit
def e2m1_cols_to_e4m3(packed):
    """Column-unpack packed E2M1 (two nibbles per byte along the last dim, low nibble
    first) to E4M3: ``(..., C) uint8 -> (..., 2C)`` — the column-axis counterpart of the
    row-doubling ``e2m1_to_e4m3``; lossless (every E2M1 value is exact in E4M3). Blackwell
    decodes through the CVT unit (``ptx.e2m1x2_to_e4m3x2``), elsewhere the integer bit-build;
    either way the bytes are bitcast once. Only the taken arm compiles."""
    if _E2M1_HW_CVT:
        pair = e2m1x2_to_e4m3x2(packed)
        bits = tl.interleave(pair & 0xFF, pair >> 8)
    else:
        bits = tl.interleave(_e2m1_code_to_e4m3_bits(packed & 0xF), _e2m1_code_to_e4m3_bits(packed >> 4))
    return bits.to(tl.uint8).to(tl.float8e4nv, bitcast=True)


@triton.jit
def e2m1_to_f32(b_packed):
    """Row-doubling counterpart of ``e2m1_cols_to_f32``: ``(R, C) uint8 -> (2R, C)`` fp32, for the
    non-swapped CUDA-core reduce. Skips the E4M3 hop ``e2m1_to_e4m3`` owes its ``tl.dot`` callers;
    bit-identical, since every E2M1 value is exact in E4M3, bf16 and fp32."""
    if _E2M1_HW_CVT:
        pair = e2m1x2_to_bf16x2(b_packed)
        lo = (pair << 16).to(tl.float32, bitcast=True)
        hi = (pair & 0xFFFF0000).to(tl.float32, bitcast=True)
        return tl.trans(tl.interleave(tl.trans(lo), tl.trans(hi)))
    lo = _e2m1_code_to_bf16_bits(b_packed & 0xF)
    hi = _e2m1_code_to_bf16_bits(b_packed >> 4)
    unpacked = tl.trans(tl.interleave(tl.trans(lo), tl.trans(hi)))
    return unpacked.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)


@triton.jit
def e2m1_to_e4m3(b_packed):
    """Unpack packed MXFP4 (E2M1, two nibbles/byte along K) to E4M3, doubling the K
    (row) dim: ``(R, C) uint8 -> (2R, C) E4M3``. E2M1's 8 magnitudes are all exact in
    E4M3, so this is lossless — it lets the FP8 ``tl.dot`` path stand in for
    ``tl.dot_scaled`` at decode (avoiding its M->128 pad). K order is the low nibble
    first: ``[byte0_lo, byte0_hi, byte1_lo, ...]``. sm_100 decodes through the CVT unit
    (``ptx.e2m1x2_to_e4m3x2``); elsewhere the integer bit-build. Only the taken arm compiles."""
    if _E2M1_HW_CVT:
        pair = e2m1x2_to_e4m3x2(b_packed)
        lo, hi = pair & 0xFF, pair >> 8
    else:
        lo = _e2m1_code_to_e4m3_bits(b_packed & 0xF)
        hi = _e2m1_code_to_e4m3_bits(b_packed >> 4)
    # interleave along the K (row) dim via trans -> interleave-last-dim -> trans back
    unpacked = tl.trans(tl.interleave(tl.trans(lo), tl.trans(hi)))
    return unpacked.to(tl.uint8).to(tl.float8e4nv, bitcast=True)
