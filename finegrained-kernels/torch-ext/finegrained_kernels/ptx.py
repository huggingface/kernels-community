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

"""The kernels' inline PTX: one wrapper per instruction idiom, elementwise over packed 32-bit words, with no layout
of its own. Callers decide where a word comes from and how its lanes map to a tile; these only say what the
instructions compute. Every wrapper needs an NVIDIA target (callers guard on ``is_nvidia``)."""

import triton
import triton.language as tl


@triton.jit
def e4m3x4_to_f16x2(words):
    """Each word's four E4M3 bytes as two words of fp16 pairs (bytes ``(0, 1)`` and ``(2, 3)``), exact: every E4M3 value
    is an fp16 value."""
    return tl.inline_asm_elementwise(
        "{ .reg .b16 l, h; mov.b32 {l, h}, $2; cvt.rn.f16x2.e4m3x2 $0, l; cvt.rn.f16x2.e4m3x2 $1, h; }",
        "=r,=r,r",
        [words],
        dtype=(tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def f16x2_dot4_f32(x01, x23, y01, y23):
    """The sum of four products, ``x`` and ``y`` each two words of fp16 pairs, chained in order through sm_100's
    mixed-precision ``fma.rn.f32.f16``: fp16 operands into an fp32 accumulator, so no operand is widened first. A
    product of two fp16-exact E4M3 values is exact before the fp32 rounding."""
    return tl.inline_asm_elementwise(
        """{ .reg .f16 x0, x1, x2, x3, y0, y1, y2, y3;
        mov.b32 {x0, x1}, $1; mov.b32 {x2, x3}, $2; mov.b32 {y0, y1}, $3; mov.b32 {y2, y3}, $4;
        fma.rn.f32.f16 $0, x0, y0, 0f00000000;
        fma.rn.f32.f16 $0, x1, y1, $0;
        fma.rn.f32.f16 $0, x2, y2, $0;
        fma.rn.f32.f16 $0, x3, y3, $0; }""",
        "=r,r,r,r,r",
        [x01, x23, y01, y23],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def f32x2_to_e2m1x2(hi, lo):
    """Two f32 rounded to one packed E2M1 byte (``hi`` in the high nibble), nearest-even and saturating, in a uint16
    (PTX has no 8-bit operand)."""
    return tl.inline_asm_elementwise(
        "{ .reg .b8 t8; cvt.rn.satfinite.e2m1x2.f32 t8, $1, $2; cvt.u16.u8 $0, t8; }",
        "=h,f,f",
        [hi, lo],
        dtype=tl.uint16,
        is_pure=True,
        pack=1,
    )


@triton.jit
def e2m1x2_to_bf16x2(packed):
    """One packed E2M1 byte as its two bf16 values in a uint32, low half the low nibble, exact: one sm_100 convert per
    pair, with no fp16 -> bf16 widening after it."""
    return tl.inline_asm_elementwise(
        "{ .reg .b8 t; cvt.u8.u16 t, $1; cvt.rn.bf16x2.e2m1x2 $0, t; }",
        "=r,h",
        [packed.to(tl.uint16)],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def e2m1x8_to_f16x2(words):
    """Each word's eight E2M1 values (byte ``i`` holds values ``2i`` and ``2i + 1``, low nibble first) as four words of
    fp16 pairs, exact, one convert per byte."""
    return tl.inline_asm_elementwise(
        "{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, $4; cvt.rn.f16x2.e2m1x2 $0, b0; "
        "cvt.rn.f16x2.e2m1x2 $1, b1; cvt.rn.f16x2.e2m1x2 $2, b2; cvt.rn.f16x2.e2m1x2 $3, b3; }",
        "=r,=r,=r,=r,r",
        [words],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def e2m1x2_to_e4m3x2(packed):
    """One packed E2M1 byte as its two E4M3 values in a uint16, low byte the low nibble, through fp16; both hops are
    exact, two converts against the bit-build's ~8 integer ops per value."""
    return tl.inline_asm_elementwise(
        "{ .reg .b8 t; .reg .b32 f; cvt.u8.u16 t, $1; cvt.rn.f16x2.e2m1x2 f, t; cvt.rn.satfinite.e4m3x2.f16x2 $0, f; }",
        "=h,h",
        [packed.to(tl.uint16)],
        dtype=tl.uint16,
        is_pure=True,
        pack=1,
    )
