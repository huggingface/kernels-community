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

import triton
import triton.language as tl

from .quant import e2m1_cols_to_bf16, e2m1_cols_to_e4m3, e2m1_cols_to_f32, e2m1_to_bf16, e2m1_to_e4m3, e2m1_to_f32
from .loading.scales import block_fp8_scaled_act, block_fp8_weight_scale_cols, decode_group_scale
from .loading.tiles import load_weight_block_fp8, load_weight_plain
from .compat import is_nvidia
from .ptx import (
    e2m1x8_to_f16x2,
    e4m3x4_to_f16x2,
    f16x2_dot4_f32,
)


@triton.jit
def mx_dot_scaled(
    acc,
    a,
    a_scale,
    w,
    w_scale,
    SWAP_AB: tl.constexpr = False,
    BLOCK_SIZE_K: tl.constexpr = 0,
    SCALE_GROUP_K: tl.constexpr = 0,
):
    """MX 'dot_scaled' step: the tcgen05 scaled MMA folds the group scales into the tensor core;
    each operand's format is its tile's dtype (``uint8`` = packed E2M1, E4M3, or bf16 for the
    weight-only unscaled lhs). fp4 on BOTH operands lowers to the native ``kind::mxf4`` MMA (2x the
    fp8 rate; native iff the M operand is 128 — same gate as mxf8f6f4). Plain: ``a`` [BM, BK] x
    ``w`` [BK, BN] (the caller pre-shapes ``w``/``w_scale``, e.g. ``tl.trans(gu)``). ``SWAP_AB``
    (decode): the weight ``w`` [BN, BK] is the lhs (output rows in M) and the single [BK] token is
    padded to the N=16 rhs (col 0 real — 16 is Triton's tcgen05-selection gate, N=8 drops to the
    bf16-upcast fallback, bare-1 was 1.83x); ``acc`` is the persistent ``[BN, MMA_N_ATOM]``
    accumulator the caller takes column 0 of (never a fresh per-step init, which trips the sm_100
    accumulator-init pass). A packed ``a`` stays packed (the E4M3-scaled mxf4nvf4 kind is fp4 x fp4
    only) and the token's group scale broadcasts to the rhs columns."""
    a_fmt: tl.constexpr = "e2m1" if a.dtype == tl.uint8 else ("e4m3" if a.dtype == tl.float8e4nv else "bf16")
    w_fmt: tl.constexpr = "e2m1" if w.dtype == tl.uint8 else "e4m3"
    if SWAP_AB:
        rhs = swap_pad_rhs(a, BLOCK_SIZE_K // 2 if a.dtype == tl.uint8 else BLOCK_SIZE_K)
        if a_scale.dtype == tl.uint8:  # UE8M0 broadcast via the zero-add idiom
            asc = tl.trans(a_scale[:, None] + tl.zeros((BLOCK_SIZE_K // SCALE_GROUP_K, MMA_N_ATOM), tl.uint8))
        else:  # E4M3 (NVFP4) — no fp8 arithmetic; materialize the broadcast directly
            asc = tl.trans(tl.broadcast_to(a_scale[:, None], (BLOCK_SIZE_K // SCALE_GROUP_K, MMA_N_ATOM)))
        acc = tl.dot_scaled(w, w_scale, w_fmt, rhs, asc, a_fmt, acc)
    else:
        acc = tl.dot_scaled(a, a_scale, a_fmt, w, w_scale, w_fmt, acc)
    return acc


@triton.jit
def mx_dot_scaled_tokens(acc, a, a_scale, w, w_scale):
    """Swapped scaled MMA over a token tile: the weight ``w`` ``[ROWS, BK]`` (``ROWS`` = 128, the native microscaled
    M operand) is the lhs and the ``[BM, BK]`` token tile the transposed rhs, so a batch with a few rows per expert
    fills N=BM instead of padding the tokens to a 128-row M (DeepSeek-V4 W4A8 at T=64: ~1.5 rows per expert). The
    scales keep their ``[rows, K // group]`` shape on either side. ``acc`` is ``[ROWS, BM]``."""
    a_fmt: tl.constexpr = "e2m1" if a.dtype == tl.uint8 else "e4m3"
    w_fmt: tl.constexpr = "e2m1" if w.dtype == tl.uint8 else "e4m3"
    if w_scale.dtype == tl.float8e4nv:
        # NVFP4: the activation scales arrive as their E4M3 bytes. Type them like the weight's, or a warp-specialized
        # loop copies the bytes to tensor memory as-is and issues the MMA without its 4X scale vector: an illegal
        # instruction (GLM-5 NVFP4 T=64, swapped BM16, Triton 3.9)
        a_scale = a_scale.to(tl.float8e4nv, bitcast=True)
    return tl.dot_scaled(w, w_scale, w_fmt, tl.trans(a), a_scale, a_fmt, acc)


@triton.jit
def mx_dot_rescale(
    acc,
    a,
    a_scale,
    w,
    w_scale,
    SWAP_AB: tl.constexpr = False,
    BLOCK_SIZE_K: tl.constexpr = 0,
):
    """MX 'dot' step. If the tile spans one scale group, run an fp8 ``tl.dot`` on E4M3-decoded
    operands and rescale the product. If it spans several (NVFP4, group 16), dequantize each
    group to bf16 (exact: E2M1 x E4M3 needs <= 6 significant bits) before a bf16 ``tl.dot``. Plain: ``a``
    [BM, BK] x ``w`` [BK, BN] with the weight's per-column scale transposed onto the product (the
    batched gate_up kernel passes the INTERLEAVED gate|up 2*BN tile — per-column independence keeps
    that bit-exact). ``SWAP_AB`` (decode): the weight ``w`` [ROWS, BK] is the lhs (E2M1 column-unpacked,
    K order low nibble first) and the [BK] token padded to the N=16 atom is the rhs — the
    well-shaped fp8 MMA at M=1 (M quantizes to 64/128, N only to 8, so weight rows fill the big
    atom); the weight's per-output-row scale broadcasts down the acc columns and the token's single
    group scale is a scalar; ``acc`` is the persistent ``[ROWS, MMA_N_ATOM]`` accumulator."""
    a_s = decode_group_scale(a_scale)
    w_s = decode_group_scale(w_scale)
    NG: tl.constexpr = w_scale.shape[1]
    if NG > 1:
        GK: tl.constexpr = BLOCK_SIZE_K // NG
        af = e2m1_cols_to_f32(a) if a.dtype == tl.uint8 else a.to(tl.float32)
        if SWAP_AB:
            wf = e2m1_cols_to_f32(w) if w.dtype == tl.uint8 else w.to(tl.float32)
            wd = (wf.reshape(w.shape[0], NG, GK) * w_s[:, :, None]).reshape(w.shape[0], BLOCK_SIZE_K).to(tl.bfloat16)
            ad = (af.reshape(NG, GK) * a_s[:, None]).reshape(BLOCK_SIZE_K).to(tl.bfloat16)
            acc = tl.dot(wd, swap_pad_rhs(ad, BLOCK_SIZE_K), acc)
        else:
            wf = e2m1_to_f32(w) if w.dtype == tl.uint8 else w.to(tl.float32)
            wd = (
                (wf.reshape(NG, GK, w.shape[1]) * tl.trans(w_s)[:, None, :])
                .reshape(BLOCK_SIZE_K, w.shape[1])
                .to(tl.bfloat16)
            )
            ad = (af.reshape(af.shape[0], NG, GK) * a_s[:, :, None]).reshape(af.shape[0], BLOCK_SIZE_K).to(tl.bfloat16)
            acc = tl.dot(ad, wd, acc)
    else:
        aq = e2m1_cols_to_e4m3(a) if a.dtype == tl.uint8 else a
        if SWAP_AB:
            wq = e2m1_cols_to_e4m3(w) if w.dtype == tl.uint8 else w
            acc = tl.fma(tl.dot(wq, swap_pad_rhs(aq, BLOCK_SIZE_K)) * w_s, a_s, acc)
        else:
            wq = e2m1_to_e4m3(w) if w.dtype == tl.uint8 else w
            acc = tl.fma(tl.dot(aq, wq) * a_s, tl.trans(w_s), acc)
    return acc


@triton.jit
def mx_weight_upcast(
    w,
    w_scale,
    BLOCK_SIZE_K: tl.constexpr,
    N: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    OUT_DTYPE: tl.constexpr = tl.bfloat16,
    ROWS_MAJOR: tl.constexpr = False,
):
    """Upcast one MXFP4/MXFP8 weight K-tile ``[BK, N]`` to ``OUT_DTYPE`` for the weight-only path: unpack
    E2M1 -> bf16 directly (fp8 passes through a cast) and apply each ``SCALE_GROUP_K``-row K-group's
    UE8M0 group scale. ``w_scale`` is ``[N, BK // SCALE_GROUP_K]`` (per-N-row, per-group), broadcast over each group's
    K values. ``ROWS_MAJOR`` takes ``w`` output-rows-major and returns the ``[N, BK]`` swapped MMA lhs; the default
    returns ``[BK, N]``. Unlike the ``dot`` arm (BK == group, scale
    folded onto the [M,N] product) this dequantizes IN the tile, so BK spans any number of groups — a
    full-BK bf16 ``tl.dot`` (the matmul_ogs format: fp4 weight, bf16 acts).

    The scale is applied as a plain bf16 multiply, NOT a hand-rolled exponent-add: the UE8M0 scale is
    a power of two so a ``bf16 * 2^k`` is already an exact exponent shift (a cheap FMA), and folding it
    into the bits as an int add + zero-mask ``tl.where`` measured ~13% SLOWER (gate_up 4.68->5.29ms) —
    the mask + uint16<->int32 bitcast chain costs more than the multiply it replaces."""
    ng: tl.constexpr = BLOCK_SIZE_K // SCALE_GROUP_K
    if ROWS_MAJOR:
        wq = e2m1_cols_to_bf16(w) if w.dtype == tl.uint8 else w.to(tl.bfloat16)
        ws = decode_group_scale(w_scale).to(tl.bfloat16)[:, :, None]
        out = (wq.reshape(N, ng, SCALE_GROUP_K) * ws).reshape(N, BLOCK_SIZE_K)
    else:
        wq = e2m1_to_bf16(w) if w.dtype == tl.uint8 else w.to(tl.bfloat16)
        ws = tl.trans(decode_group_scale(w_scale)).to(tl.bfloat16)[:, None, :]
        out = (wq.reshape(ng, SCALE_GROUP_K, N) * ws).reshape(BLOCK_SIZE_K, N)
    # Decode and group scaling round in bf16 before the activation-dtype cast, in either orientation.
    return out.to(OUT_DTYPE)


@triton.jit
def mx_weight_only_compute(
    acc,
    a,
    w,
    w_scale,
    COMPUTE_MODE: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    N_WIDTH: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    SWAP_AB: tl.constexpr = False,
):
    """Weight-only MMA step with raw activations and MXFP4/MXFP8 weights.

    ``dot_scaled`` delegates weight upcasting and group scaling to Triton; an unscaled
    BF16 activation does not imply native block-scaled MMA. ``dot`` explicitly upcasts
    the weight tile before ``tl.dot``; the tuner chooses between these lowerings.
    ``SWAP_AB`` puts weight rows on the MMA lhs; scalar decode instead reduces
    each weight row against one token. Callers restore output orientation after the K loop.
    """
    if SWAP_AB and COMPUTE_MODE == "scalar":
        acc = mx_weight_only_scalar_swapped(
            acc,
            tl.reshape(a, (BLOCK_SIZE_K,)),
            w,
            w_scale,
            N_WIDTH,
            BLOCK_SIZE_K,
            SCALE_GROUP_K,
        )
    elif COMPUTE_MODE == "dot_scaled":
        acc = mx_dot_scaled(acc, a, None, w, w_scale)
    elif SWAP_AB:
        lhs = mx_weight_upcast(w, w_scale, BLOCK_SIZE_K, N_WIDTH, SCALE_GROUP_K, a.dtype, ROWS_MAJOR=True)
        acc = tl.dot(lhs, tl.trans(a), acc)
    else:
        acc = acc + tl.dot(a, mx_weight_upcast(w, w_scale, BLOCK_SIZE_K, N_WIDTH, SCALE_GROUP_K, a.dtype))
    return acc


@triton.jit
def mx_weight_only_scalar_swapped(
    acc,
    a,
    w,
    w_scale,
    ROWS_W: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
):
    """Swapped weight-only reduce: CUDA-core FMA GEVM against RAW bf16 activations (no act
    scale — the weight-only counterpart of ``mx_scalar_reduce_swapped``). Weight
    ``w`` is output-rows-major ``[ROWS_W, BK]``, ``a`` the ``[BK]`` token; the UE8M0 group
    scale factors out of the inner sum, so it costs one multiply per group instead of per
    element. Returns ``acc + [1, ROWS_W]``.

    This is the decode structure for W4A16: with no MMA there is no M->16 pad to waste, and
    the loop runs at the dequantized weight stream's own rate (gpt-oss gate_up 32.0 -> 13.7us,
    down 19.8 -> 9.1us, against a 12.3us/6us dequant-inclusive load floor)."""
    NG: tl.constexpr = BLOCK_SIZE_K // SCALE_GROUP_K
    wq = e2m1_cols_to_f32(w) if w.dtype == tl.uint8 else w.to(tl.float32)  # [ROWS_W, BK]
    prod = wq * a.to(tl.float32)[None, :]
    grp = tl.sum(tl.reshape(prod, (ROWS_W, NG, SCALE_GROUP_K)), axis=2)  # [ROWS_W, NG]
    return acc + tl.reshape(tl.sum(grp * decode_group_scale(w_scale), axis=1), (1, ROWS_W))


# ptx.py's inline asm needs an NVIDIA target; elsewhere plain Triton
_PTX = tl.constexpr(is_nvidia())
# Keep architecture-specific integer fast paths on the measured sm_10x target.


@triton.jit
def bytes_to_words(x):
    """A ``[R, C]`` tile of a byte dtype as ``[R, C // 4]`` uint32 words, four consecutive values a word, the first in
    the low byte."""
    R: tl.constexpr = x.shape[0]
    C: tl.constexpr = x.shape[1]
    b = x.to(tl.uint8, bitcast=True).to(tl.uint32).reshape(R, C // 4, 4)
    return tl.sum(b << (tl.arange(0, 4) * 8)[None, None, :], axis=2)


@triton.jit
def e4m3_word_products(a_words, w_words):
    """The CUDA-core dot of E4M3 rows held four K values a word: ``[BM, C]`` activation words against ``[R, C]``
    weight words gives ``[BM, R, C]`` fp32, each word pair's four products summed (``f16x2_dot4_f32``). Both sides
    widen to exact fp16 pairs once, before the broadcast, so the inner loop is one fused multiply-add per value
    instead of a convert to fp32 and a multiply."""
    BM: tl.constexpr = a_words.shape[0]
    R: tl.constexpr = w_words.shape[0]
    C: tl.constexpr = w_words.shape[1]
    a01, a23 = e4m3x4_to_f16x2(a_words.reshape(BM, 1, C))
    w01, w23 = e4m3x4_to_f16x2(w_words.reshape(1, R, C))
    shape: tl.constexpr = (BM, R, C)
    return f16x2_dot4_f32(
        tl.broadcast_to(a01, shape),
        tl.broadcast_to(a23, shape),
        tl.broadcast_to(w01, shape),
        tl.broadcast_to(w23, shape),
    )


@triton.jit
def e2m1_e4m3_word_products(a_words, w_words):
    """``e4m3_word_products`` for E2M1 weights, eight K values a weight word: ``[BM, 2C]`` E4M3 activation words
    against ``[R, C]`` E2M1 weight words gives ``[BM, R, C]`` fp32, each weight word's eight products summed. Every
    E2M1 and E4M3 value is exact in fp16, so the products are too."""
    BM: tl.constexpr = a_words.shape[0]
    R: tl.constexpr = w_words.shape[0]
    C: tl.constexpr = w_words.shape[1]
    a_lo, a_hi = tl.split(a_words.reshape(BM, 1, C, 2))  # K 0-3 and 4-7 of each weight word
    a01, a23 = e4m3x4_to_f16x2(a_lo)
    a45, a67 = e4m3x4_to_f16x2(a_hi)
    w01, w23, w45, w67 = e2m1x8_to_f16x2(w_words.reshape(1, R, C))
    shape: tl.constexpr = (BM, R, C)
    low = f16x2_dot4_f32(
        tl.broadcast_to(a01, shape),
        tl.broadcast_to(a23, shape),
        tl.broadcast_to(w01, shape),
        tl.broadcast_to(w23, shape),
    )
    high = f16x2_dot4_f32(
        tl.broadcast_to(a45, shape),
        tl.broadcast_to(a67, shape),
        tl.broadcast_to(w45, shape),
        tl.broadcast_to(w67, shape),
    )
    return low + high


@triton.jit
def word_group_dot(a, w, GROUPS: tl.constexpr):
    """CUDA-core dot of one E4M3 token row ``a`` (``BK`` values) against weight rows ``w`` ``[R, BK // VPB]`` (E4M3,
    or E2M1 two to a byte), as ``[R, GROUPS]`` fp32 sums over equal K spans (the scale groups), reduced a word at a
    time (``e4m3_word_products``, ``e2m1_e4m3_word_products``); off NVIDIA, value by value in fp32."""
    R: tl.constexpr = w.shape[0]
    BK: tl.constexpr = a.numel
    if _PTX:
        a_words = bytes_to_words(tl.reshape(a, (1, BK)))
        w_words = bytes_to_words(w)
        if w.dtype == tl.uint8:
            products = e2m1_e4m3_word_products(a_words, w_words)
        else:
            products = e4m3_word_products(a_words, w_words)
        products = tl.reshape(products, (R, w_words.shape[1]))
    else:
        wf = e2m1_cols_to_f32(w) if w.dtype == tl.uint8 else w.to(tl.float32)
        products = tl.reshape(a, (1, BK)).to(tl.float32) * wf
    return tl.sum(tl.reshape(products, (R, GROUPS, products.shape[1] // GROUPS)), axis=2)


@triton.jit
def mx_scalar_reduce(
    acc,
    a,
    a_scale,
    w,
    w_scale,
    ROWS_W: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    SWAP_AB: tl.constexpr = False,
):
    """MX 'scalar' step: CUDA-core FMA GEMV, unpacking MXFP4 to fp32 and dequantizing activation +
    weight by their group scales, reducing over K into ``acc``. No tensor core (so no M->16 MMA
    pad) — wins the memory-bound decode GEMV (M=1). The gate_up kernels pass the INTERLEAVED
    gate|up tile (gate even, up odd; ROWS_W = 2*BN). The UE8M0 scale is constant within each
    ``SCALE_GROUP_K`` group, so it
    factors out of the inner sum: reduce the raw products per group, then apply ONE combined
    (act x weight) scale per group — ``SCALE_GROUP_K``x fewer scale-muls (~18% faster, bit-identical
    to the expanded form). Plain: ``a`` [BM, BK] against ``w`` [BK, ROWS_W]. ``SWAP_AB`` (decode):
    ``w`` output-rows-major [ROWS_W, BK] against the [BK] token, MXFP4 unpacked along columns (K),
    no transposes. Both return ``acc + [1, ROWS_W]``. E4M3 activations against E4M3 or E2M1 weights (MXFP8 W8A8,
    MXFP4 W4A8) reduce a word at a time (``e4m3_word_products``, ``e2m1_e4m3_word_products``) in either orientation."""
    NG: tl.constexpr = BLOCK_SIZE_K // SCALE_GROUP_K
    if a.dtype == tl.float8e4nv:
        grp = word_group_dot(a, w if SWAP_AB else tl.trans(w), NG)
        scale = tl.reshape(decode_group_scale(a_scale), (1, NG)) * tl.reshape(decode_group_scale(w_scale), (ROWS_W, NG))
        acc = acc + tl.reshape(tl.sum(grp * scale, axis=1), (1, ROWS_W))
    elif SWAP_AB:
        aq = e2m1_cols_to_f32(a) if a.dtype == tl.uint8 else a.to(tl.float32)
        wq = e2m1_cols_to_f32(w) if w.dtype == tl.uint8 else w.to(tl.float32)  # [ROWS_W, BK]
        grp = tl.sum(tl.reshape(aq[None, :] * wq, (ROWS_W, NG, SCALE_GROUP_K)), axis=2)
        scale = decode_group_scale(a_scale)[None, :] * decode_group_scale(w_scale)  # [ROWS_W, NG]
        acc = acc + tl.reshape(tl.sum(grp * scale, axis=1), (1, ROWS_W))
    else:
        aq = e2m1_cols_to_f32(a) if a.dtype == tl.uint8 else a.to(tl.float32)
        wq = e2m1_to_f32(w) if w.dtype == tl.uint8 else w.to(tl.float32)  # [BK, ROWS_W]
        grp = tl.sum(tl.reshape(tl.trans(aq) * wq, (NG, SCALE_GROUP_K, ROWS_W)), axis=1)
        scale = tl.trans(decode_group_scale(a_scale)) * tl.trans(decode_group_scale(w_scale))
        acc = acc + tl.sum(grp * scale, axis=0)[None, :]
    return acc


@triton.jit
def mx_compute(
    acc,
    a,
    a_scale,
    w,
    w_scale,
    COMPUTE_MODE: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    SWAP_AB: tl.constexpr = False,
):
    """Single-projection MMA step, dispatched on ``COMPUTE_MODE`` (scaled-MMA on the raw weight,
    fp8 ``tl.dot`` + per-group rescale, or the scalar reduce); ``SWAP_AB`` selects each leaf's
    decode form — weight output rows in the MMA M dim, the single token flattened to the [BK] rhs
    (a packed-E2M1 token flattens to its BYTE length; dot_scaled consumes it packed, dot/scalar
    column-unpack it losslessly). The acc shapes diverge across modes and orientations, but only
    the taken constexpr branch compiles, so the single return never has to unify them.
    ``BLOCK_SIZE_N`` is the weight tile's row count — the gate_up kernels pass ``2*BN`` with the
    INTERLEAVED gate|up tile (gate on even rows, up on odd; split back via ``split_gate_up``): one load and one MMA
    for both
    projections keeps the native microscaled-MMA M=128 operand at BN=64, doubling the CTAs on the
    parallelism-starved decode grid (dsv4 gate_up 1.34x, bit-exact)."""
    if SWAP_AB:
        if a.dtype == tl.uint8:
            a1 = tl.reshape(a, (BLOCK_SIZE_K // 2,))
        else:
            a1 = tl.reshape(a, (BLOCK_SIZE_K,))
        as1 = tl.reshape(a_scale, (BLOCK_SIZE_K // SCALE_GROUP_K,))
    else:
        a1 = a
        as1 = a_scale
    if COMPUTE_MODE == "dot_scaled":
        acc = mx_dot_scaled(acc, a1, as1, w, w_scale, SWAP_AB, BLOCK_SIZE_K, SCALE_GROUP_K)
    elif COMPUTE_MODE == "dot":
        acc = mx_dot_rescale(acc, a1, as1, w, w_scale, SWAP_AB, BLOCK_SIZE_K)
    else:  # scalar
        acc = mx_scalar_reduce(acc, a1, as1, w, w_scale, BLOCK_SIZE_N, BLOCK_SIZE_K, SCALE_GROUP_K, SWAP_AB)
    return acc


# ── swap-AB decode compute: M=1 batched GEMV with output rows in the MMA M dim ───────
#
# The batched (decode) kernels are structurally M=1, where the sm_100 scaled MMA pads M→128.
# Putting the WEIGHT's output rows in M (fully used) and the single token in N cuts that pad to
# the N-atom (16) — a ~1.5× decode win for fp4 (dot_scaled), neutral-to-worse for fp8 (scalar
# stays memory-bound and wins, so the tuner keeps it). Weight is loaded output-rows-major
# ``[BN, BK]`` for every mode, so the kernel does ONE load; each helper returns ``[1, BN]``.


# The sm_100 MMA's minimum N tile (16). In the swap path the single decode token sits in the MMA's
# N dim, so it must be padded up to this width (col 0 = the token, cols 1..15 = zero). It is NOT a
# block size — BLOCK_SIZE_M stays 1 under swap; this is the token's *padded N extent*, fixed by the
# hardware. The plain int is the source of truth: host-side consumers (the autotune pruners, which
# filter configs in ordinary Python) compare against it directly, while kernels read the
# tl.constexpr view derived from it — the only module-global form a @triton.jit fn can read.
MMA_N_ATOM_WIDTH = 16
MMA_N_ATOM = tl.constexpr(MMA_N_ATOM_WIDTH)


@triton.jit
def swap_pad_rhs(a, BLOCK_SIZE_K: tl.constexpr):
    """Pad the ``[BLOCK_SIZE_K]`` M=1 token to the ``[BLOCK_SIZE_K, MMA_N_ATOM]`` swap-AB MMA rhs —
    only column 0 is the real token (16 is measured, not a hardware floor — see acc_init). Used
    by the M=1 batched / fused-MoE fp8 ``tl.dot`` swap paths (weight output rows in the MMA M dim);
    the caller takes column 0 of the ``[BN, MMA_N_ATOM]`` result after the K-loop."""
    return tl.where(
        tl.arange(0, MMA_N_ATOM)[None, :] == 0,
        a[:, None],
        tl.zeros((BLOCK_SIZE_K, MMA_N_ATOM), a.dtype),
    )


@triton.jit
def plain_dot(
    acc, a, b, SWAP_AB: tl.constexpr = False, K_SLICES: tl.constexpr = 1, OUT_DTYPE: tl.constexpr = tl.float32
):
    """Plain GEMM step with a logical [M, N] accumulator in either operand orientation.

    Swapping uses row-major weights [N, K] as the MMA lhs and transposes the
    [M, K] activations, avoiding the padded token columns of single-token helpers.
    ``K_SLICES`` > 1 splits the K tile across warps: one batched dot over ``[S, M, BK / S]`` and
    ``[S, BK / S, N]`` into the ``[S, M, N]`` accumulator ``acc_init`` gives it, summed once by ``k_slices_sum``.
    """
    if K_SLICES > 1:
        M: tl.constexpr = a.shape[0]
        N: tl.constexpr = b.shape[1]
        KS: tl.constexpr = a.shape[1] // K_SLICES
        a3 = tl.permute(tl.reshape(a, (M, K_SLICES, KS)), (1, 0, 2))
        out = tl.dot(a3, tl.reshape(b, (K_SLICES, KS, N)), acc, out_dtype=OUT_DTYPE)
    elif SWAP_AB:
        out = tl.trans(tl.dot(b, tl.trans(a), tl.trans(acc), out_dtype=OUT_DTYPE))
    else:
        out = tl.dot(a, b, acc, out_dtype=OUT_DTYPE)
    return out


@triton.jit
def block_fp8_weight_only_dot(
    acc,
    a,
    b_ptrs,
    b_descriptor,
    bs_ptr,
    row0,
    n_off,
    k_off,
    expert_id,
    offs_n,
    offs_k,
    stride_bs_e,
    stride_bs_n,
    stride_bs_k,
    GATE: tl.constexpr,
    GROUPED: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr,
    SWAP_AB: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GATE_SCALES: tl.constexpr,
    SCALE_MODE: tl.constexpr,
    B_DESCRIPTOR_IS_2D: tl.constexpr = False,
    K_SLICES: tl.constexpr = 1,
):
    """One K step of an FP8 W8A16 GEMM. ``SCALE_MODE`` places the coarse block scale: ``"tile"`` rescales every
    weight value before the dot; ``"acc"`` scales the step's ``[M, N]`` partial (one block spans the step);
    ``"post"`` leaves it to the caller, applied once to the accumulator (one block spans K). The latter two keep
    the in-loop decode a plain FP8 cast and multiply ``M x N`` values instead of ``K x N``. ``"act"`` scales the
    ``[M, BK]`` activation tile per K group instead, at any BK, where the N tile sits in one scale block."""
    if SCALE_MODE == "tile":
        w = load_weight_block_fp8(
            b_ptrs,
            b_descriptor,
            bs_ptr,
            row0,
            n_off,
            k_off,
            expert_id,
            offs_n,
            offs_k,
            stride_bs_e,
            stride_bs_n,
            stride_bs_k,
            GATE,
            GROUPED,
            B_MEMORY_MODE,
            SWAP_AB,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            BLOCK_N,
            BLOCK_K,
            GATE_SCALES,
            a.dtype,
            B_DESCRIPTOR_IS_2D=B_DESCRIPTOR_IS_2D,
        )
        return plain_dot(acc, a, w, SWAP_AB, K_SLICES)
    w, _w = load_weight_plain(
        b_ptrs,
        b_descriptor,
        row0,
        n_off,
        k_off,
        GATE,
        GROUPED,
        B_MEMORY_MODE,
        SWAP_AB,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        B_DESCRIPTOR_IS_2D=B_DESCRIPTOR_IS_2D,
    )
    w = w.to(a.dtype)
    if SCALE_MODE == "act":
        a = block_fp8_scaled_act(
            a,
            bs_ptr,
            expert_id,
            offs_n,
            k_off,
            stride_bs_e,
            stride_bs_n,
            stride_bs_k,
            BLOCK_N,
            BLOCK_K,
        )
    if SCALE_MODE == "acc":
        w_s = block_fp8_weight_scale_cols(
            bs_ptr,
            expert_id,
            offs_n,
            k_off,
            stride_bs_e,
            stride_bs_n,
            stride_bs_k,
            BLOCK_N,
            BLOCK_K,
            GATE_SCALES,
        )
        return acc + plain_dot(tl.zeros_like(acc), a, w, SWAP_AB, K_SLICES) * w_s
    return plain_dot(acc, a, w, SWAP_AB, K_SLICES)


@triton.jit
def k_slices_sum(acc, K_SLICES: tl.constexpr = 1):
    """The ``[M, N]`` accumulator of an in-CTA K split (``plain_dot``): its K slices summed, through shared memory
    across the warps that own them; the plain accumulator passes through."""
    if K_SLICES > 1:
        acc = tl.sum(acc, axis=0)
    return acc


@triton.jit
def fp8_dot(a, b, SWAP_AB: tl.constexpr, BLOCK_SIZE_K: tl.constexpr):
    """Swap-aware plain ``tl.dot`` for the fp8 (block/tensor-dynamic) paths — no scaling; the caller
    applies its own per-block/per-tensor scales. Swap: weight ``b`` ``[N, BK]`` × the single token
    padded to the N=16 atom → ``[N, MMA_N_ATOM]`` (col 0 real). No-swap: token ``a`` ``[M, BK]`` ×
    weight ``b`` ``[BK, N]`` → ``[M, N]``. ``BLOCK_SIZE_K`` is the contraction tile (the down
    projection passes its intermediate tile). Single return: only the taken branch compiles."""
    if SWAP_AB:
        out = tl.dot(b, swap_pad_rhs(tl.reshape(a, (BLOCK_SIZE_K,)), BLOCK_SIZE_K))
    else:
        out = tl.dot(a, b)
    return out


@triton.jit
def block_dynamic_dot(
    acc,
    a,
    a_s,
    b,
    b_s,
    block_k: tl.constexpr,
    SWAP_AB: tl.constexpr,
    USE_DOT_SCALED: tl.constexpr,
    FAKE_BATCH: tl.constexpr = False,
    B_SCALE_UNIFORM: tl.constexpr = False,
    B_SCALE_GROUPS: tl.constexpr = 1,
):
    """Accumulate one block-dynamic (1x128/128x128) fp8 K-tile into ``acc``, oriented by
    ``SWAP_AB``. ``USE_DOT_SCALED`` (UE8M0 scales on a native-M tile): fold the group scales
    into the tcgen05 MMA — the tile's single 128-group scale broadcasts in-register to the
    ``block_k // 32`` group-32 columns ``dot_scaled`` consumes, identical to a 128-group
    rescale but with no 4x scale memory and no software multiply. Else: plain fp8 ``tl.dot``
    + per-group software rescale (``decode_group_scale`` is a no-op on fp32 scales, decodes
    UE8M0). ``FAKE_BATCH`` (single-token decode): ``fp8_dot`` pads the lone token to the MMA N
    atom and both scales broadcast down the weight-row (M) dim. Single-exit if/else so only the
    taken arm type-checks (a trailing fall-through arm would be checked even when an earlier
    branch is taken). ``B_SCALE_UNIFORM`` (the weight tile inside one scale block, every ``b_s`` equal):
    the software rescale folds the weight scale into the per-row activation scale, one FMA per
    partial value instead of two multiplies — the rescale, not the fp8 MMA, bounds the K loop on
    tcgen05. ``B_SCALE_GROUPS`` > 1: the tile spans that many contiguous scale blocks, folded the
    same way per block (DeepSeek-V3 qkv N=21504 K=7168 M=8192 on B200: 2025 -> 1247 us at BN=256;
    folding the gate|up stack's column-interleaved scales measured no gain)."""
    if USE_DOT_SCALED:
        reps: tl.constexpr = block_k // 32
        a_sg = a_s[:, None].broadcast_to(a_s.shape[0], reps)
        b_sg = b_s[:, None].broadcast_to(b_s.shape[0], reps)
        if SWAP_AB:
            acc = tl.dot_scaled(b, b_sg, "e4m3", a, a_sg, "e4m3", acc)
        else:
            acc = tl.dot_scaled(a, a_sg, "e4m3", b, b_sg, "e4m3", acc)
    else:
        # plain fp8 tl.dot + per-group decoded scales, oriented by SWAP_AB (weight rows in the MMA
        # M dim under swap). decode_group_scale: fp32 passthrough, UE8M0 -> 2^(e-127).
        a_sd = decode_group_scale(a_s)
        b_sd = decode_group_scale(b_s)
        if FAKE_BATCH:
            d = fp8_dot(a, b, SWAP_AB, block_k)
            if SWAP_AB:  # [BN, N-atom]: weight-row scale down the M=BN dim, act scalar broadcasts
                acc = tl.fma(d * a_sd[:, None], b_sd[:, None], acc)
            else:  # no-swap [BM, BN] GEVM: act scale down M, weight-N scale across N (upstream form)
                acc = tl.fma(d * a_sd[:, None], b_sd[None, :], acc)
        elif B_SCALE_UNIFORM and SWAP_AB:
            acc = acc + tl.dot(b, a) * (a_sd * tl.max(b_sd, 0))[None, :]
        elif B_SCALE_UNIFORM:
            acc = acc + tl.dot(a, b) * (a_sd * tl.max(b_sd, 0))[:, None]
        elif B_SCALE_GROUPS > 1 and not SWAP_AB:
            # the tile spans B_SCALE_GROUPS contiguous scale blocks -> [BM, G, BN / G] with one per-row factor each
            BM: tl.constexpr = a.shape[0]
            BN: tl.constexpr = b.shape[1]
            G: tl.constexpr = B_SCALE_GROUPS
            bg = tl.max(b_sd.reshape(G, BN // G), 1)
            s = a_sd[:, None] * bg[None, :]
            acc = acc + (tl.dot(a, b).reshape(BM, G, BN // G) * s[:, :, None]).reshape(BM, BN)
        elif SWAP_AB:
            acc = tl.fma(tl.dot(b, a) * b_sd[:, None], a_sd[None, :], acc)
        else:
            acc = tl.fma(tl.dot(a, b) * a_sd[:, None], b_sd[None, :], acc)
    return acc


@triton.jit
def static_dot(acc, a, b, b_s, SWAP_AB: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, FAKE_BATCH: tl.constexpr):
    """static format K-step: plain (swap-aware) fp8 dot + per-K-block weight rescale. FAKE_BATCH
    (single-token decode) routes the rescale down the weight-row (M) dim; else it broadcasts across
    the N columns. The per-tensor activation scale is applied post-loop."""
    b_sd = decode_group_scale(b_s)
    d = fp8_dot(a, b, SWAP_AB, BLOCK_SIZE_K)
    if FAKE_BATCH:
        acc = tl.fma(d, b_sd[:, None], acc)
    else:
        acc = tl.fma(d, b_sd[None, :], acc)
    return acc
