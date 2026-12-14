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
"""Backward for the quantized ops: dgrad only, registered on the forward ops themselves.

``torch.library.register_autograd`` on the ops themselves rather than an ``autograd.Function``
wrapper: the ops take the RAW activation (they quantize it in one pass internally), so the op
boundary is exactly where a usable gradient lives, and hanging autograd there means an ordinary
``matmul_2d`` call differentiates — through compile, export and AOTAutograd, with no second
entry point to keep in sync. ``compile_time_only_triton_op``'s dispatch routes to the op
whenever an input wants a gradient, so this fires in eager as well.

dgrad ONLY: ``dA = dY @ B``, contracting N. The quantized weight never receives a gradient, and
not merely by omission — autograd accumulates into a leaf, and an E4M3 leaf has no ``add``
("ufunc_add_CUDA not implemented for Float8_e4m3fn"), so an fp8/fp4 tensor cannot be an autograd
parameter at all. A frozen quantized base with trainable high-precision adapters in front of it
(QLoRA) is therefore the shape this serves, and the only gradient it needs is the one that flows
THROUGH the weight to whatever precedes it.

dY stays in the activation dtype, as QLoRA's backward runs it: every format contracts N against the
weight's own (N, K) tile, decoded in registers. Nothing is re-quantized, dY included, and the FORWARD-oriented
weight is the only copy that exists.

── the gradient products ──

Forward contracts K (``C = A @ B.T``, both operands K-contiguous). dgrad contracts N::

    dX[m, k] = sum_n dY[m, n] * W[n, k]

The weight is STORED ``(N, K)`` K-contiguous, so the ``[BN, BK]`` tile this reduction wants is
already a natural contiguous tile — n leads, k is contiguous. Nothing is transposed and no second
quantized copy is kept: the tile is dequantized in-register and fed to a plain ``tl.dot``, exactly
as the weight-only forward's ``dot`` arm does. That is what makes a 4-bit frozen weight
differentiable at no memory cost, which is the whole QLoRA case.

The group axis stays K, which here is the OUTPUT axis rather than the contraction axis. That is
why ``dot_scaled`` cannot serve this pass — the tensor core's scaled MMA requires the scaled axis
to be the one it reduces over — so dgrad is plain-dot only. The tuner already prefers ``dot`` over
``dot_scaled`` on the gate|up tile, so little is given up.

Format genericity lives in ``_dgrad_weight_tile`` alone. A format is fully described to this
kernel by three numbers plus the value dtype:

    SCALE_GROUP_K    scale extent along K   32 (MX)   128 (block-FP8)
    SCALE_ROW_DIV    rows sharing a scale    1 (MX)   128 (block-FP8)
    WEIGHT_VALUES_PER_BYTE  2 for packed E2M1, else 1

so MX (per-row K-groups) and block-FP8 (128x128 blocks) are the same code path at different
divisors, and no new arm is needed to add a format whose scales tile the same way.
"""

import inspect

import torch
import triton
import triton.language as tl

from .autotune import bayesian_autotune
from .autotune.allocation import shared_memory_jit
from ._ops import add_op_namespace_prefix
from .compat import (
    clone_config,
    compile_time_only_triton_op,
    compile_time_only_triton_wrap,
    device_context,
    is_blackwell,
    get_accelerator_autotuning_configs,
    sm_count,
    split_k_autotuning_configs,
)
from .descriptors import maybe_descriptor, rebind_dgrad_descriptors, rebind_dgrad_grouped_descriptors, weight_descriptor
from . import batched, grouped, matmul, moe
from .matmul import split_k_reduce, split_k_workspace
from .pruning.shared import (
    PATH_ANCHOR_AXES,
    block_within_dim_pruner,
    compose_pruners,
    config_filter,
    descriptor_support_pruner,
    group_size_m_pruner,
    int_split_k_pruner,
    k_slices_pruner,
    smem_pruner,
    swap_max_m_pruner,
    warp_spec_compile_guard_pruner,
)
from .pruning.dense import DENSE_GROUP_SIZES_M, SPLIT_K_VALUES
from .pruning.grouped import dgrad_grouped_warps_pruner, dgrad_subtile_pruner, warp_spec_small_act_box_pruner
from .formats import INT_WEIGHT_DTYPES, global_scale_stride, normalize_global_scale, ue8m0_as_uint8
from .quant import e2m1_cols_to_bf16, e2m1_cols_to_f32, e2m1_words_to_bf16
from .loading.scales import decode_group_scale, swizzled_scale_offsets
from .epilogue import acc_init
from .mma import int_dequant_tile, k_slices_sum, plain_dot
from .loading.tiles import load_grouped_act_tile, operand_tile_ptrs, swizzle_offsets
from .norm import norm_column_factor
from .scheduling import build_tile_layout, is_off_rank, resolve_grouped_tile


# Internal: these are the gradient PRODUCTS, not API. Backward hangs off the forward ops via
# ``register_autograd`` (the table at the bottom of this file), so an ordinary forward call
# differentiates and there is
# no second entry point to keep in sync. Nothing here is re-exported from the package root.


@triton.jit
def _dgrad_load_weight(
    b_ptrs,
    b_descriptor,
    row0,
    n_off,
    kb_off,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr,
    GROUPED: tl.constexpr = False,
):
    """One ``[BN, BK_bytes]`` weight tile: the explicit pointer tile, or the host-TMA box at the
    same absolute offset. The box is a natural contiguous window — unlike the forward's gated
    tile there is no interleaved span to express — so the descriptor arm needs no doubling.
    Single return; only the taken arm compiles."""
    if B_MEMORY_MODE == "pointer":
        w = tl.load(b_ptrs)
    elif GROUPED:  # (E, N, K_bytes) box — the expert leads
        w = tl.reshape(b_descriptor.load([row0, n_off, kb_off]), BLOCK_ROWS, BLOCK_COLS)
    else:
        w = b_descriptor.load([n_off, kb_off])
    return w


@triton.jit
def _dgrad_weight_tile(
    w,
    w_scale,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    """One natural ``[BLOCK_SIZE_N, BLOCK_SIZE_K]`` weight tile, dequantized. The K-oriented
    counterpart of ``mx_weight_upcast`` — the group axis is already last here, so unlike the
    forward no transpose is needed.

    The scale broadcast happens INSIDE the multiply: the real (contiguous) weight reshapes to
    ``[BN, ng, g]`` and the ``[BN, ng, 1]`` scale broadcasts across each group's columns.
    Materializing the broadcast first and reshaping it does not lower — the same trap
    ``mx_weight_upcast`` documents.

    ``OUT_DTYPE`` picks the arm:
    - bf16 for the MMA consumers, multiplied in bf16 where that is exact (E2M1 x E4M3 is at most 6 significant bits,
      and power-of-two UE8M0 scales only shift the exponent);
    - an fp32 scale (block / per-tensor FP8) times an E4M3 value is not exact in bf16, so that product is taken in fp32
      and rounded once, as a bf16 dequantize of the weight would;
    - fp32 for the scalar reduce, which widens anyway.
    Single return; only the taken arm compiles."""
    TILE_GROUP: tl.constexpr = (
        SCALE_GROUP_K if SCALE_GROUP_K < BLOCK_SIZE_K else BLOCK_SIZE_K
    )  # a group wider than the tile
    NG: tl.constexpr = BLOCK_SIZE_K // TILE_GROUP
    if w.dtype == tl.uint32:  # packed E2M1 words: decoded and scaled a word at a time, each inside one group
        sc = decode_group_scale(w_scale).to(tl.bfloat16)[:, :, None]
        sc = tl.broadcast_to(sc, (BLOCK_SIZE_N, NG, TILE_GROUP // 8)).reshape(BLOCK_SIZE_N, BLOCK_SIZE_K // 8)
        out = e2m1_words_to_bf16(w, sc).to(OUT_DTYPE)
    elif w_scale is None:  # full-precision weight
        out = w.to(OUT_DTYPE)
    elif OUT_DTYPE == tl.float32:  # scalar-reduce arm: unpack straight to fp32, no narrow hop
        vals = e2m1_cols_to_f32(w) if w.dtype == tl.uint8 else w.to(tl.float32)
        sc = decode_group_scale(w_scale).to(tl.float32)[:, :, None]
    elif w_scale.dtype == tl.float32:  # MMA arm, fp32 scale: one rounding, in the final cast
        vals = w.to(tl.float32)
        sc = w_scale[:, :, None]
    else:  # MMA arm: dequantize in bf16, exact for these scales
        vals = e2m1_cols_to_bf16(w) if w.dtype == tl.uint8 else w.to(tl.bfloat16)
        sc = decode_group_scale(w_scale).to(tl.bfloat16)[:, :, None]
    if w_scale is not None and w.dtype != tl.uint32:
        out = (vals.reshape(BLOCK_SIZE_N, NG, TILE_GROUP) * sc).reshape(BLOCK_SIZE_N, BLOCK_SIZE_K).to(OUT_DTYPE)
    return out


@triton.jit
def _dgrad_scale_cols(pid_k, K, BLOCK_SIZE_K: tl.constexpr, SCALE_GROUP_K: tl.constexpr):
    """The scale columns of K tile ``pid_k``, one per ``min(SCALE_GROUP_K, BLOCK_SIZE_K)`` sub-group: the tile's own
    groups, or the one group it lies inside (repeated) when groups are wider than the tile."""
    TILE_GROUP: tl.constexpr = SCALE_GROUP_K if SCALE_GROUP_K < BLOCK_SIZE_K else BLOCK_SIZE_K
    starts = pid_k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K // TILE_GROUP) * TILE_GROUP
    return tl.minimum(starts // SCALE_GROUP_K, K // SCALE_GROUP_K - 1)


@triton.jit
def _dgrad_mma_step(
    accumulator,
    dy_ptrs,
    a_descriptor,
    a_row0,
    a_mask,
    a_rows,
    b_ptrs,
    b_descriptor,
    b_row0,
    n_off,
    kb_off,
    bs_ptrs,
    bz_ptrs,
    divisor,
    stride_a_n,
    stride_b_n,
    stride_bs_n,
    stride_bz_n,
    SCALE_GROUP_K: tl.constexpr,
    SCALE_ROW_DIV: tl.constexpr,
    WEIGHT_VALUES_PER_BYTE: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    A_MEMORY_MODE: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr,
    A_GATHER: tl.constexpr,
    B_GROUPED: tl.constexpr,
    INT_BITS: tl.constexpr,
    SWAP_AB: tl.constexpr,
    K_SLICES: tl.constexpr,
    N_SUBTILES: tl.constexpr,
    bs_base=None,
    scale_cols=None,
    scale_cols4=0,
    SWIZZLED_SCALES: tl.constexpr = False,
):
    """One N step of the dgrad MMA loop (2D and grouped), as ``N_SUBTILES`` sub-steps of ``BN / N_SUBTILES`` rows.
    - Triton stages a register-decoded MMA operand through ONE shared buffer, so with a single sub-step the next
      decode waits for the MMA still reading it; a buffer per sub-step lets one decode overlap the other's MMA.
    - A sub-step's pointers are a constant offset from the step's; ``SCALE_ROW_DIV`` and the sub-tile are powers
      of two, so its scale rows are a whole-row shift."""
    BN_SUB: tl.constexpr = BLOCK_SIZE_N // N_SUBTILES
    for h in tl.static_range(N_SUBTILES):
        sub_off = n_off + h * BN_SUB
        dy = load_grouped_act_tile(
            dy_ptrs + h * BN_SUB * stride_a_n, a_descriptor, a_row0, sub_off, a_mask, a_rows, A_MEMORY_MODE, A_GATHER
        )
        # the tile the reduction wants is the weight's NATURAL layout: n leads, k contiguous
        w = _dgrad_load_weight(
            b_ptrs + h * BN_SUB * stride_b_n,
            b_descriptor,
            b_row0,
            sub_off,
            kb_off,
            BN_SUB,
            BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE,
            B_MEMORY_MODE,
            B_GROUPED,
        )
        if SWIZZLED_SCALES:  # the swizzled artifact as stored: rows are not a constant stride apart
            rows = sub_off + tl.arange(0, BN_SUB)
            w_scale = tl.load(bs_base + swizzled_scale_offsets(rows // 128, rows % 128, scale_cols, scale_cols4))
        else:
            w_scale = tl.load(bs_ptrs + (h * BN_SUB // SCALE_ROW_DIV) * stride_bs_n) if bs_ptrs is not None else None
        if INT_BITS:
            w_zero = tl.load(bz_ptrs + h * BN_SUB * stride_bz_n) if bz_ptrs is not None else None
            w_tile = _dgrad_int_tile(w, w_scale, w_zero, divisor, BLOCK_SIZE_K, SCALE_GROUP_K, INT_BITS, dy.dtype)
        else:
            dy = dy.to(tl.bfloat16)
            w_tile = _dgrad_weight_tile(w, w_scale, BN_SUB, BLOCK_SIZE_K, SCALE_GROUP_K, tl.bfloat16)
        # the tile is [BN (reduced), BK (out)]; swapped, plain_dot takes the weight as the [out, reduced] lhs
        accumulator = plain_dot(accumulator, dy, tl.trans(w_tile) if SWAP_AB else w_tile, SWAP_AB, K_SLICES)
    return accumulator


@triton.jit
def _dgrad_int_tile(
    w,
    w_scale,
    w_zero,
    divisor,
    BLOCK_SIZE_K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    INT_BITS: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    """One forward-oriented ``[BN, BK]`` integer weight tile from its ``[BN, BK // VPW]`` interleaved words, the value
    the forward multiplies by: ``int_dequant_tile`` rounded in the scale dtype into ``OUT_DTYPE`` (the activation
    dtype), or, under ModelOpt W4A8 (``divisor``: the second-level scale), into E4M3 against it."""
    TILE_GROUP: tl.constexpr = SCALE_GROUP_K if SCALE_GROUP_K < BLOCK_SIZE_K else BLOCK_SIZE_K
    if divisor is None:
        out = tl.trans(int_dequant_tile(w, w_scale, w_zero, True, TILE_GROUP, INT_BITS, OUT_DTYPE))
    else:
        out = tl.trans(int_dequant_tile(w, w_scale, w_zero, True, TILE_GROUP, INT_BITS, tl.float8e4nv, divisor=divisor))
        out = out.to(OUT_DTYPE)
    return out


# Decode band of the 2D dgrad's N split: the launch sizes its partials for these tiles.
DGRAD_SPLIT_MAX_M = 256
DGRAD_SPLIT_MAX_BLOCK_M = 64
DGRAD_SPLIT_MIN_BLOCK = 16
DGRAD_SPLIT_MAX_BLOCK_K = 512


def _with_dgrad_step_axes(configs):
    """``configs`` plus a ``N_SUBTILES=2`` copy of each warp-specialized one: only a warp-specialized loop overlaps
    one sub-step's decode with the other's MMA (``dgrad_subtile_pruner``), so the axis is not crossed elsewhere."""
    return configs + [clone_config(c, N_SUBTILES=2) for c in configs if c.kwargs.get("WARP_SPEC")]


def _dgrad_2d_configs():
    """The plain-dot grid, plus decode tiles splitting the N reduction: the output is only ``M x K``, so at decode a
    ``K=2048`` dgrad runs 16 programs that each stream all of N (7168x2048 block FP8, M=1, B200: 48us unsplit)."""
    base = get_accelerator_autotuning_configs(
        tune_block_nk=True,
        tune_block_m=True,
        warp_spec=True,
        a_memory_modes=("descriptor", "pointer"),
        b_memory_modes=("descriptor", "pointer"),
        pre_hook=rebind_dgrad_descriptors,
    )
    # Each axis is added to the tiles it serves, never crossed over the whole grid:
    # - the forward's grouped tile order (GROUP_SIZE_M) on the prefill tiles;
    # - decode as the forward runs it, from the small unspecialized tiles: output columns on the MMA M (SWAP_AB, a
    #   1-16 token tile) or warps splitting the reduction (K_SLICES);
    # - BM=256 output tiles: each register-decoded weight tile feeds twice the dY rows, halving the re-decodes a
    #   prefill pays (INT4 4096x4096 M=1024, B200: 84 -> 53us at BM=256 BN=128 BK=128, warp-specialized, 2 stages).
    small = [c for c in base if c.kwargs["BLOCK_SIZE_M"] == 16 and not c.kwargs["WARP_SPEC"]]
    ordered = [
        clone_config(c, GROUP_SIZE_M=g)
        for c in base
        if c.kwargs["BLOCK_SIZE_M"] >= 64
        for g in DENSE_GROUP_SIZES_M
        if g is not None
    ]
    swapped = [clone_config(c, SWAP_AB=True, BLOCK_SIZE_M=bm) for c in small for bm in (1, 2, 4, 8, 16)]
    sliced = [clone_config(c, K_SLICES=s) for c in small for s in (2, 4)]
    wide = [
        clone_config(c, BLOCK_SIZE_M=256)
        for c in base
        if c.kwargs["BLOCK_SIZE_M"] == 128
        and c.kwargs["BLOCK_SIZE_N"] <= 128
        and c.kwargs["BLOCK_SIZE_K"] <= 128
        and c.num_warps in (4, 8)
    ]
    decode = [
        c for c in base + swapped if c.kwargs["BLOCK_SIZE_M"] <= DGRAD_SPLIT_MAX_BLOCK_M and not c.kwargs["WARP_SPEC"]
    ]
    return _with_dgrad_step_axes(base + ordered + swapped + sliced + wide) + split_k_autotuning_configs(
        SPLIT_K_VALUES, decode
    )


@bayesian_autotune(
    # Plain-dot loop over the N reduction — same physics as the full-precision 2D kernel (tile +
    # WS), no memory-mode axis: the dequantize is in-tile so both operands read through pointers,
    # and no COMPUTE_MODE axis because the scaled MMA cannot reduce over an unscaled axis.
    _dgrad_2d_configs(),
    ["N", "K", "m_bit_length"],
    n_trials=100,
    path_anchor_axes=(*PATH_ANCHOR_AXES, "SPLIT_K"),
    finite_check_args=("C",),
    prune_configs_by={
        "early_config_prune": compose_pruners(
            block_within_dim_pruner("N"),  # exact N-loop: no tail mask, constant-stride advance
            config_filter(  # the scale row advances by BN // SCALE_ROW_DIV — must be whole
                lambda c, a: c.kwargs["BLOCK_SIZE_N"] % max(a.get("SCALE_ROW_DIV", 1), 1) == 0
            ),
            config_filter(  # a K tile holds whole scale groups, or lies inside one (per-channel INT, wide groups)
                lambda c, a: c.kwargs["BLOCK_SIZE_K"] % a.get("SCALE_GROUP_K", 1) == 0
                or a.get("SCALE_GROUP_K", 1) % c.kwargs["BLOCK_SIZE_K"] == 0
            ),
            int_split_k_pruner("M", DGRAD_SPLIT_MAX_M, dim="N", tile="BLOCK_SIZE_N"),
            group_size_m_pruner(),
            swap_max_m_pruner("M", max_m=16),
            k_slices_pruner(reduce_tile="BLOCK_SIZE_N", out_tile="BLOCK_SIZE_K"),
            warp_spec_compile_guard_pruner(),
            warp_spec_small_act_box_pruner(),
            dgrad_subtile_pruner(),
            descriptor_support_pruner(),
            smem_pruner("BLOCK_SIZE_K"),
        )
    },
)
@shared_memory_jit
def dgrad_matmul_2d_kernel(
    A,  # (M, N) upstream gradient, raw bf16/fp16
    ADescriptor,  # host TMA descriptor over A, box (BM, BN); read iff A_MEMORY_MODE != "pointer"
    B,  # (N, K) quantized weight, K-contiguous — read in its FORWARD orientation
    BDescriptor,  # host TMA descriptor over B, box (BN, BK_bytes); read iff B_MEMORY_MODE != "pointer"
    Bs,  # (N // SCALE_ROW_DIV, K // SCALE_GROUP_K) weight scales
    Bz,  # (N, K // SCALE_GROUP_K) integer zero points; None for a symmetric or non-integer weight
    BsGlobal,  # fp32 NVFP4 / W4A8 second-level weight scale; folded on the accumulator, None folds out
    C,  # (M, K) output gradient
    Perm,  # (K,) act-order K order: column j of the product is stored at Perm[j]; None = natural
    Partials,  # (SPLIT_K_MAX, tiles, BM, BK) fp32 split partial sums; read iff SPLIT_K > 1
    TileCounters,  # (tiles,) int32 split arrival counters, zero between launches; read iff SPLIT_K > 1
    # Shape
    M,
    N,
    K,
    m_bit_length,  # autotune key only (log2 M bucket); unused in body
    # Strides
    stride_a_m,
    stride_a_n,
    stride_b_n,
    stride_b_k,
    stride_bs_n,
    stride_bs_k,
    scale_cols4,  # SWIZZLE_32_4_4 scales: 4-group chunks per 128-row block (unread when affine)
    stride_bz_n,
    stride_bz_k,
    stride_c_m,
    stride_c_k,
    # Format
    SCALE_GROUP_K: tl.constexpr,
    SCALE_ROW_DIV: tl.constexpr,
    WEIGHT_VALUES_PER_BYTE: tl.constexpr,
    # Meta-parameters
    A_MEMORY_MODE: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    WARP_SPEC: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr = None,
    SWAP_AB: tl.constexpr = False,  # decode: the output columns on the MMA M (``plain_dot``)
    K_SLICES: tl.constexpr = 1,  # warps split the N reduction inside the tile (``plain_dot``)
    SPLIT_K: tl.constexpr = 1,  # decode: the N reduction split across SPLIT_K programs (grid axis 2), reduced in-kernel
    INT_BITS: tl.constexpr = 0,  # integer weight width; 0: E2M1 / E4M3 / full-precision weight
    SWIZZLED_SCALES: tl.constexpr = False,  # the scales are the forward's SWIZZLE_32_4_4 artifact, read in place
    N_SUBTILES: tl.constexpr = 1,  # sub-steps per N step: one decode buffer each, so a decode overlaps the last MMA
):
    # the forward's grouped tile order with the output columns as K: a group of M-tiles shares one weight column tile,
    # and each M-tile's dY rows stay L2-hot across the K-tiles instead of re-streaming from HBM once per K-tile
    pid_m, pid_k, _, _, _ = swizzle_offsets(
        M, K, None, BLOCK_SIZE_M, BLOCK_SIZE_K, BLOCK_SIZE_N, GROUP_SIZE_M=GROUP_SIZE_M
    )

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_k = pid_k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
    offs_kb = tl.minimum(
        pid_k * (BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE) + tl.arange(0, BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE),
        K // WEIGHT_VALUES_PER_BYTE - 1,
    )
    offs_kg = _dgrad_scale_cols(pid_k, K, BLOCK_SIZE_K, SCALE_GROUP_K)
    m_mask = offs_m < M
    k_mask = offs_k < K

    # BLOCK_SIZE_N divides N (block_within_dim_pruner), so the reduction loop is EXACT: no tail
    # mask on the activation, no clamp on the weight rows, and the addresses advance by a constant
    # stride instead of being rebuilt from offsets each step — the forward's loop shape.
    split = tl.program_id(2) if SPLIT_K > 1 else 0
    offs_n0 = split * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N // N_SUBTILES)  # one sub-step's rows (_dgrad_mma_step)
    # SWAP_AB is the WEIGHT's viewpoint, inverted for activations: True = rows-major [BM, BN]
    dy_ptrs = operand_tile_ptrs(A, offs_m, offs_n0, stride_a_m, stride_a_n, A_MEMORY_MODE, True)
    b_ptrs = operand_tile_ptrs(B, offs_n0, offs_kb, stride_b_n, stride_b_k, B_MEMORY_MODE, True)
    bs_ptrs = (
        Bs + (offs_n0[:, None] // SCALE_ROW_DIV) * stride_bs_n + offs_kg[None, :] * stride_bs_k
        if Bs is not None
        else None
    )
    bz_ptrs = Bz + offs_n0[:, None] * stride_bz_n + offs_kg[None, :] * stride_bz_k if Bz is not None else None
    divisor = tl.load(BsGlobal) if INT_BITS and BsGlobal is not None else None

    accumulator = acc_init("dot", BLOCK_SIZE_M, BLOCK_SIZE_K, False, K_SLICES=K_SLICES)
    for n in tl.range(split, tl.cdiv(N, BLOCK_SIZE_N), SPLIT_K, warp_specialize=WARP_SPEC):
        accumulator = _dgrad_mma_step(
            accumulator,
            dy_ptrs,
            ADescriptor,
            pid_m * BLOCK_SIZE_M,
            m_mask,
            0,
            b_ptrs,
            BDescriptor,
            0,
            n * BLOCK_SIZE_N,
            pid_k * (BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE),
            bs_ptrs,
            bz_ptrs,
            divisor,
            stride_a_n,
            stride_b_n,
            stride_bs_n,
            stride_bz_n,
            SCALE_GROUP_K,
            SCALE_ROW_DIV,
            WEIGHT_VALUES_PER_BYTE,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            A_MEMORY_MODE,
            B_MEMORY_MODE,
            False,
            False,
            INT_BITS,
            SWAP_AB,
            K_SLICES,
            N_SUBTILES,
            Bs,
            offs_kg,
            scale_cols4,
            SWIZZLED_SCALES,
        )
        dy_ptrs += SPLIT_K * BLOCK_SIZE_N * stride_a_n
        b_ptrs += SPLIT_K * BLOCK_SIZE_N * stride_b_n
        if Bs is not None:
            bs_ptrs += SPLIT_K * (BLOCK_SIZE_N // SCALE_ROW_DIV) * stride_bs_n
        if Bz is not None:
            bz_ptrs += SPLIT_K * BLOCK_SIZE_N * stride_bz_n

    accumulator = k_slices_sum(accumulator, K_SLICES)
    if SPLIT_K > 1:
        accumulator, last = split_k_reduce(
            accumulator,
            Partials,
            TileCounters,
            pid_m * tl.num_programs(1) + pid_k,
            tl.num_programs(0) * tl.num_programs(1),
            BLOCK_SIZE_M,
            BLOCK_SIZE_K,
            SPLIT_K,
        )
    else:
        last = True
    if last:
        if BsGlobal is not None:  # the second-level scale: one matrix, so one value
            accumulator = accumulator * tl.load(BsGlobal)
        cols = tl.load(Perm + offs_k, mask=k_mask, other=0) if Perm is not None else offs_k
        tl.store(
            C + offs_m.to(tl.int64)[:, None] * stride_c_m + cols[None, :] * stride_c_k,
            accumulator.to(C.dtype.element_ty),
            mask=m_mask[:, None] & k_mask[None, :],
        )


@compile_time_only_triton_op(add_op_namespace_prefix("dgrad_matmul_2d"), mutates_args=())
def dgrad_matmul_2d(
    dY: torch.Tensor,
    W: torch.Tensor,
    Ws: torch.Tensor,
    scale_group_k: int,
    scale_row_div: int,
    output_dtype: torch.dtype | None = None,
    w_global_scale: torch.Tensor | None = None,
    w_zero: torch.Tensor | None = None,
    perm: torch.Tensor | None = None,
    int_bits: int = 0,
) -> torch.Tensor:
    """``dX = dY @ W`` against the FORWARD-oriented quantized weight — the gradient a frozen
    quantized base weight passes to whatever trains in front of it (LoRA adapters, earlier
    layers).

    ``W`` is ``(N, K)`` exactly as the forward holds it; nothing is transposed or re-quantized.
    ``scale_group_k``/``scale_row_div`` describe the scale grid (MX: ``32, 1``; block-FP8:
    ``128, 128``), which is the only thing that differs between formats. An integer weight (``int_bits``) is its
    interleaved uint32 words, with ``w_zero`` its zero points and ``perm`` its act-order K order."""
    assert dY.ndim == 2 and W.ndim == 2, f"expected 2D operands, got {dY.ndim}D and {W.ndim}D"
    M, N = dY.shape
    values_per_byte = 32 // int_bits if int_bits else {torch.uint8: 2, torch.uint32: 8}.get(W.dtype, 1)
    K = W.shape[1] * values_per_byte
    assert W.shape[0] == N, f"weight rows {W.shape[0]} != dY's N {N}"
    assert K % scale_group_k == 0, f"K={K} must be a whole number of scale groups ({scale_group_k})"

    dX = torch.empty(M, K, device=dY.device, dtype=output_dtype or dY.dtype)
    grid = lambda META: (  # noqa: E731
        triton.cdiv(M, META["BLOCK_SIZE_M"]),
        triton.cdiv(K, META["BLOCK_SIZE_K"]),
        META.get("SPLIT_K", 1),
    )
    # split scratch (int_split_k_pruner): partials for the widest split over the split tiles' padded grid, counters
    # for the narrowest tile's grid
    partials = counters = None
    if M <= DGRAD_SPLIT_MAX_M:
        partials, counters = split_k_workspace(
            dY.device,
            SPLIT_K_VALUES[-1]
            * triton.cdiv(M, DGRAD_SPLIT_MAX_BLOCK_M)
            * DGRAD_SPLIT_MAX_BLOCK_M
            * triton.cdiv(K, DGRAD_SPLIT_MAX_BLOCK_K)
            * DGRAD_SPLIT_MAX_BLOCK_K,
            triton.cdiv(M, DGRAD_SPLIT_MIN_BLOCK) * triton.cdiv(K, DGRAD_SPLIT_MIN_BLOCK),
        )
    with device_context(dY.device):
        # built INSIDE the device context: the tensormap is created against the CURRENT context,
        # so constructing it before the switch fails as "invalid device context" whenever the
        # caller's device is not the active one. Boxes are placeholders; the pre_hook rebinds
        # them to the tuned tile per config.
        a_descriptor = maybe_descriptor(dY, [1, 128])
        b_descriptor = weight_descriptor(W, [1, 128])
        compile_time_only_triton_wrap(dgrad_matmul_2d_kernel)[grid](
            dY,
            a_descriptor,
            W,
            b_descriptor,
            Ws,
            w_zero,
            w_global_scale,
            dX,
            perm,
            partials,
            counters,
            M,
            N,
            K,
            max(int(M).bit_length(), 1),
            dY.stride(0),
            dY.stride(1),
            W.stride(0),
            W.stride(1),
            *_scale_strides(Ws, 2),
            Ws.shape[2] if Ws is not None and Ws.ndim == 5 else 0,
            *_scale_strides(w_zero, 2),
            dX.stride(0),
            dX.stride(1),
            SCALE_GROUP_K=scale_group_k,
            SCALE_ROW_DIV=scale_row_div,
            WEIGHT_VALUES_PER_BYTE=values_per_byte,
            INT_BITS=int_bits,
            SWIZZLED_SCALES=Ws is not None and Ws.ndim == 5,
        )
    return dX


@bayesian_autotune(
    # Persistent grouped loop, plain dot over the N reduction. No memory-mode axis (the
    # dequantize is in-tile, so both operands read through pointers) and no COMPUTE_MODE axis
    # (the scaled MMA cannot reduce over an unscaled axis — see the module docstring).
    _with_dgrad_step_axes(
        get_accelerator_autotuning_configs(
            tune_block_nk=True,
            tune_block_m=True,
            warp_spec=True,
            a_memory_modes=("descriptor", "pointer"),
            b_memory_modes=("descriptor", "pointer"),
            pre_hook=rebind_dgrad_grouped_descriptors,
        )
    ),
    ["N", "K", "tokens_per_expert_bit_length"],
    n_trials=100,
    path_anchor_axes=PATH_ANCHOR_AXES,
    finite_check_args=("C",),
    prune_configs_by={
        "early_config_prune": compose_pruners(
            dgrad_grouped_warps_pruner(),
            block_within_dim_pruner("N"),  # exact N-loop: no tail mask, constant-stride advance
            config_filter(  # the scale row advances by BN // SCALE_ROW_DIV — must be whole
                lambda c, a: c.kwargs["BLOCK_SIZE_N"] % max(a.get("SCALE_ROW_DIV", 1), 1) == 0
            ),
            config_filter(  # a K tile holds whole scale groups, or lies inside one (per-channel INT, wide groups)
                lambda c, a: c.kwargs["BLOCK_SIZE_K"] % a.get("SCALE_GROUP_K", 1) == 0
                or a.get("SCALE_GROUP_K", 1) % c.kwargs["BLOCK_SIZE_K"] == 0
            ),
            warp_spec_compile_guard_pruner(),
            dgrad_subtile_pruner(),
            descriptor_support_pruner(),
            smem_pruner("BLOCK_SIZE_K"),
        )
    },
)
@shared_memory_jit
def dgrad_matmul_grouped_kernel(
    A,  # (S, N) upstream gradient in the forward's OUTPUT row order
    ADescriptor,  # host TMA descriptor over A; box (1|BM, BN) — 1 row when gathering
    B,  # (E, N, K) quantized weights, K-contiguous — the forward orientation
    BDescriptor,  # host TMA descriptor over B, box (1, BN, BK_bytes)
    Bs,  # (E, N // SCALE_ROW_DIV, K // SCALE_GROUP_K) weight scales
    Bz,  # (E, N, K // SCALE_GROUP_K) integer zero points; None for a symmetric or non-integer weight
    BsGlobal,  # fp32 NVFP4 / W4A8 second-level weight scale, per tensor or per expert; folded on the accumulator
    stride_bs_global,  # expert stride of BsGlobal (0 broadcasts a scalar)
    C,  # (S, K) output gradient, written in the forward's INPUT row order
    Perm,  # (E, K) act-order K orders: column j of an expert's product is stored at Perm[e, j]; None = natural
    GatherIdx,  # (S,) sorted position -> source row of the forward's A
    ScatterIdx,  # (S,) sorted position -> destination row of the forward's C
    RoutedIdx,  # (S,) sorted position -> its token-major routed row, for a gather-only launch; else None
    ExpertStart,  # (NUM_EXPERTS_POW2 + 1,) cumulative row starts, S sentinel
    # Shape
    S,
    N,
    K,
    tokens_per_expert_bit_length,  # autotune key only; unused in body
    # Strides
    stride_a_m,
    stride_a_n,
    stride_b_e,
    stride_b_n,
    stride_b_k,
    stride_bs_e,
    stride_bs_n,
    stride_bs_k,
    scale_cols4,  # SWIZZLE_32_4_4 scales: 4-group chunks per 128-row block (unread when affine)
    stride_bz_e,
    stride_bz_n,
    stride_bz_k,
    stride_perm_e,
    stride_c_m,
    stride_c_k,
    # Format
    SCALE_GROUP_K: tl.constexpr,
    SCALE_ROW_DIV: tl.constexpr,
    WEIGHT_VALUES_PER_BYTE: tl.constexpr,
    # Meta-parameters
    A_MEMORY_MODE: tl.constexpr,
    NUM_EXPERTS_POW2: tl.constexpr,
    NUM_SMS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    WARP_SPEC: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr,
    STORE: tl.constexpr = "position",
    INT_BITS: tl.constexpr = 0,  # integer weight width; 0: E2M1 / E4M3 / full-precision weight
    SWIZZLED_SCALES: tl.constexpr = False,  # the scales are the forward's SWIZZLE_32_4_4 artifact, read in place
    N_SUBTILES: tl.constexpr = 1,  # see _dgrad_mma_step
):
    """Grouped dgrad. The tile resolver is reused verbatim with K-tiles in its N-tile slot —
    it is generic in that second axis, so ``offs_bn`` comes back as this kernel's K offsets and
    ``pid_n`` as its K-tile index (GATE=False: the gradient of a gate|up GEMM is an UNGATED
    product at the doubled N extent, so no gated arm exists here).

    The two row maps SWAP roles against the forward: the forward gathered A at ``in_row`` and
    scattered C to ``out_row``, so its gradient reads ``A`` at ``out_row`` and writes ``C`` at
    ``in_row``. Both are already real parameters, which is why routing needs no new machinery."""
    start_pid = tl.program_id(axis=0)
    exp_start, freqs, tile_start_excl, total_m_tiles, e_offs = build_tile_layout(
        ExpertStart, NUM_EXPERTS_POW2, BLOCK_SIZE_M
    )
    num_k_tiles = tl.cdiv(K, BLOCK_SIZE_K)

    for tile_id in tl.range(start_pid, total_m_tiles * num_k_tiles, NUM_SMS):
        pid_k, _, expert_id64, in_row, out_row, row_mask, offs_k, row0, _, m_start = resolve_grouped_tile(
            tile_id,
            num_k_tiles,
            exp_start,
            freqs,
            tile_start_excl,
            e_offs,
            GatherIdx,
            ScatterIdx,
            BLOCK_SIZE_K,
            BLOCK_SIZE_M,
            False,
        )
        offs_kb = tl.minimum(
            pid_k * (BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE) + tl.arange(0, BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE),
            K // WEIGHT_VALUES_PER_BYTE - 1,
        )
        offs_kg = _dgrad_scale_cols(pid_k, K, BLOCK_SIZE_K, SCALE_GROUP_K)
        b_base = B + expert_id64 * stride_b_e

        # exact N-loop (BLOCK_SIZE_N divides N): maskless weight, constant-stride advance
        offs_n0 = tl.arange(0, BLOCK_SIZE_N // N_SUBTILES)  # one sub-step's rows (_dgrad_mma_step)
        # SWAP_AB is the WEIGHT's viewpoint and activation callers pass it INVERTED: False builds
        # [K, rows], so both of these want True to get the rows-major tiles the dot expects
        # ([BM, BN] and [BN, BK]). Only the pointer arm is affected — the descriptor arm returns
        # the scalar base and reads its box from the descriptor.
        dy_ptrs = operand_tile_ptrs(A, out_row, offs_n0, stride_a_m, stride_a_n, A_MEMORY_MODE, True)
        b_ptrs = operand_tile_ptrs(b_base, offs_n0, offs_kb, stride_b_n, stride_b_k, B_MEMORY_MODE, True)
        bs_ptrs = (
            Bs
            + expert_id64 * stride_bs_e
            + (offs_n0[:, None] // SCALE_ROW_DIV) * stride_bs_n
            + offs_kg[None, :] * stride_bs_k
            if Bs is not None
            else None
        )
        bz_ptrs = (
            Bz + expert_id64 * stride_bz_e + offs_n0[:, None] * stride_bz_n + offs_kg[None, :] * stride_bz_k
            if Bz is not None
            else None
        )
        divisor = tl.load(BsGlobal + expert_id64 * stride_bs_global) if INT_BITS and BsGlobal is not None else None

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_K), dtype=tl.float32)
        for n in tl.range(0, tl.cdiv(N, BLOCK_SIZE_N), warp_specialize=WARP_SPEC):
            # the forward gathered A at in_row and scattered C to out_row, so its gradient READS
            # at out_row — ScatterIdx is this pass's gather map. The box anchor must be out_row's
            # tile start too: the resolver's `m_start` is min(in_row) — the FORWARD's read side —
            # and with a gather-only launch (ScatterIdx None, in_row = the accumulation targets)
            # it anchors the box at a TOKEN id, reading the wrong dY rows.
            accumulator = _dgrad_mma_step(
                accumulator,
                dy_ptrs,
                ADescriptor,
                tl.min(out_row).to(tl.int32),
                row_mask,
                out_row,
                b_ptrs,
                BDescriptor,
                row0,
                n * BLOCK_SIZE_N,
                pid_k * (BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE),
                bs_ptrs,
                bz_ptrs,
                divisor,
                stride_a_n,
                stride_b_n,
                stride_bs_n,
                stride_bz_n,
                SCALE_GROUP_K,
                SCALE_ROW_DIV,
                WEIGHT_VALUES_PER_BYTE,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
                A_MEMORY_MODE,
                B_MEMORY_MODE,
                ScatterIdx is not None,
                True,
                INT_BITS,
                False,
                1,
                N_SUBTILES,
                Bs + expert_id64 * stride_bs_e if Bs is not None else None,
                offs_kg,
                scale_cols4,
                SWIZZLED_SCALES,
            )
            dy_ptrs += BLOCK_SIZE_N * stride_a_n
            b_ptrs += BLOCK_SIZE_N * stride_b_n
            if Bs is not None:
                bs_ptrs += (BLOCK_SIZE_N // SCALE_ROW_DIV) * stride_bs_n
            if Bz is not None:
                bz_ptrs += BLOCK_SIZE_N * stride_bz_n

        if BsGlobal is not None:  # the second-level scale, this tile's expert
            accumulator = accumulator * tl.load(BsGlobal + expert_id64 * stride_bs_global)

        k_mask = offs_k < K
        cols = (
            tl.load(Perm + expert_id64 * stride_perm_e + offs_k, mask=k_mask, other=0) if Perm is not None else offs_k
        )
        _store_dgrad_rows(
            C, accumulator, in_row, out_row, row_mask, cols, k_mask, stride_c_m, stride_c_k, RoutedIdx, STORE
        )


@triton.jit
def _store_dgrad_rows(
    C, accumulator, in_row, out_row, row_mask, cols, col_mask, stride_c_m, stride_c_k, RoutedIdx, STORE: tl.constexpr
):
    """Store a dgrad tile where its rows' gradients belong, each row exactly once, no atomics:
    - ``"routed"``: each position's TOKEN-MAJOR routed row (``out_row`` with a scatter map, ``RoutedIdx`` of a
      gather-only launch), so the caller sums each token's top_k rows contiguously: the forward's own shape
      (``weighted_reduce``), 1.40x faster than atomics at DeepSeek-V3 top_k=8 (3003 vs 4215 us).
    - ``"position"``: ``in_row``, the sorted position of a scatter-only launch or the source row of a gather
      that is a permutation (one position per input row)."""
    if STORE == "position":
        row = in_row
    elif RoutedIdx is not None:
        row = tl.load(RoutedIdx + out_row, mask=row_mask, other=0)
    else:
        row = out_row
    tl.store(
        C + row.to(tl.int64)[:, None] * stride_c_m + cols[None, :] * stride_c_k,
        accumulator,
        mask=row_mask[:, None] & col_mask[None, :],
    )


@compile_time_only_triton_op(add_op_namespace_prefix("dgrad_matmul_grouped"), mutates_args=())
def dgrad_matmul_grouped(
    dY: torch.Tensor,
    W: torch.Tensor,
    Ws: torch.Tensor,
    expert_start: torch.Tensor,
    scale_group_k: int,
    scale_row_div: int,
    gather_idx: torch.Tensor | None = None,
    scatter_idx: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
    num_input_rows: int | None = None,
    w_global_scale: torch.Tensor | None = None,
    routed_idx: torch.Tensor | None = None,
    w_zero: torch.Tensor | None = None,
    perm: torch.Tensor | None = None,
    int_bits: int = 0,
) -> torch.Tensor:
    """Routed ``dX = dY @ W[expert]`` over expert-sorted positions — the MoE counterpart of
    ``dgrad_matmul_2d``.

    ``gather_idx`` / ``scatter_idx`` are the FORWARD's maps, passed unchanged: the kernel swaps
    their roles itself (reads ``dY`` at the forward's scatter destination, writes ``dX`` at its
    gather source), so callers hand over the same two tensors the forward got. A gathered launch sums each
    token's top_k rows, so it needs them token-major: its scatter map, or ``routed_idx`` (each position's
    token-major routed row, the chain's scatter map) when it has none. An integer weight (``int_bits``) is its
    interleaved uint32 words, with ``w_zero`` its zero points and ``perm`` its per-expert act-order K orders."""
    assert dY.ndim == 2 and W.ndim == 3, f"expected (S,N) and (E,N,K), got {dY.shape}, {W.shape}"
    S, N = dY.shape
    values_per_byte = 32 // int_bits if int_bits else {torch.uint8: 2, torch.uint32: 8}.get(W.dtype, 1)
    K = W.shape[2] * values_per_byte
    assert W.shape[1] == N, f"weight N {W.shape[1]} != dY's N {N}"
    assert K % scale_group_k == 0, f"K={K} must be a whole number of scale groups ({scale_group_k})"

    num_experts = W.shape[0]
    num_sms = sm_count(dY.device.index)
    rows = S if num_input_rows is None else num_input_rows
    # a gather that is a permutation (one position per input row) has nothing to sum: each position stores at its
    # gather source; otherwise every position stores token-major and the top_k rows are summed below
    store = "position" if gather_idx is None or rows == S else "routed"
    assert store == "position" or scatter_idx is not None or routed_idx is not None, (
        "a gathered launch needs a token-major map: its scatter map or routed_idx"
    )
    assert store == "position" or S % rows == 0, f"{S} positions are not top_k rows of {rows} tokens"
    # zero-initialised: the EP sentinel positions are never stored
    dX = torch.zeros(S, K, device=dY.device, dtype=torch.float32)
    with device_context(dY.device):
        # inside the context — see dgrad_matmul_2d; placeholder boxes, rebound by the pre_hook
        a_descriptor = maybe_descriptor(dY, [1, 128])
        b_descriptor = weight_descriptor(W, [1, 1, 128])
        compile_time_only_triton_wrap(dgrad_matmul_grouped_kernel)[(num_sms,)](
            dY,
            a_descriptor,
            W,
            b_descriptor,
            Ws,
            w_zero,
            w_global_scale,
            global_scale_stride(w_global_scale),
            dX,
            perm,
            gather_idx,
            scatter_idx,
            routed_idx if store == "routed" and scatter_idx is None else None,
            expert_start,
            S,
            N,
            K,
            max(int(max(S // max(num_experts, 1), 1)).bit_length(), 1),
            dY.stride(0),
            dY.stride(1),
            W.stride(0),
            W.stride(1),
            W.stride(2),
            *_scale_strides(Ws, 3),
            Ws.shape[2] if Ws is not None and Ws.ndim == 5 else 0,
            *_scale_strides(w_zero, 3),
            perm.stride(0) if perm is not None else 0,
            dX.stride(0),
            dX.stride(1),
            SCALE_GROUP_K=scale_group_k,
            SCALE_ROW_DIV=scale_row_div,
            WEIGHT_VALUES_PER_BYTE=values_per_byte,
            NUM_EXPERTS_POW2=triton.next_power_of_2(num_experts),
            NUM_SMS=num_sms,
            STORE=store,
            INT_BITS=int_bits,
            SWIZZLED_SCALES=Ws is not None and Ws.ndim == 5,
        )
    if store == "routed":
        dX = dX.view(rows, S // rows, K).sum(1)
    return dX.to(output_dtype or dY.dtype)


@triton.jit
def _glu_grad(g, u, dh, ACT_FN: tl.constexpr, SWIGLU_ALPHA: tl.constexpr, SWIGLU_LIMIT: tl.constexpr):
    """(dgate, dup) for one tile, mirroring ``epilogue.glu`` arm for arm.

    The alpha arm is ``(u + 1) * g * sigmoid(ALPHA * g)`` — the ``+1`` is load-bearing and easy to
    drop: without it the gate gradient is wrong on exactly the GPT-OSS / MiniMax path and nowhere
    else. ``SWIGLU_LIMIT`` clamps gate ABOVE and up to ``[-LIMIT, LIMIT]``, so the gradient is zero
    wherever the forward saturated. Single return; only the taken arms compile."""
    gc = tl.minimum(g, SWIGLU_LIMIT) if SWIGLU_LIMIT is not None else g
    uc = tl.minimum(tl.maximum(u, -SWIGLU_LIMIT), SWIGLU_LIMIT) if SWIGLU_LIMIT is not None else u
    if SWIGLU_ALPHA is not None:
        sig = tl.sigmoid(gc * SWIGLU_ALPHA)
        act = gc * sig
        dact = sig + gc * SWIGLU_ALPHA * sig * (1.0 - sig)
        dg = dh * (uc + 1.0) * dact
    elif ACT_FN == "silu":
        sig = tl.sigmoid(gc)
        act = gc * sig
        dg = dh * uc * (sig + gc * sig * (1.0 - sig))
    elif ACT_FN == "relu":
        act = tl.maximum(gc, 0.0)
        dg = dh * uc * (gc > 0.0).to(tl.float32)
    else:  # gelu, exact via erf — the forward's form
        cdf = 0.5 * (1.0 + tl.erf(gc * 0.7071067811865476))
        act = gc * cdf
        dg = dh * uc * (cdf + gc * tl.exp(-0.5 * gc * gc) * 0.3989422804014327)
    du = dh * act
    if SWIGLU_LIMIT is not None:  # saturated inputs pass no gradient
        dg = tl.where(g > SWIGLU_LIMIT, 0.0, dg)
        du = tl.where(tl.abs(u) > SWIGLU_LIMIT, 0.0, du)
    return dg, du


@triton.jit
def _glu_backward_kernel(
    Z,  # (M, 2*INTER) pre-activation, gate at even columns / up at odd
    DH,  # (M, INTER) gradient w.r.t. the GLU output
    DZ,  # (M, 2*INTER) output, interleaved to match Z
    M,
    INTER,
    stride_z_m,
    stride_z_n,
    stride_dh_m,
    stride_dh_n,
    stride_dz_m,
    stride_dz_n,
    ACT_FN: tl.constexpr,
    SWIGLU_ALPHA: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_I: tl.constexpr,
):
    """Elementwise GLU backward over the interleaved layout. Gate ``j`` sits at column ``2j`` and
    up at ``2j+1``, so one tile reads both halves with a stride-2 pair of loads and writes them
    back the same way — no split, no concatenate, no materialized halves."""
    offs_m = tl.program_id(0) * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_i = tl.program_id(1) * BLOCK_SIZE_I + tl.arange(0, BLOCK_SIZE_I)
    mask = (offs_m[:, None] < M) & (offs_i[None, :] < INTER)

    z_gate = Z + offs_m[:, None] * stride_z_m + (2 * offs_i[None, :]) * stride_z_n
    g = tl.load(z_gate, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(z_gate + stride_z_n, mask=mask, other=0.0).to(tl.float32)
    dh = tl.load(
        DH + offs_m[:, None] * stride_dh_m + offs_i[None, :] * stride_dh_n,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    dg, du = _glu_grad(g, u, dh, ACT_FN, SWIGLU_ALPHA, SWIGLU_LIMIT)

    dz_gate = DZ + offs_m[:, None] * stride_dz_m + (2 * offs_i[None, :]) * stride_dz_n
    tl.store(dz_gate, dg.to(DZ.dtype.element_ty), mask=mask)
    tl.store(dz_gate + stride_dz_n, du.to(DZ.dtype.element_ty), mask=mask)


def glu_backward(
    dH: torch.Tensor,
    Z: torch.Tensor,
    act_fn: str = "silu",
    swiglu_alpha: float | None = None,
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """Gradient of the fused GLU epilogue: ``dH`` (grad w.r.t. ``H = f(Z_gate) * Z_up``) and the
    2I-wide pre-activation ``Z`` -> ``dZ``, interleaved.

    One pass over Z, no materialized halves. The GEMM that consumes ``dZ`` is then an UNGATED
    product at the doubled N extent — the forward kernel with no gate flag, because
    ``pid_n * 2BN == 2 * pid_n * BN`` — so no gated backward kernel exists or is needed."""
    assert dH.ndim == 2 and Z.ndim == 2, f"expected 2D, got {dH.shape}, {Z.shape}"
    M, INTER = dH.shape
    assert Z.shape == (M, 2 * INTER), f"Z must be (M, 2I) = {(M, 2 * INTER)}, got {tuple(Z.shape)}"
    dZ = torch.empty_like(Z)
    grid = lambda META: (  # noqa: E731
        triton.cdiv(M, META["BLOCK_SIZE_M"]),
        triton.cdiv(INTER, META["BLOCK_SIZE_I"]),
    )
    with device_context(Z.device):
        compile_time_only_triton_wrap(_glu_backward_kernel)[grid](
            Z,
            dH,
            dZ,
            M,
            INTER,
            Z.stride(0),
            Z.stride(1),
            dH.stride(0),
            dH.stride(1),
            dZ.stride(0),
            dZ.stride(1),
            ACT_FN=act_fn,
            SWIGLU_ALPHA=swiglu_alpha,
            SWIGLU_LIMIT=swiglu_limit,
            BLOCK_SIZE_M=32,
            BLOCK_SIZE_I=64,
            num_warps=4,
        )
    return dZ


@triton.jit
def _weighted_reduce_backward_kernel(
    DY,  # (num_groups, H) upstream gradient of the reduced rows
    Rows,  # (num_groups * NUM_TOP_K, H) the forward's rows, group-major
    Ids,  # (num_groups * NUM_TOP_K,) per-row id; an ``is_off_rank`` row is skipped
    Weights,  # (num_groups * NUM_TOP_K,) per-row routing weight
    NormWeight,  # (H,) fused norm weight; None folds the arm out
    NormInv,  # (num_groups * NUM_TOP_K,) the forward's per-row rsqrt
    DRows,  # (num_groups * NUM_TOP_K, H) out: gradient of the rows
    DWeights,  # (num_groups * NUM_TOP_K,) out: gradient of the routing weights
    H,
    stride_dy_m,
    stride_rows_m,
    stride_drows_m,
    NUM_TOP_K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NORM: tl.constexpr = None,
):
    """``weighted_reduce``'s backward, one program per row ``r`` of group ``g = r // NUM_TOP_K``. Both gradients share
    one reduction, ``R = sum_h dY[g] * x * factor`` (factor 1 without a norm):
    - ``dWeights[r] = inv * R``;
    - ``DRows[r] = w * dY[g] * factor * inv``, plus under a norm the term through ``inv``,
      ``-w * R * inv**3 / H * x`` (times ``factor**2`` in the input-scaled form, whose rsqrt is over ``x * factor``).
    A sentinel row's values and rsqrt are masked at the load: they were never written."""
    r = tl.program_id(0).to(tl.int64)
    kept = ~is_off_rank(tl.load(Ids + r), NUM_EXPERTS)
    weight = tl.where(kept, tl.load(Weights + r).to(tl.float32), 0.0)
    inv = 1.0
    if NORM is not None:
        inv = tl.load(NormInv + r, mask=kept, other=0.0).to(tl.float32)
    dy_row = DY + (r // NUM_TOP_K) * stride_dy_m
    acc = tl.zeros((BLOCK_H,), tl.float32)
    for h in range(0, H, BLOCK_H):
        offs_h = h + tl.arange(0, BLOCK_H)
        mask = offs_h < H
        dy = tl.load(dy_row + offs_h, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(Rows + r * stride_rows_m + offs_h, mask=mask & kept, other=0.0).to(tl.float32)
        if NORM is not None:
            x = x * norm_column_factor(NormWeight, offs_h, mask, NORM)
        acc += dy * x
    reduced = tl.sum(acc, axis=0)
    tl.store(DWeights + r, (inv * reduced).to(DWeights.dtype.element_ty))
    through_inv = -weight * reduced * inv * inv * inv / H
    for h in range(0, H, BLOCK_H):
        offs_h = h + tl.arange(0, BLOCK_H)
        mask = offs_h < H
        d_row = weight * tl.load(dy_row + offs_h, mask=mask, other=0.0).to(tl.float32)
        if NORM is not None:
            x = tl.load(Rows + r * stride_rows_m + offs_h, mask=mask & kept, other=0.0).to(tl.float32)
            factor = norm_column_factor(NormWeight, offs_h, mask, NORM)
            if NORM == "input_scaled_rms_norm":
                d_row = d_row * factor * inv + through_inv * x * factor * factor
            else:
                d_row = d_row * factor * inv + through_inv * x
        tl.store(DRows + r * stride_drows_m + offs_h, d_row.to(DRows.dtype.element_ty), mask=mask)


def _weighted_reduce_dgrad(ctx, dY, rows, top_k_index, top_k_weights, num_experts, norm, norm_inv, norm_weight):
    """Row ``t*K + k`` is token ``t``'s ``k``-th route, so each row's upstream gradient is its token's: the rows' and
    the routing weights' gradients in one pass per row (``_weighted_reduce_backward_kernel``)."""
    rows, dY = rows.contiguous(), dY.contiguous()  # the kernel walks H at unit stride
    num_rows = rows.shape[0]
    d_rows = torch.empty_like(rows)
    d_weights = torch.empty(num_rows, device=rows.device, dtype=top_k_weights.dtype)
    with device_context(rows.device):
        compile_time_only_triton_wrap(_weighted_reduce_backward_kernel)[(num_rows,)](
            dY,
            rows,
            top_k_index.reshape(-1).contiguous(),
            top_k_weights.reshape(-1).contiguous(),
            norm_weight,
            None if norm_inv is None else norm_inv.reshape(-1),
            d_rows,
            d_weights,
            rows.shape[1],
            dY.stride(0),
            rows.stride(0),
            d_rows.stride(0),
            NUM_TOP_K=top_k_index.shape[1],
            NUM_EXPERTS=num_experts,
            BLOCK_H=min(triton.next_power_of_2(rows.shape[1]), 1024),
            NORM=norm,
            num_warps=4,
        )
    return {"rows": d_rows, "top_k_weights": d_weights.view_as(top_k_weights)}


@bayesian_autotune(
    # Neither a BLOCK_SIZE_M nor a WARP_SPEC axis. One row per program (the rows are not
    # expert-sorted, so a tile cannot span them) and the reduce is FMA rather than MMA, so there is
    # no M tile to choose — and WS, which needs ``(BN if swapped else BM) >= 64`` of M work, has no
    # M operand to satisfy it. Emitting either axis would search configs that cannot compile.
    get_accelerator_autotuning_configs(tune_block_nk=True),
    ["N", "K", "S"],
    n_trials=100,
    path_anchor_axes=PATH_ANCHOR_AXES,
    finite_check_args=("C",),
    # No pruners. The smem model is fit to MMA loops — ``num_stages`` buffers of an A tile and a B
    # tile, keyed on BLOCK_SIZE_M — and this loop has neither: the activation is a ``[BN]`` vector
    # and the reduce is FMA, so there is no M dimension for it to reason about. A config that
    # genuinely will not fit raises OutOfResources, which the tuner already inf-forgives.
)
@shared_memory_jit
def dgrad_matmul_batched_kernel(
    A,  # (S, N) upstream gradient
    B,  # (E, N, K) quantized weights, K-contiguous — the forward orientation
    Bs,  # (E, N // SCALE_ROW_DIV, K // SCALE_GROUP_K) weight scales
    Bz,  # (E, N, K // SCALE_GROUP_K) integer zero points; None for a symmetric or non-integer weight
    BsGlobal,  # fp32 NVFP4 / W4A8 second-level weight scale, per tensor or per expert; folded on the accumulator
    stride_bs_global,  # expert stride of BsGlobal (0 broadcasts a scalar)
    C,  # (S, K) output gradient
    Perm,  # (E, K) act-order K orders: column j of an expert's product is stored at Perm[e, j]; None = natural
    ExpertIds,  # (S,) which expert each row routed to; an ``is_off_rank`` row (EP sentinel) gets a zero gradient
    # Shape
    S,
    N,
    K,
    num_experts,
    # Strides
    stride_a_m,
    stride_a_n,
    stride_b_e,
    stride_b_n,
    stride_b_k,
    stride_bs_e,
    stride_bs_n,
    stride_bs_k,
    scale_cols4,  # SWIZZLE_32_4_4 scales: 4-group chunks per 128-row block (unread when affine)
    stride_bz_e,
    stride_bz_n,
    stride_bz_k,
    stride_perm_e,
    stride_c_m,
    stride_c_k,
    # Format
    SCALE_GROUP_K: tl.constexpr,
    SCALE_ROW_DIV: tl.constexpr,
    WEIGHT_VALUES_PER_BYTE: tl.constexpr,
    # Meta-parameters
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    INT_BITS: tl.constexpr = 0,  # integer weight width; 0: E2M1 / E4M3 / full-precision weight
    SWIZZLED_SCALES: tl.constexpr = False,  # the scales are the forward's SWIZZLE_32_4_4 artifact, read in place
):
    """Batched dgrad: ``dX[s] = dY[s] @ B[ExpertIds[s]]``.

    Unlike the grouped form the rows are NOT expert-sorted — each row names its own expert — so a
    tile must cover one expert. ``BLOCK_SIZE_M`` is pinned to 1 by the wrapper for that reason,
    which is also the shape the batched forward runs at."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    row_ok = pid_m < S
    expert_id = tl.load(ExpertIds + pid_m, mask=row_ok, other=0).to(tl.int64)
    kept = ~is_off_rank(expert_id, num_experts)  # a sentinel names no local weight: no loop, a zero row
    expert_id = tl.where(kept, expert_id, 0)

    offs_k = pid_k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
    offs_kb = tl.minimum(
        pid_k * (BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE) + tl.arange(0, BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE),
        K // WEIGHT_VALUES_PER_BYTE - 1,
    )
    offs_kg = _dgrad_scale_cols(pid_k, K, BLOCK_SIZE_K, SCALE_GROUP_K)
    b_base = B + expert_id * stride_b_e

    # CUDA-core FMA reduce, NOT tl.dot: one row per program is an M=1 GEVM, and feeding the MMA a
    # broadcast [1, BN] operand runs it emulated at a fraction of peak. The forward reaches the same
    # conclusion for its decode path (``mx_weight_only_scalar_swapped``) — the scalar arm wins at
    # M=1 and the tuner picks it there. Same reduction, no MMA, no padded M dimension.
    accumulator = tl.zeros((BLOCK_SIZE_K,), dtype=tl.float32)
    for n in tl.range(0, tl.where(kept, tl.cdiv(N, BLOCK_SIZE_N), 0)):
        offs_n = n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        dy = tl.load(
            A + pid_m * stride_a_m + offs_n * stride_a_n,
            mask=row_ok & (offs_n < N),
            other=0.0,
        ).to(tl.float32)
        offs_nc = tl.minimum(offs_n, N - 1)  # clamp: dy is already zeroed past N
        w = tl.load(b_base + offs_nc[:, None] * stride_b_n + offs_kb[None, :] * stride_b_k)
        if SWIZZLED_SCALES:
            w_scale = tl.load(
                Bs
                + expert_id * stride_bs_e
                + swizzled_scale_offsets(offs_nc // 128, offs_nc % 128, offs_kg, scale_cols4)
            )
        else:
            w_scale = (
                tl.load(
                    Bs
                    + expert_id * stride_bs_e
                    + (offs_nc[:, None] // SCALE_ROW_DIV) * stride_bs_n
                    + offs_kg[None, :] * stride_bs_k
                )
                if Bs is not None
                else None
            )
        if INT_BITS:
            w_zero = (
                tl.load(Bz + expert_id * stride_bz_e + offs_nc[:, None] * stride_bz_n + offs_kg[None, :] * stride_bz_k)
                if Bz is not None
                else None
            )
            divisor = tl.load(BsGlobal + expert_id * stride_bs_global) if BsGlobal is not None else None
            wdeq = _dgrad_int_tile(
                w, w_scale, w_zero, divisor, BLOCK_SIZE_K, SCALE_GROUP_K, INT_BITS, A.dtype.element_ty
            ).to(tl.float32)
        else:
            wdeq = _dgrad_weight_tile(w, w_scale, BLOCK_SIZE_N, BLOCK_SIZE_K, SCALE_GROUP_K, tl.float32)
        accumulator += tl.sum(dy[:, None] * wdeq, axis=0)
    if BsGlobal is not None:  # the second-level scale, this row's expert
        accumulator = accumulator * tl.load(BsGlobal + expert_id * stride_bs_global)
    k_mask = row_ok & (offs_k < K)
    cols = tl.load(Perm + expert_id * stride_perm_e + offs_k, mask=k_mask, other=0) if Perm is not None else offs_k
    tl.store(C + pid_m * stride_c_m + cols * stride_c_k, accumulator.to(C.dtype.element_ty), mask=k_mask)


@compile_time_only_triton_op(add_op_namespace_prefix("dgrad_matmul_batched"), mutates_args=())
def dgrad_matmul_batched(
    dY: torch.Tensor,
    W: torch.Tensor,
    Ws: torch.Tensor,
    expert_ids: torch.Tensor,
    scale_group_k: int,
    scale_row_div: int,
    output_dtype: torch.dtype | None = None,
    w_global_scale: torch.Tensor | None = None,
    w_zero: torch.Tensor | None = None,
    perm: torch.Tensor | None = None,
    int_bits: int = 0,
) -> torch.Tensor:
    """``dX[s] = dY[s] @ W[expert_ids[s]]`` — the batched (per-row expert) counterpart of
    ``dgrad_matmul_grouped``. Registered because the batched experts forward is a SELECTABLE
    dispatch in transformers, not a decode-only path: without this, finetuning against it
    silently produces no gradient."""
    assert dY.ndim == 2 and W.ndim == 3, f"expected (S,N) and (E,N,K), got {dY.shape}, {W.shape}"
    S, N = dY.shape
    values_per_byte = 32 // int_bits if int_bits else {torch.uint8: 2, torch.uint32: 8}.get(W.dtype, 1)
    K = W.shape[2] * values_per_byte
    assert W.shape[1] == N, f"weight N {W.shape[1]} != dY's N {N}"

    dX = torch.empty(S, K, device=dY.device, dtype=output_dtype or dY.dtype)
    grid = lambda META: (S, triton.cdiv(K, META["BLOCK_SIZE_K"]))  # noqa: E731
    with device_context(dY.device):
        compile_time_only_triton_wrap(dgrad_matmul_batched_kernel)[grid](
            dY,
            W,
            Ws,
            w_zero,
            w_global_scale,
            global_scale_stride(w_global_scale),
            dX,
            perm,
            expert_ids,
            S,
            N,
            K,
            W.shape[0],
            dY.stride(0),
            dY.stride(1),
            W.stride(0),
            W.stride(1),
            W.stride(2),
            *_scale_strides(Ws, 3),
            Ws.shape[2] if Ws is not None and Ws.ndim == 5 else 0,
            *_scale_strides(w_zero, 3),
            perm.stride(0) if perm is not None else 0,
            dX.stride(0),
            dX.stride(1),
            SCALE_GROUP_K=scale_group_k,
            SCALE_ROW_DIV=scale_row_div,
            WEIGHT_VALUES_PER_BYTE=values_per_byte,
            INT_BITS=int_bits,
            SWIZZLED_SCALES=Ws is not None and Ws.ndim == 5,
        )
    return dX


# ── gradient products, per format family ─────────────────────────────────────────
# What each format's dgrad actually computes. ``backward.py`` holds only the table saying which
# op gets which of these — compute lives here, attachment lives there.


def _scale_strides(Ws, ndim):
    """The scale grid's strides, zeros for a full-precision weight (no grid). A SWIZZLE_32_4_4 artifact keeps only its
    expert stride: the kernels address its rows through ``swizzled_scale_offsets``."""
    if Ws is None:
        return (0,) * ndim
    if Ws.ndim == 5:
        return (Ws.stride(0), 0, 0)[3 - ndim :]
    return Ws.stride()


def _dgrad_operands(W, Ws):
    """``(W, Ws, scale_group_k, scale_row_div)`` as the dgrad kernels read them:
    - packed E2M1 and UE8M0 as ``uint8`` bytes (UE8M0 decoded as floats is off by orders of magnitude);
    - a SWIZZLE_32_4_4 artifact back on the affine grid (group 16 for NVFP4's E4M3 scales, else 32);
    - one scale per tensor, expert or output row as a stride-0 view of the group-32 grid it equals;
    - the divisors read off the grid's shape, so MX group-32 and NVFP4 group-16 need no naming here;
    - a full-precision weight with no grid, its divisors only satisfying the tile rules."""
    if Ws is None:
        return W, None, 32, 1
    values_per_byte = 2 if W.dtype in (torch.int8, torch.uint8) else 1
    grid = (*W.shape[:-1], W.shape[-1] * values_per_byte // 32)
    if Ws.numel() == 1:
        Ws = Ws.reshape([1] * len(grid)).expand(grid)
    elif W.ndim == 3 and Ws.numel() == W.shape[0]:
        Ws = Ws.reshape(-1, 1, 1).expand(grid)
    elif Ws.shape[-1] == 1:  # row-wise
        Ws = Ws.reshape(*W.shape[:-1], 1).expand(grid)
    elif Ws.ndim == 5:  # the swizzled artifact, read in place: no per-backward unswizzle of every expert's scales
        group = 16 if Ws.dtype == torch.float8_e4m3fn else 32
        if values_per_byte == 2 and is_blackwell() and W.shape[-1] % 4 == 0:
            W = W.view(torch.uint8).view(torch.uint32)
        return W.view(torch.uint8) if W.dtype == torch.int8 else W, ue8m0_as_uint8(Ws), group, 1
    if values_per_byte == 2 and is_blackwell() and W.shape[-1] % 4 == 0:
        W = W.view(torch.uint8).view(torch.uint32)  # eight values a word, decoded a word at a time
    elif W.dtype == torch.int8:
        W = W.view(torch.uint8)
    Ws = ue8m0_as_uint8(Ws)
    return W, Ws, grid[-1] * 32 // Ws.shape[-1], max(W.shape[-2] // Ws.shape[-2], 1)


def _token_sum(routed_rows, ctx):
    """Each token's gradient from its token-major routed rows ``(T * top_k, K)``: a contiguous fp32 top_k sum, no
    atomics."""
    return routed_rows.view(ctx.a_rows, -1, routed_rows.shape[1]).sum(1, dtype=torch.float32).to(ctx.a_dtype)


def _operands(ctx, B, Bs, num_experts, b_global_scale=None, b_zero=None, b_perm=None, b_scale2=None):
    """``(W, Ws, scale_group_k, scale_row_div, kwargs)`` for a dgrad kernel launch:
    - integer words as stored, decoded in registers to the value the forward multiplies by (zero points, group or
      per-channel scales, act-order columns stored back through ``b_perm``, ModelOpt W4A8's E4M3 rounding against
      ``b_scale2``), the bit width read off the word count against the input's K;
    - every other format through ``_dgrad_operands``, the NVFP4 second-level global folded on the accumulator."""
    if B.dtype in INT_WEIGHT_DTYPES:
        return (
            B,
            Bs,
            ctx.a_cols // Bs.shape[-1],
            1,
            dict(
                w_zero=b_zero,
                perm=b_perm,
                w_global_scale=normalize_global_scale(b_scale2, num_experts),
                int_bits=32 // (ctx.a_cols // B.shape[-1]),
            ),
        )
    W, Ws, group, row_div = _dgrad_operands(B, Bs)
    return W, Ws, group, row_div, dict(w_global_scale=normalize_global_scale(b_global_scale, num_experts))


def _ungated_scale_rows(Bs, rows):
    """A gate|up weight's block-scale grid as the ungated ``rows``-row product over it reads it, one scale row per
    weight row. Checkpoints quantize gate and up apart and interleave their rows and scale blocks, so the forward maps
    row ``r`` to scale row ``2 * ((r // 2) // block) + r % 2`` (``weight_scale_rows``), not ``r // block``. A grid
    already per row (MX, NVFP4, INT, row-wise), per tensor or swizzled is returned as is."""
    if Bs is None or Bs.ndim not in (2, 3) or Bs.shape[-2] in (1, rows):
        return Bs
    block = rows // Bs.shape[-2]
    r = torch.arange(rows, device=Bs.device)
    return Bs.index_select(-2, 2 * ((r // 2) // block) + r % 2)


def _dgrad_2d(ctx, dY, B, Bs, **quant):
    """dA on the dgrad kernel (``dgrad_matmul_2d``): contract N against the forward-oriented tile decoded in
    registers."""
    W, Ws, group, row_div, kwargs = _operands(ctx, B, Bs, 1, **quant)
    return dgrad_matmul_2d(dY.contiguous(), W, Ws, group, row_div, output_dtype=ctx.a_dtype, **kwargs)


def _dgrad_full_precision_2d(ctx, dY, B):
    """dA for an unquantized weight: ``dY @ B``."""
    return (dY.to(B.dtype) @ B).to(ctx.a_dtype)


def _grouped_dgrad(ctx, dY, B, expert_start, Bs=None, gather_idx=None, scatter_idx=None, routed_idx=None, **quant):
    """Routed dA for every format: the grouped dgrad kernel contracts N against the forward-oriented weight tile,
    decoded in registers, and turns the forward's maps around itself."""
    W, Ws, group, row_div, kwargs = _operands(ctx, B, Bs, B.shape[0], **quant)
    return dgrad_matmul_grouped(
        dY.contiguous(),
        W,
        Ws,
        expert_start,
        group,
        row_div,
        gather_idx=gather_idx,
        scatter_idx=scatter_idx,
        output_dtype=ctx.a_dtype,
        num_input_rows=ctx.a_rows,
        routed_idx=routed_idx,
        **kwargs,
    )


def _batched_dgrad(ctx, dY, B, expert_ids, Bs=None, scatter_idx=None, **quant):
    """Per-row-expert dA, one GEVM per routed row (``dgrad_matmul_batched``) on the forward-oriented weight tile:
    routed row ``r`` reads ``dY`` at its forward destination, and a launch reading one row per token (the gate|up on
    the unexpanded hidden) sums each token's top_k rows."""
    summed = expert_ids.shape[0] != ctx.a_rows
    W, Ws, group, row_div, kwargs = _operands(ctx, B, Bs, B.shape[0], **quant)
    if scatter_idx is not None:
        dY = dY.index_select(0, scatter_idx)
    rows = dgrad_matmul_batched(
        dY.contiguous(),
        W,
        Ws,
        expert_ids,
        group,
        row_div,
        output_dtype=torch.float32 if summed else ctx.a_dtype,
        **kwargs,
    )
    return _token_sum(rows, ctx) if summed else rows


def _with_input_transform(dgrad):
    """``dgrad`` for an op that may transform its input before the GEMM:
    - ``a_pre_quant_scale`` (AWQ / ModelOpt smoothing, ``A * s`` before quantizing): ``dA = dgrad ⊙ s``; a per-expert
      scale would apply per routed row before the token sum, which is not implemented;
    - SVDQuant's low-rank correction: an inference-only recipe, refused."""

    def wrapped(ctx, dY, a_pre_quant_scale=None, svdquant_lora_a=None, **kwargs):
        if svdquant_lora_a is not None:
            raise NotImplementedError("no backward for SVDQuant: it is an inference-only recipe")
        dA = dgrad(ctx, dY, **kwargs)
        if a_pre_quant_scale is None:
            return dA
        if a_pre_quant_scale.numel() != dA.shape[-1]:
            raise NotImplementedError("no backward for a per-expert pre-quant scale")
        return (dA.float() * a_pre_quant_scale.float().reshape(-1)).to(dA.dtype)

    return wrapped


__all__: list[str] = []


def _register(op, reads, dgrad):
    """Attach ``dgrad`` to ``op``. It receives ``ctx``, the output gradient and the ``reads`` parameters by name, and
    returns the first input's gradient, or ``{name: gradient}`` for several inputs. Every other input stays frozen,
    and asking it for a gradient raises: weights and scales take none (a quantized tensor cannot be an autograd leaf),
    and neither do biases or norm weights.
    A fused GLU (``gate`` with an ``act_fn``) differentiates through ``glu_backward`` at its saved pre-activation (the
    op's last output under ``save_pre_activation``, set by the dispatchers whenever the input takes a gradient), the
    resulting ``(rows, 2N)`` gradient then an ungated product over the 2N-row gate|up weight."""
    names = list(inspect.signature(op).parameters)

    def setup_context(ctx, inputs, output):
        bound = dict(zip(names, inputs))
        ctx.fused_glu = bool(bound.get("gate")) and bound.get("act_fn") is not None
        ctx.glu = (bound.get("act_fn"), bound.get("swiglu_alpha"), bound.get("swiglu_limit"))
        values = {name: bound.get(name) for name in reads}
        if ctx.fused_glu and bound.get("save_pre_activation"):
            values["pre_activation"] = output[-1]
        ctx.set_materialize_grads(False)  # only the primary output's gradient is read
        ctx.tensor_names = [name for name, value in values.items() if isinstance(value, torch.Tensor)]
        ctx.save_for_backward(*(values[name] for name in ctx.tensor_names))
        ctx.config = {name: value for name, value in values.items() if name not in ctx.tensor_names}
        # a gathered launch's rows sum back to its source rows, a different count from the routed rows it consumed
        ctx.a_dtype, ctx.a_rows, ctx.a_cols = inputs[0].dtype, inputs[0].shape[0], inputs[0].shape[-1]

    def backward(ctx, *grads):
        # `needs_input_grad` is sized to the args as invoked plus torch's trailing metadata slot
        n_grads = len(ctx.needs_input_grad)
        dY = grads[0]
        while isinstance(dY, (list, tuple)):  # the ops return list[Tensor]
            dY = dY[0]
        if dY is None or not any(ctx.needs_input_grad):
            return (None,) * n_grads
        saved = dict(zip(ctx.tensor_names, ctx.saved_tensors))
        pre_activation = saved.pop("pre_activation", None)
        if ctx.fused_glu:
            if pre_activation is None:
                raise NotImplementedError(f"{op.__name__}: a fused GLU's gradient needs save_pre_activation=True")
            dY = glu_backward(dY.reshape(pre_activation.shape[0], -1).contiguous(), pre_activation, *ctx.glu)
            if "Bs" in saved:
                saved["Bs"] = _ungated_scale_rows(saved["Bs"], pre_activation.shape[1])
        computed = dgrad(ctx, dY, **saved, **ctx.config)
        if not isinstance(computed, dict):
            computed = {names[0]: computed}
        out = [computed.get(name) if needed else None for name, needed in zip(names, ctx.needs_input_grad)]
        for name, needed, grad in zip(names, ctx.needs_input_grad, out):
            if needed and grad is None:
                raise NotImplementedError(f"{op.__name__}: no gradient for {name!r}, which the backward keeps frozen")
        return (*out, *(None,) * (n_grads - len(out)))

    torch.library.register_autograd(add_op_namespace_prefix(op.__name__), backward, setup_context=setup_context)


_GROUPED = ("B", "Bs", "expert_start", "gather_idx", "scatter_idx", "routed_idx")
# 2D: every format on the dgrad kernel, which contracts N against the forward-oriented tile, so a scale bound to
# blocks, output rows or K-groups decodes as stored.
for _op in (
    matmul.w8a8_block_dynamic_fp8_matmul,
    matmul.w8a8_block_static_fp8_matmul,
    matmul.w8a8_tensor_dynamic_fp8_matmul,
):
    _register(_op, ("B", "Bs"), _dgrad_2d)
_register(
    matmul.mx_dynamic_matmul,
    ("B", "Bs", "b_global_scale", "a_pre_quant_scale", "svdquant_lora_a"),
    _with_input_transform(_dgrad_2d),
)
_register(matmul.mx_weight_only_matmul_2d, ("B", "Bs", "b_global_scale"), _dgrad_2d)
_register(matmul.block_fp8_weight_only_matmul_2d, ("B", "Bs"), _dgrad_2d)
_register(
    matmul.int_weight_only_matmul_2d,
    ("B", "Bs", "b_zero", "b_perm", "b_scale2", "a_pre_quant_scale"),
    _with_input_transform(_dgrad_2d),
)
_register(matmul.full_precision_matmul_2d, ("B",), _dgrad_full_precision_2d)
# grouped: every format on the grouped dgrad kernel
for _op in (
    grouped.w8a8_block_dynamic_fp8_matmul_grouped,
    grouped.w8a8_block_static_fp8_matmul_grouped,
    grouped.w8a8_tensor_dynamic_fp8_matmul_grouped,
    grouped.full_precision_matmul_grouped,
):
    _register(_op, _GROUPED, _grouped_dgrad)
_register(
    grouped.mx_dynamic_matmul_grouped,
    (*_GROUPED, "b_global_scale", "a_pre_quant_scale"),
    _with_input_transform(_grouped_dgrad),
)
_register(grouped.mx_weight_only_matmul_grouped, (*_GROUPED, "b_global_scale"), _grouped_dgrad)
_register(grouped.block_fp8_weight_only_matmul_grouped, _GROUPED, _grouped_dgrad)
_INT = ("b_zero", "b_perm", "b_scale2", "a_pre_quant_scale")
_register(grouped.int_weight_only_matmul_grouped, (*_GROUPED, *_INT), _with_input_transform(_grouped_dgrad))
# batched: the batched experts forward is a selectable dispatch in transformers, not a decode-only path
_BATCHED = ("B", "Bs", "expert_ids", "scatter_idx", "b_global_scale")
for _op in (
    batched.w8a8_block_dynamic_fp8_matmul_batched,
    batched.w8a8_block_static_fp8_matmul_batched,
    batched.w8a8_tensor_dynamic_fp8_matmul_batched,
    batched.mx_weight_only_matmul_batched,
    batched.block_fp8_weight_only_matmul_batched,
    batched.full_precision_matmul_batched,
):
    _register(_op, _BATCHED, _batched_dgrad)
_register(batched.mx_dynamic_matmul_batched, (*_BATCHED, "a_pre_quant_scale"), _with_input_transform(_batched_dgrad))
_register(
    batched.int_weight_only_matmul_batched,
    ("B", "Bs", "expert_ids", "scatter_idx", *_INT),
    _with_input_transform(_batched_dgrad),
)

# routing-weighted top-k reduce: the rows' and the routing weights' gradients
_register(
    moe.weighted_reduce,
    ("rows", "top_k_index", "top_k_weights", "num_experts", "norm", "norm_inv", "norm_weight"),
    _weighted_reduce_dgrad,
)
