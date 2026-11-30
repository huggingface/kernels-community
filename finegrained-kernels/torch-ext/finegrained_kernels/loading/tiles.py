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

from .scales import (
    dequant_block_fp8_weight_tile,
    load_block_fp8_act_tile,
    load_mx_act_tile,
    load_swizzled_scale,
    load_swizzled_scale_tile,
    load_weight_scale_tile,
)

# A-sub-tile byte budget for the 1-byte-activation grouped-swizzle depth cap (see
# swizzle_offsets): the co-scheduled rows' A tile per K-step (depth*BM*BK bytes) must stay
# L2-hot to reuse, and past this it thrashes and the win collapses. ~512KB is a wave
# reuse-window, NOT gross L2 (0.4% of the B200's 132MB) — a B200 measurement (2026-07-16), so
# RE-MEASURE per device. Packed fp4 bypasses this (full grouping wins; see swizzle_offsets).
SWIZZLE_GROUP_A_BYTES = tl.constexpr(524288)


@triton.jit
def output_tile_range(M, N, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, PERSISTENT: tl.constexpr):
    """The ``(start, end, step)`` output-tile ids this program covers, for ``swizzle_offsets(tile_id=)``:
    its own tile on the ``(cdiv(M, BM), cdiv(N, BN))`` grid, or, persistent, a grid-stride over every tile."""
    num_m_tiles = tl.cdiv(M, BLOCK_SIZE_M)
    if PERSISTENT:
        return tl.program_id(0), num_m_tiles * tl.cdiv(N, BLOCK_SIZE_N), tl.num_programs(0)
    tile = tl.program_id(1) * num_m_tiles + tl.program_id(0)
    return tile, tile + 1, 1


@triton.jit
def swizzle_offsets(
    M,
    N,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    WEIGHT_VALUES_PER_BYTE: tl.constexpr = 1,
    GATE: tl.constexpr = False,
    SINGLE_M_TILE: tl.constexpr = False,
    tile_id=None,
    GROUP_SIZE_M: tl.constexpr = None,
):
    """2D-grid tile scheduling shared by the kernels below: grouped-swizzle the
    ``(pid_m, pid_n)`` program ids for L2 locality on B, then build the operand offset
    vectors. Returns ``(pid_m, pid_n, offs_am, offs_bn, offs_k)`` — the swizzled ids
    (reused by the output store) and the bounded row/col offsets plus the K range.

    ``offs_bn`` is the WEIGHT-side row range: under ``GATE`` the doubled span
    ``[2*pid_n*BN, 2*(pid_n+1)*BN)`` over ``2N`` weight rows. The grid is sized by the OUTPUT tiles.

    The swizzle keeps the B (weight) column-tile L2-hot while the co-scheduled rows reuse it,
    so the depth cap is set by the WEIGHT footprint, capped at ``min(num_pid_m, .)``. With
    1-byte weights the reuse thrashes past ~512KB (a hard cliff): the growing rival is the
    rows' A sub-tile per K-step (``depth * BM * BK`` bytes), so ``SWIZZLE_GROUP_A_BYTES //
    (BM * BK)`` — MEASURED on B200 (2026-07-16), bd BK128->32 (cliffs at 64), MX BK256->16,
    BM64->64 (g*BM*BK ~512KB across BM and BK; BN-independent). Packed-fp4 weights
    (``WEIGHT_VALUES_PER_BYTE==2``) halve that hot set, so it never thrashes and full grouping
    wins outright (monotone, no cliff — measured for both W4A4 and W4A8, i.e. weight-driven not
    activation-driven). Uses an EXPLICIT grouped swizzle (linearize the 2D program ids, then
    group), NOT ``tl.swizzle2d`` (which degrades with group depth, -3pp+ MFU at depth 32). Same
    grid launch, same result set — only the program-id -> tile mapping changes. A tuned
    ``GROUP_SIZE_M`` replaces the depth rule."""
    if SINGLE_M_TILE:
        # Grouped ordering is the identity when every row fits in one tile.
        pid_m = 0
        pid_n = tl.program_id(axis=1)
    else:
        num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
        num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
        pid = tl.program_id(axis=1) * num_pid_m + tl.program_id(axis=0) if tile_id is None else tile_id
        if GROUP_SIZE_M is not None:
            max_group = GROUP_SIZE_M
        elif WEIGHT_VALUES_PER_BYTE == 2:
            max_group = num_pid_m
        else:
            max_group = SWIZZLE_GROUP_A_BYTES // (BLOCK_SIZE_M * BLOCK_SIZE_K)
        num_pid_in_group = max_group * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * max_group
        group_size_m = min(num_pid_m - first_pid_m, max_group)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
    WEIGHT_ROWS: tl.constexpr = 2 * BLOCK_SIZE_N if GATE else BLOCK_SIZE_N
    offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_bn = pid_n * WEIGHT_ROWS + tl.arange(0, WEIGHT_ROWS)
    if SINGLE_M_TILE:
        # Unused tail lanes can reuse the last valid index; output stores mask them.
        offs_am = tl.minimum(offs_am, M - 1)
        offs_bn = tl.minimum(offs_bn, (2 * N if GATE else N) - 1)
    else:
        offs_am %= M
        offs_bn %= 2 * N if GATE else N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    return pid_m, pid_n, offs_am, offs_bn, offs_k


@triton.jit
def operand_tile_descriptor(
    HostDescriptor,
    W,
    N,
    K,
    stride_n,
    stride_k,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr,
    GATE: tl.constexpr = False,
):
    """Resolve one operand's tile descriptor once per program (weight OR activation — the bd 2D
    and grouped kernels call it for both): the host-built TMA descriptor as passed, a device-built
    in-kernel tensormap, or 0 under "pointer" (never read — the constexpr branch folds it out of
    ``load_weight_tile``). The box is always 2D, so a grouped caller passes ``W`` already advanced
    to one expert's slab and loads it as ``B_DESCRIPTOR_IS_2D``. Single return — only the taken
    branch compiles."""
    if B_MEMORY_MODE == "host_descriptor":
        descriptor = HostDescriptor
    elif B_MEMORY_MODE == "device_descriptor":
        # under GATE the operand is the (2N, K) gate|up weight and a tile is a contiguous 2*BN
        # row span of it, so both the tensor extent and the box double
        descriptor = tl.make_tensor_descriptor(
            W,
            shape=((2 * N) if GATE else N, K),
            strides=(stride_n, stride_k),
            block_shape=((2 * BLOCK_SIZE_N) if GATE else BLOCK_SIZE_N, BLOCK_SIZE_K),
        )
    else:  # pointer
        descriptor = 0
    return descriptor


@triton.jit
def load_grouped_act_tile(
    a_ptrs,
    a_descriptor,
    m_start,
    ka_off,
    row_mask,
    gather_rows,
    A_MEMORY_MODE: tl.constexpr,
    A_GATHER: tl.constexpr = False,
):
    """A plain (scale-less) grouped activation K-tile: the masked pointer load, or —
    under the descriptor arm — sm_100 tma gather4 over the tile's ARBITRARY source rows
    (gathered launches; padded rows read row 0 and are store-masked) or the ``[BM, BK]``
    box at the tile's contiguous sorted-row start (no-gather launches; tail rows past
    the tensor clamp to zero). ``row_mask`` None loads the pointer tile maskless (the
    %-wrapped 2D fast path). Single return — only the taken arm compiles."""
    if A_MEMORY_MODE == "pointer":
        if row_mask is None:
            a = tl.load(a_ptrs)
        else:
            a = tl.load(a_ptrs, mask=row_mask[:, None], other=0.0)
    elif A_GATHER:
        a = a_descriptor.gather(gather_rows, ka_off)
    else:
        a = a_descriptor.load([m_start, ka_off])
    return a


@triton.jit
def load_grouped_weight_tile(
    w_ptrs,
    w_descriptor,
    row0,
    n_off,
    kb_off,
    BLOCK_SIZE_N: tl.constexpr,
    KB: tl.constexpr,
    GATE: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr,
    SWAP_AB: tl.constexpr = False,
    B_DESCRIPTOR_IS_2D: tl.constexpr = False,
):
    """One K-major (optionally gate|up-stacked) MX weight K-tile for the grouped / batched loop:
    the explicit-pointer tile flattened to the ``[KB, (2|1)*BN]`` rhs (or, under ``SWAP_AB``, the
    ``[(2|1)*BN, KB]`` rows-major lhs — the batched-decode orientation), or the ``[(2|1), BN, KB]``
    descriptor box over the ``(E, 2N|N, K_bytes)`` weight view, reshaped to ``[(2|1)*BN, KB]`` and, unless
    ``SWAP_AB`` (rows-major, as the int4 tiles always are), transposed to the same form.
    ``B_DESCRIPTOR_IS_2D`` is the box's RANK, which ``B_MEMORY_MODE`` does not imply: it says the
    caller resolved a 2D box over ONE expert's slab (base already advanced by the expert stride)
    rather than a 3D box over the stack, so the expert axis is gone from both the shape and the
    offsets and no reshape is needed — the in-kernel descriptor build the TMA-less backends take,
    since a device-built 3D box silently drops its outermost offset there. The other grouped
    callers still hand in host-built 3D boxes under that same mode. Single return — only the taken
    arm compiles; the caller advances ``w_ptrs`` and passes the box offsets either way."""
    if B_MEMORY_MODE == "pointer":
        w = tl.load(w_ptrs)
    else:
        if B_DESCRIPTOR_IS_2D:
            w = w_descriptor.load([n_off, kb_off])
        else:
            w = tl.reshape(w_descriptor.load([row0, n_off, kb_off]), ((2 if GATE else 1) * BLOCK_SIZE_N, KB))
        if not SWAP_AB:
            w = tl.trans(w)
    return w


@triton.jit
def load_weight_tile(w_ptrs, w_descriptor, row_off, k_off, B_MEMORY_MODE: tl.constexpr, SWAP_AB: tl.constexpr = False):
    """One weight K-tile. Descriptor modes load the ``(BN, BK)`` box at ``(row_off, k_off)``
    and, in the natural orientation, transpose it once to the ``(BK, BN)`` K-major rhs the
    pointer arm builds directly (``SWAP_AB`` keeps the box as-is: the weight rows then sit in
    the MMA M dim). Pointer mode loads the explicit tile in whatever orientation ``w_ptrs``
    was built with. Single return — only the taken branch compiles."""
    if B_MEMORY_MODE == "pointer":
        w = tl.load(w_ptrs)
    else:
        w = w_descriptor.load([row_off, k_off])
        if not SWAP_AB:
            w = tl.trans(w)
    return w


@triton.jit
def matmul_weight_ptrs(
    B,
    offs_n,
    offs_k,
    stride_b_n,
    stride_b_k,
    B_MEMORY_MODE: tl.constexpr,
    SWAP_AB: tl.constexpr = False,
):
    """Prologue weight-tile pointers via ``operand_tile_ptrs`` (which folds the
    descriptor-vs-pointer arm); ``offs_n`` carries the gate|up span."""
    return operand_tile_ptrs(B, offs_n, offs_k, stride_b_n, stride_b_k, B_MEMORY_MODE, SWAP_AB)


@triton.jit
def load_act_mx(
    a_ptrs,
    as_ptrs,
    as_global,
    as_global_row,
    value_mask,
    scale_mask,
    a_descriptor,
    m_off,
    k_off,
    as_descriptor,
    as_ptr,
    gather_rows,
    stride_as_m,
    pid_m,
    k,
    M,
    K,
    A_MEMORY_MODE: tl.constexpr,
    A_GATHER: tl.constexpr,
    GROUPED: tl.constexpr,
    SWIZZLED_SCALES: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    ACTIVATION_FORMAT: tl.constexpr,
):
    """MX activation tile + scale. Offline-quantized A under a swizzled weight -> pre-swizzled
    SWIZZLE_32_4_4 scale (tcgen05 fast path); grouped -> gathered per-(row, K-group) affine scale off
    the source-order ``As``; else (2D / decode raw A) -> ``load_mx_act_tile`` inline-quant / in-register.
    Raw bf16 A stays in-register affine even under a swizzled weight (the dot_scaled mix is fine)."""
    SCALE_COLS: tl.constexpr = BLOCK_SIZE_K // SCALE_GROUP_K
    A_OFFLINE: tl.constexpr = a_ptrs.dtype.element_ty == tl.float8e4nv or a_ptrs.dtype.element_ty == tl.uint8
    if SWIZZLED_SCALES and A_OFFLINE:  # pre-swizzled SWIZZLE_32_4_4 scale (tcgen05 fast path)
        a = load_grouped_act_tile(a_ptrs, a_descriptor, m_off, k_off, value_mask, gather_rows, A_MEMORY_MODE, A_GATHER)
        a_s = load_swizzled_scale_tile(
            as_descriptor, as_ptr, 0, pid_m, k, M, K, BLOCK_SIZE_M, SCALE_COLS, SCALE_GROUP_K
        )
    elif GROUPED:  # gathered per-(row, K-group) affine scale off the row-major source-order As
        a = load_grouped_act_tile(a_ptrs, a_descriptor, m_off, k_off, value_mask, gather_rows, A_MEMORY_MODE, A_GATHER)
        offs_sf = k * SCALE_COLS + tl.arange(0, SCALE_COLS)
        a_s = tl.load(
            as_ptrs + gather_rows[:, None] * stride_as_m + offs_sf[None, :],
            mask=scale_mask[:, None],
            other=0.0,
        )
    else:  # 2D / decode: inline-quant affine or in-register scale
        a, a_s = load_mx_act_tile(
            a_ptrs,
            as_ptrs,
            as_global,
            as_global_row,
            scale_mask,
            a_descriptor,
            m_off,
            k_off,
            0,
            BLOCK_SIZE_M,
            BLOCK_SIZE_K,
            SCALE_GROUP_K,
            A_MEMORY_MODE,
            FORMAT=ACTIVATION_FORMAT,
        )
    return a, a_s


@triton.jit
def load_act_block_dynamic(
    a_ptrs,
    as_ptrs,
    value_mask,
    scale_mask,
    a_descriptor,
    m_off,
    k_off,
    gather_rows,
    k,
    A_MEMORY_MODE: tl.constexpr,
    A_GATHER: tl.constexpr,
    GROUPED: tl.constexpr,
    SWAP_AB: tl.constexpr,
):
    """block_dynamic activation tile + per-row per-K-block scale. Grouped: gathered value + the scale
    read contiguously at ``As + k``; else ``load_block_fp8_act_tile`` (swap-aware, inline-quant 2D)."""
    if GROUPED:  # gathered value + per-row per-K-block scale read contiguously at As + k
        a = load_grouped_act_tile(a_ptrs, a_descriptor, m_off, k_off, value_mask, gather_rows, A_MEMORY_MODE, A_GATHER)
        a_s = tl.load(as_ptrs + k, mask=scale_mask, other=0.0)
    else:
        a, a_s = load_block_fp8_act_tile(
            a_ptrs, as_ptrs, a_descriptor, m_off, k_off, A_MEMORY_MODE, scale_mask, SWAP_AB
        )
    return a, a_s


@triton.jit
def load_act_static(
    a_ptrs,
    a_descriptor,
    m_off,
    k_off,
    value_mask,
    gather_rows,
    a_s_static,
    A_MEMORY_MODE: tl.constexpr,
    A_GATHER: tl.constexpr,
):
    """static activation tile, through the same tile load in every memory mode: a pre-quantized
    fp8 A is the rows-major MMA lhs as-is, raw bf16/fp16 is quantized in register against
    ``a_s_static``. The raw arm is what a PER-EXPERT scale needs: one row can be routed to
    several experts whose calibrated scales differ, so it has no single pre-quantized form. Its
    own load would have to repeat the tile loader's masking and descriptor arms — a bare
    pointer load reads past the tensor on a grouped tail tile. ``a_s`` = the values (the scale
    is folded post-loop)."""
    a = load_grouped_act_tile(a_ptrs, a_descriptor, m_off, k_off, value_mask, gather_rows, A_MEMORY_MODE, A_GATHER)
    if a_ptrs.dtype.element_ty != tl.float8e4nv:  # raw rows: quantize against the tile's scale
        a = (a.to(tl.float32) / a_s_static).to(tl.float8e4nv)
    a_s = a
    return a, a_s


@triton.jit
def load_act_plain(
    a_ptrs,
    a_descriptor,
    m_off,
    k_off,
    value_mask,
    gather_rows,
    A_MEMORY_MODE: tl.constexpr,
    A_GATHER: tl.constexpr,
):
    """tensor / full_precision activation: plain value tile, no scale (returns ``(a, a)`` — the
    second slot is dead, kept for the uniform (value, scale) shape)."""
    a = load_grouped_act_tile(a_ptrs, a_descriptor, m_off, k_off, value_mask, gather_rows, A_MEMORY_MODE, A_GATHER)
    return a, a


@triton.jit
def gather_act_cols(a_rows, k_perm, k_off, stride_a_k, BLOCK_SIZE_K: tl.constexpr):
    """An activation K-tile with its columns gathered by an act-order K order: ``a_rows`` holds the tile's
    ``[BM, 1]`` row pointers (in bounds) and column ``j`` reads ``k_perm[k_off + j]``."""
    return tl.load(a_rows + tl.load(k_perm + k_off + tl.arange(0, BLOCK_SIZE_K))[None, :] * stride_a_k)


@triton.jit
def load_act_k_permuted(
    a_ptrs,
    a_descriptor,
    m_off,
    k_off,
    row_mask,
    gather_rows,
    a_next,
    A_MEMORY_MODE: tl.constexpr,
    A_GATHER: tl.constexpr,
):
    """``load_act_plain``'s activation K-tile, or, under an act-order K order (``a_next`` not None, pointer arm), the
    gathered tile the previous K step issued (``gather_act_cols``): the caller issues the next step's gather
    alongside, so the dependent gather's latency overlaps a step of compute."""
    if a_next is None:
        a, _ = load_act_plain(a_ptrs, a_descriptor, m_off, k_off, row_mask, gather_rows, A_MEMORY_MODE, A_GATHER)
    else:
        a = a_next
    return a


@triton.jit
def _weight_scale_mx(
    bs_ptrs,
    bs_mask,
    bs_descriptor,
    bs_ptr,
    blk_idx,
    expert_id,
    pid_n,
    k,
    N,
    K,
    stride_bs_e,
    stride_bs_n,
    stride_bs_k,
    GROUPED: tl.constexpr,
    GATE: tl.constexpr,
    PER_EXPERT: tl.constexpr,
    SWIZZLED_SCALES: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    SCALE_COLS: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    k_col_off=0,
):
    """MX weight-scale K-tile ``(rows, SCALE_COLS)``. Grouped: pre-swizzled SWIZZLE_32_4_4 via the
    descriptor (``load_swizzled_scale`` — gate|up is one 2*BN tile off the block-interleaved buffer,
    GATE folding into REP/width), else an inlined affine per-group read off the un-swizzled 3D ``Bs``
    (inlined, not ``load_weight_scale_tile``: the nested leaf breaks warp-specialization partitioning
    in the grouped loop). 2D-GATE / batched decode: the per-(expert, N, K) 3D leaf. 2D dense: the
    descriptor bulk-load (BN=128) else the bounds-masked affine pointer."""
    if GROUPED:
        if SWIZZLED_SCALES:
            NW: tl.constexpr = (2 if GATE else 1) * BLOCK_SIZE_N
            # REP counts the tile's whole 128-row blocks, so it derives from the DOUBLED extent:
            # BN=64 under GATE is one 128-row block, not 2 * (64 // 128) == 0
            NREP: tl.constexpr = max(1, NW // 128)
            b_s = load_swizzled_scale(bs_descriptor, blk_idx, k, NREP, SCALE_COLS // 4, NW, SCALE_COLS)
        else:  # affine per-group read off the un-swizzled 3D Bs (num_experts, n_rows, K//g)
            NW: tl.constexpr = (2 if GATE else 1) * BLOCK_SIZE_N
            base = bs_ptrs + expert_id * stride_bs_e
            # clamp rather than mask (a masked load's other=0.0 blocks WS lowering): a partial
            # last N-tile reads a clamped scale the epilogue masks off via N_COLS
            offs_bn = tl.minimum(pid_n * NW + tl.arange(0, NW), ((2 if GATE else 1) * N) - 1)
            offs_sf = k * SCALE_COLS + k_col_off + tl.arange(0, SCALE_COLS)
            b_s = tl.load(base + offs_bn[:, None] * stride_bs_n + offs_sf[None, :] * stride_bs_k)
    elif GATE or PER_EXPERT:  # 2D-GATE (expert 0) / batched decode: per-(expert, N, K) scale leaf
        b_s = load_weight_scale_tile(
            SWIZZLED_SCALES,
            bs_descriptor,
            bs_ptr,
            expert_id,
            pid_n,
            k,
            N,
            K,
            stride_bs_e,
            stride_bs_n,
            stride_bs_k,
            BLOCK_SIZE_N,
            SCALE_COLS,
            SCALE_GROUP_K,
            GATE,
            k_col_off=k_col_off,
        )
    elif SWIZZLED_SCALES:  # pre-swizzled SWIZZLE_32_4_4 scale — descriptor at BN=128, gather below
        b_s = load_swizzled_scale_tile(
            bs_descriptor,
            bs_ptr,
            0,
            pid_n,
            k,
            N,
            K,
            BLOCK_SIZE_N,
            SCALE_COLS,
            SCALE_GROUP_K,
        )
    elif bs_mask is None:  # weight-only 2D: N-clamped in-bounds ptrs, UNMASKED (no other=0.0 constant
        b_s = tl.load(bs_ptrs)  # -> the K-loop warp-specialization-lowers; tail N masked in epilogue)
    else:
        b_s = tl.load(bs_ptrs, mask=bs_mask[:, None], other=0.0)  # 0.0 casts to fp8/uint8
    return b_s


@triton.jit
def _weight_scale_block_dynamic(
    bs_ptrs,
    up_s_ptr,
    bs_mask,
    k,
    stride_bs_k,
    GROUPED: tl.constexpr,
    GATE: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    """block_dynamic per-K-block weight scale. Grouped reads it at ``bs_ptrs + k*stride`` (GATE folds
    gate on the even columns, up on the odd ones via ``up_s_ptr``); batched reads the pre-offset
    maskless pointer; 2D reads the bounds-masked advanced pointer."""
    if GROUPED:
        if GATE:  # gate|up rows interleave: gate scale on even columns, up on odd
            b_s = tl.where(
                tl.arange(0, 2 * BLOCK_SIZE_N) % 2 == 0,
                tl.load(bs_ptrs + k * stride_bs_k),
                tl.load(up_s_ptr + k * stride_bs_k),
            )
        else:
            # One 128-block scale covers the whole BN tile, so the pointer is scalar and the load
            # is rank-0. Broadcast to the tile's N extent so BOTH grouped arms hand back a rank-1
            # [.., N] scale: `block_dynamic_dot`'s dot_scaled arm indexes `b_s.shape[0]`, which a
            # rank-0 value cannot answer, and that killed every BLOCK_SIZE_M>=128 config (the only
            # ones that take the tcgen05 arm) for the ungated grouped GEMM -- the MoE down proj.
            # broadcast_to keeps the dtype, so decode_group_scale still sees UE8M0 as uint8.
            b_s = tl.broadcast_to(tl.load(bs_ptrs + k * stride_bs_k)[None], [BLOCK_SIZE_N])
    elif bs_mask is None:  # batched: bs_ptrs pre-offset (gate/up folded), maskless decode tile
        b_s = tl.load(bs_ptrs)
    else:
        b_s = tl.load(bs_ptrs, mask=bs_mask, other=0.0)
    return b_s


@triton.jit
def _weight_scale_static(
    bs_ptrs,
    up_s_ptr,
    bs_mask,
    k,
    stride_bs_k,
    GROUPED: tl.constexpr,
    GATE: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    """static weight scale — as block_dynamic, but the grouped non-GATE scale broadcasts to a per-N
    vector so ``accumulate("static")`` applies it in N (the static act scale is a scalar folded
    post-loop)."""
    if GROUPED:
        if GATE:  # gate|up rows interleave: gate scale on even columns, up on odd
            b_s = tl.where(
                tl.arange(0, 2 * BLOCK_SIZE_N) % 2 == 0,
                tl.load(bs_ptrs + k * stride_bs_k),
                tl.load(up_s_ptr + k * stride_bs_k),
            )
        else:
            b_s = tl.load(bs_ptrs + k * stride_bs_k) + tl.zeros((BLOCK_SIZE_N,), bs_ptrs.dtype.element_ty)
    elif bs_mask is None:  # batched: bs_ptrs pre-offset (gate/up folded), maskless decode tile
        b_s = tl.load(bs_ptrs)
    else:
        b_s = tl.load(bs_ptrs, mask=bs_mask, other=0.0)  # affine col index -> mask OOB last tile
    return b_s


@triton.jit
def _weight_value(
    b_ptrs,
    b_descriptor,
    row0,
    n_off,
    k_off,
    GATE: tl.constexpr,
    GROUPED: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr,
    SWAP_AB: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    KB: tl.constexpr,
    B_DESCRIPTOR_IS_2D: tl.constexpr = False,
):
    """Format-agnostic weight value tile: the per-expert 3D box (GROUPED) or the plain swap-aware
    tile. Shared by every ``load_weight_<format>`` — the value load never depends on the scale
    format. A 2D gate|up weight takes the PLAIN arm: its rows are interleaved, so the tile is a
    contiguous ``2*BN`` span of a 2D ``(2N, K)`` tensor and needs no 3D box — routing it through
    the grouped loader issued a 3-offset load against a 2D descriptor ("expected 2 offsets, but
    got 3"), unreachable only while gate was fenced to pointer mode. Single-exit if/else (an early
    return would type-check the untaken arm)."""
    if GROUPED:
        w = load_grouped_weight_tile(
            b_ptrs,
            b_descriptor,
            row0,
            n_off,
            k_off,
            BLOCK_SIZE_N,
            KB,
            GATE,
            B_MEMORY_MODE,
            SWAP_AB,
            B_DESCRIPTOR_IS_2D,
        )
    else:
        w = load_weight_tile(b_ptrs, b_descriptor, n_off, k_off, B_MEMORY_MODE, SWAP_AB)
    return w


@triton.jit
def load_weight_mx(
    b_ptrs,
    b_descriptor,
    bs_ptrs,
    bs_mask,
    bs_descriptor,
    bs_ptr,
    row0,
    n_off,
    k_off,
    blk_idx,
    expert_id,
    pid_n,
    k,
    N,
    K,
    stride_bs_e,
    stride_bs_n,
    stride_bs_k,
    GATE: tl.constexpr,
    GROUPED: tl.constexpr,
    PER_EXPERT: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr,
    SWAP_AB: tl.constexpr,
    SWIZZLED_SCALES: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    WEIGHT_VALUES_PER_BYTE: tl.constexpr,
    k_col_off=0,
):
    """The MX weight path: value tile + pre-swizzled/affine group scale. ``k_col_off`` shifts the
    affine scale read for a K-tile the caller clamped back in bounds (0 for aligned callers)."""
    KB: tl.constexpr = BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE
    SCALE_COLS: tl.constexpr = BLOCK_SIZE_K // SCALE_GROUP_K
    w = _weight_value(b_ptrs, b_descriptor, row0, n_off, k_off, GATE, GROUPED, B_MEMORY_MODE, SWAP_AB, BLOCK_SIZE_N, KB)
    w_s = _weight_scale_mx(
        bs_ptrs,
        bs_mask,
        bs_descriptor,
        bs_ptr,
        blk_idx,
        expert_id,
        pid_n,
        k,
        N,
        K,
        stride_bs_e,
        stride_bs_n,
        stride_bs_k,
        GROUPED,
        GATE,
        PER_EXPERT,
        SWIZZLED_SCALES,
        BLOCK_SIZE_N,
        SCALE_COLS,
        SCALE_GROUP_K,
        k_col_off=k_col_off,
    )
    return w, w_s


@triton.jit
def load_weight_int(
    b_ptrs,
    b_descriptor,
    bs_ptrs,
    bs_ptr,
    row0,
    n_off,
    k_off,
    expert_id,
    pid_n,
    k,
    N,
    K,
    stride_bs_e,
    stride_bs_n,
    stride_bs_k,
    GATE: tl.constexpr,
    PER_EXPERT: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr,
    SWAP_AB: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    k_col_off=0,
    GROUPED: tl.constexpr = False,
    BITS: tl.constexpr = 4,
):
    """The integer weight path: a tile of uint32 words (``32 // BITS`` values each) + its affine group scale.
    ``GROUPED`` reads the expert's tile out of the 3D stack (the grouped kernel's box or pointer arm)."""
    w = _weight_value(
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
        BLOCK_SIZE_K // (32 // BITS),
    )
    w_s = load_weight_int_group(
        bs_ptrs,
        bs_ptr,
        expert_id,
        pid_n,
        k,
        N,
        K,
        stride_bs_e,
        stride_bs_n,
        stride_bs_k,
        GATE,
        PER_EXPERT,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        SCALE_GROUP_K,
        k_col_off=k_col_off,
        GROUPED=GROUPED,
    )
    return w, w_s


@triton.jit
def int_group_ptrs(ptrs, k, stride_k, BLOCK_SIZE_K: tl.constexpr, SCALE_GROUP_K: tl.constexpr):
    """Scale / zero-point pointers for K-tile ``k``. Groups no wider than the tile: ``ptrs`` already walks them (the
    caller advances it ``BLOCK_SIZE_K // SCALE_GROUP_K`` columns a tile) and comes back as is. A group wider than the
    tile holds it whole: ``ptrs`` stays at column 0 and tile ``k`` reads column ``k * BK // group``."""
    if SCALE_GROUP_K <= BLOCK_SIZE_K:
        out = ptrs
    else:
        out = ptrs + ((k * BLOCK_SIZE_K) // SCALE_GROUP_K) * stride_k
    return out


@triton.jit
def load_weight_int_group(
    bz_ptrs,
    bz_ptr,
    expert_id,
    pid_n,
    k,
    N,
    K,
    stride_bz_e,
    stride_bz_n,
    stride_bz_k,
    GATE: tl.constexpr,
    PER_EXPERT: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    k_col_off=0,
    GROUPED: tl.constexpr = False,
):
    """Scale or zero-point columns covering this tile, including tiles inside a wider group."""
    SCALE_COLS: tl.constexpr = max(1, BLOCK_SIZE_K // SCALE_GROUP_K)
    if SCALE_GROUP_K > BLOCK_SIZE_K:
        k = (k * BLOCK_SIZE_K) // SCALE_GROUP_K
    return _weight_scale_mx(
        bz_ptrs,
        None,
        None,
        bz_ptr,
        0,
        expert_id,
        pid_n,
        k,
        N,
        K,
        stride_bz_e,
        stride_bz_n,
        stride_bz_k,
        GROUPED,
        GATE,
        PER_EXPERT,
        False,
        BLOCK_SIZE_N,
        SCALE_COLS,
        SCALE_GROUP_K,
        k_col_off=k_col_off,
    )


@triton.jit
def load_weight_block_dynamic(
    b_ptrs,
    b_descriptor,
    bs_ptrs,
    bs_mask,
    up_s_ptr,
    row0,
    n_off,
    k_off,
    k,
    stride_bs_k,
    GATE: tl.constexpr,
    GROUPED: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr,
    SWAP_AB: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    WEIGHT_VALUES_PER_BYTE: tl.constexpr = 1,
):
    """The block_dynamic weight path: value tile + per-K-block scale (gate|up interleaved: gate on the
    even columns, up on the odd via ``up_s_ptr``)."""
    KB: tl.constexpr = BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE
    w = _weight_value(b_ptrs, b_descriptor, row0, n_off, k_off, GATE, GROUPED, B_MEMORY_MODE, SWAP_AB, BLOCK_SIZE_N, KB)
    w_s = _weight_scale_block_dynamic(bs_ptrs, up_s_ptr, bs_mask, k, stride_bs_k, GROUPED, GATE, BLOCK_SIZE_N)
    return w, w_s


@triton.jit
def load_weight_block_fp8(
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
    DTYPE: tl.constexpr,
    B_DESCRIPTOR_IS_2D: tl.constexpr = False,
):
    """Coarse FP8 weight-only tile, rescaled to the raw activation dtype."""
    w = _weight_value(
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
        B_DESCRIPTOR_IS_2D,
    )
    w = dequant_block_fp8_weight_tile(
        w,
        bs_ptr,
        expert_id,
        offs_n,
        offs_k,
        stride_bs_e,
        stride_bs_n,
        stride_bs_k,
        BLOCK_N,
        BLOCK_K,
        GATE_SCALES,
        SWAP_AB,
        DTYPE,
    )
    return w


@triton.jit
def load_weight_static(
    b_ptrs,
    b_descriptor,
    bs_ptrs,
    bs_mask,
    up_s_ptr,
    row0,
    n_off,
    k_off,
    k,
    stride_bs_k,
    GATE: tl.constexpr,
    GROUPED: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr,
    SWAP_AB: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    WEIGHT_VALUES_PER_BYTE: tl.constexpr = 1,
):
    """The static weight path: value tile + per-K-block scale broadcast to a per-N vector (the static
    act scale is a scalar folded post-loop)."""
    KB: tl.constexpr = BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE
    w = _weight_value(b_ptrs, b_descriptor, row0, n_off, k_off, GATE, GROUPED, B_MEMORY_MODE, SWAP_AB, BLOCK_SIZE_N, KB)
    w_s = _weight_scale_static(bs_ptrs, up_s_ptr, bs_mask, k, stride_bs_k, GROUPED, GATE, BLOCK_SIZE_N)
    return w, w_s


@triton.jit
def load_weight_plain(
    b_ptrs,
    b_descriptor,
    row0,
    n_off,
    k_off,
    GATE: tl.constexpr,
    GROUPED: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr,
    SWAP_AB: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    WEIGHT_VALUES_PER_BYTE: tl.constexpr = 1,
    B_DESCRIPTOR_IS_2D: tl.constexpr = False,
):
    """The tensor / full_precision weight path: plain value tile, no block scale (the per-tensor
    scale, if any, is applied post-loop). Returns ``(w, w)`` so callers keep the uniform (value,
    scale) shape; the second slot is dead."""
    KB: tl.constexpr = BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE
    w = _weight_value(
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
        KB,
        B_DESCRIPTOR_IS_2D,
    )
    return w, w


@triton.jit
def advance_ptrs(
    a_ptrs,
    as_ptrs,
    w_ptrs,
    ws_ptrs,
    w_up_ptrs,
    ws_up_ptrs,
    a_step,
    as_step,
    w_step,
    ws_step,
    A_MEMORY_MODE: tl.constexpr,
    W_MEMORY_MODE: tl.constexpr,
    ADVANCE_AS: tl.constexpr,
    ADVANCE_WS: tl.constexpr,
    GATE_STREAMS: tl.constexpr = False,
):
    """Advance the shared GEMM operand pointers one K-step, folding the memory-mode / scale-layout /
    gate|up-stream conditionals out of every loop. The operand set is uniform across the kernels:
    activation (``a_ptrs`` + affine scale ``as_ptrs``) and weight (``w_ptrs`` + affine scale
    ``ws_ptrs``), the weight either a single stream or — under ``GATE_STREAMS`` — the gate|up pair
    (``w_up_ptrs`` + ``ws_up_ptrs``, bumped by the same steps). Value pointers advance only on the
    pointer arm (a descriptor arm re-derives the box K offset from ``k``); scale pointers advance
    only when read affine (``ADVANCE_AS`` / ``ADVANCE_WS`` — swizzled / in-leaf / per-tensor scales
    don't). Pass a dead pointer + step 0 (flag off) for any stream a kernel doesn't carry. Returns
    the six pointers in argument order."""
    if A_MEMORY_MODE == "pointer":
        a_ptrs += a_step
    if W_MEMORY_MODE == "pointer":
        w_ptrs += w_step
        if GATE_STREAMS:
            w_up_ptrs += w_step
    if ADVANCE_AS:
        as_ptrs += as_step
    if ADVANCE_WS:
        ws_ptrs += ws_step
        if GATE_STREAMS:
            ws_up_ptrs += ws_step
    return a_ptrs, as_ptrs, w_ptrs, ws_ptrs, w_up_ptrs, ws_up_ptrs


@triton.jit
def weight_tile_ptrs(
    base,
    offs_n,
    offs_k,
    stride_n,
    stride_k,
    SWAP_AB: tl.constexpr,
):
    """Weight-tile pointers oriented by ``SWAP_AB``. A gate|up tile is a ``2*BN`` row span
    (``offs_n`` carries it); the epilogue splits the projections."""
    return oriented_tile_ptrs(base, offs_n, offs_k, stride_n, stride_k, SWAP_AB)


@triton.jit
def oriented_tile_ptrs(base, offs_rows, offs_k, stride_rows, stride_k, SWAP_AB: tl.constexpr):
    """Operand-tile pointers oriented by whether these rows sit in the MMA M dim
    (``SWAP_AB``, from the weight's viewpoint — activation callers pass the flag inverted):
    rows-major ``[rows, K]`` when they do, else K-major ``[K, rows]``. Only the taken
    constexpr branch compiles, so the divergent shapes never meet. The per-step K-advance
    is identical for both layouts, so the caller advances the returned pointer the same
    way regardless of orientation. Row offsets are 64-bit: rows x stride passes 2**31 on long prefills (Mixtral
    gate|up at T=65536: 131072 routed rows x K) and on big weights, where an int32 product wraps into an illegal
    address."""
    offs_rows = offs_rows.to(tl.int64)
    if SWAP_AB:
        ptrs = base + (offs_rows[:, None] * stride_rows + offs_k[None, :] * stride_k)
    else:
        ptrs = base + (offs_k[:, None] * stride_k + offs_rows[None, :] * stride_rows)
    return ptrs


@triton.jit
def operand_tile_ptrs(
    base,
    offs_rows,
    offs_k,
    stride_rows,
    stride_k,
    MEMORY_MODE: tl.constexpr,
    SWAP_AB: tl.constexpr,
):
    """Prologue operand-tile pointer, folding the per-operand memory-mode branch: the explicit
    oriented ``[rows,K]``/``[K,rows]`` tile on the pointer arm, or ``base`` as a scalar
    placeholder on a descriptor arm (which reads its box via the descriptor — building the index
    tensor there would only stay live across the K-loop and spill registers). ``SWAP_AB`` is the
    orientation from the weight's viewpoint (activation callers pass it inverted). Single
    return — the arms have divergent types (a ``[rows,K]`` tile vs the scalar base), so an early
    return can't unify them; the constexpr selects one."""
    if MEMORY_MODE == "pointer":
        ptrs = oriented_tile_ptrs(base, offs_rows, offs_k, stride_rows, stride_k, SWAP_AB)
    else:
        ptrs = base
    return ptrs
