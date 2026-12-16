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

"""Tuning grids and config pruners of the batched GEMMs (``batched``)."""

import torch
import triton

from ..compat import FP8_DTYPE, get_active_device_type, is_nvidia, is_sm10x, is_triton_greater_or_equal, sm_count
from ..mma import MMA_N_ATOM_WIDTH
from .shared import (
    affine_scales_stream,
    config_dim,
    config_filter,
    FP4_STORAGE,
    k_bytes,
    shared_memory_end,
    swizzled_scale_tma,
    tcgen05_dot,
    tma_operands,
    vectorizable_rows,
    UnsupportedSharedMemoryTarget,
    token_row_stages,
    weight_rows,
)


def dgrad_batched_smem(c, args) -> int:
    """Shared layout exchange for the batched gradient's FP32 scalar reduction."""
    if not (is_nvidia() and is_triton_greater_or_equal("3.8")):
        raise UnsupportedSharedMemoryTarget
    major, _ = torch.cuda.get_device_capability()
    if major not in (8, 9, 10, 12):
        raise UnsupportedSharedMemoryTarget

    bn, bk = (c.kwargs[f"BLOCK_SIZE_{axis}"] for axis in "NK")
    warps = c.num_warps
    threads = 32 * warps
    groups = max(1, bk // args["SCALE_GROUP_K"])
    width = args["C"].element_size()
    permuted = args["Perm"] is not None
    # The loop exchanges one intermediate at a time. The final store also
    # reuses the reduction scratch.
    if args["INT_BITS"] in (2, 4):
        unpack = min(2 * bn * bk, 32 * threads)
        store = 8 * bk if permuted and bk >= 8 * threads else 0
        return max(unpack, store)

    # The indexed store exchanges its i32 indices and FP32 values before
    # rounding the output. Before Hopper the contiguous store moves all BK values.
    store = width * bk if major < 9 else min(width * bk, 16 * threads)
    if permuted:
        store = 8 * bk
    if bk <= threads:
        store = 0
    reduction = 4 * threads if bk < threads else 0
    dy_rows = 4 * threads if major < 9 else threads * max(1, threads // bk)
    dy_tile = 4 * min(bn, dy_rows) if bn >= threads else 0
    if args["INT_BITS"] == 8:
        # Four int8 values come from each word. A warp covers up to 128
        # columns before the reduction hands partials across warps.
        reduction = 4 * warps * min(bk, 128) if bk < 128 * warps else 0
        dy_tile = 4 * min(bn, threads * max(1, 4 * threads // bk)) if bn >= threads else 0
        if permuted and bk >= 4 * threads:
            store = 8 * bk
        else:
            store = width * bk if width == 2 and bk > 4 * threads else 0
        scale_columns = (8 if major < 9 else 2) * threads
        return max(reduction, dy_tile, store, 2 * min(bn * groups, scale_columns))
    if args["B"].dtype == torch.uint32:
        reduction = 2 * warps * min(bk, 256)
        if bk >= 512 and warps <= 4:
            store = width * bk
        else:
            store = 0
        decoded = 2 * bn * bk if bn * 16 <= threads and bk * 8 <= threads else 0
        return max(reduction, store, decoded, 2 * min(bn * groups, 8 * threads))

    if args["B"].dtype == torch.uint8:
        # The software FP4 unpack on pre-Blackwell uses two FP32 partials
        # per thread until K spans the two values in a packed byte.
        reduction = 8 * threads if bk < 2 * threads else 0
        if major == 9 and bk == threads == 64 and bn >= threads:
            dy_tile = 4 * min(bn, 2 * threads)
        store = width * bk if bk >= 256 and bk != 2 * threads else 0
        scale_tile = bn * groups
        if args["Bs"].dtype == torch.float8_e4m3fn:
            scale = min(scale_tile, 16 * threads)
        else:
            scale = 4 * min(scale_tile, 4 * threads) if scale_tile >= threads else 0
        return max(reduction, store, dy_tile, scale)

    scale = 0
    if args["Bs"] is not None:
        if args["SCALE_ROW_DIV"] == 1:
            # The FP32 scale exchange can move four scale values per thread.
            scale = 4 * min(bn * groups, 4 * threads)
        elif bn * groups >= threads:
            scale_lanes = max(4 if major < 9 else 1, groups if warps >= 8 else 1)
            scale = 4 * min(bn * groups, threads * scale_lanes)
    return max(reduction, store, dy_tile, scale)


def int_weight_only_batched_smem(c, args) -> int:
    """Shared staging for the batched integer-weight dot and scalar reduction."""
    if not is_sm10x():
        raise UnsupportedSharedMemoryTarget

    k = c.kwargs
    rows = weight_rows(args, config_dim(c, args, "BLOCK_SIZE_N"))
    bk, stages, warps = k["BLOCK_SIZE_K"], c.num_stages, c.num_warps
    weight_tile = rows * (bk * 4 * args["B"].shape[-1] // args["K"])
    _, tma_b = tma_operands(c)
    if k.get("COMPUTE_MODE") == "scalar":
        transfer = shared_memory_end(weight_tile, (8,)) if tma_b else 0
        if args["A"].dtype == args["Bs"].dtype == torch.bfloat16:
            scratch = _int_scalar_bf16_scratch(rows, bk, warps, args["INT_BITS"], args["SCALE_GROUP_K"])
            return max(transfer, scratch)
        return transfer
    bm = config_dim(c, args, "BLOCK_SIZE_M")
    a_tile = bm * bk * args["A"].element_size()
    if args["A"].dtype not in (torch.bfloat16, torch.float16):
        return (stages - 1) * (weight_tile + a_tile + 8 * tma_b) + a_tile
    a_stages = token_row_stages(a_tile, warps, stages) if bm == 1 else stages - 1
    groups = max(1, bk // args["SCALE_GROUP_K"])
    group_tile = rows * groups
    scratch = 0
    accumulator_scratch = 0
    if group_tile >= 32 * warps:
        if k.get("SCALE_MODE") == "acc":
            zero = args.get("Bz")
            scratch = group_tile * zero.element_size() if zero is not None else 0
            if bm == 1:
                accumulator_scratch = 4 * rows
        else:
            scratch = group_tile * args["Bs"].element_size()
            if groups >= 4:
                scratch = min(scratch, 4 * 32 * warps)
    # The 3.9 allocator reuses the staged A tile for the scale conversion
    # in the TMA weight loop. The older allocator keeps both ranges.
    reuse_a = tma_b and is_triton_greater_or_equal("3.9")
    staging = max(a_tile, scratch) if reuse_a else a_tile + scratch
    size = (stages - 1) * weight_tile + a_stages * a_tile + max(staging, accumulator_scratch)
    return shared_memory_end(size, (8 * (stages - 1),)) if tma_b else size


def _int_scalar_bf16_scratch(rows, bk, warps, bits, scale_group):
    """Peak of the nonoverlapping layout conversions in the BF16 scalar dot."""
    threads = 32 * warps
    if bits == 8:
        # Packed pairs use one byte per weight and up to 64 bytes per
        # thread. The expanded product layout exchanges eight FP32 values per thread.
        values = rows * bk
        return max(min(values, 64 * threads), 4 * min(values, 8 * threads))

    group_tile = rows * max(1, bk // scale_group)
    scales = min(4 * group_tile, 16 * threads) if group_tile >= threads else 0
    # The packed half-word products have one partial per eight K values.
    # The cross-warp exchange has one i32 per thread until rows split the warp layout.
    partials = bk // 8
    reduction = 4 * max(threads, partials) if threads <= 8 * partials else 8 * partials
    return max(4 * rows, scales, reduction)


def gate_tile_cap_pruner(max_bn: int = 32):
    """``early_config_prune`` capping ``BLOCK_SIZE_N`` on the XPU GATE arm, whose tile spans
    ``2 * BLOCK_SIZE_N`` weight columns and so covers the output in half as many programs.
    Measured on BMG, batched MXFP8 decode: BN=32 beats 64 by 10% and 128 by 60%.

    A cap rather than a tuner hint because the default trial budget does not reach BN=32 on its
    own — it crowns BN=64, ~6% of decode. Sub-32 tiles stay available, so no N is unschedulable.

    XPU + GATE only: CUDA's wider tile is the measured winner there, and ungated launches prefer
    it too (down is ~25% faster at BN=64). The win is grid-, not register-bound — BN=32 still
    spills under ``IGC_ShaderDumpEnable``, more than BN=64 does.

    Probed on BMG (Xe2) only — best to re-probe on other Xe parts before taking this as a Xe-wide law."""

    def ok(c, args):
        return config_dim(c, args, "BLOCK_SIZE_N") <= max_bn

    return config_filter(ok, when=lambda args: args.get("GATE", False) and get_active_device_type() == "xpu")


def dot_scaled_staging_pruner():
    """``early_config_prune`` dropping ``dot_scaled`` where the MMA's M operand degenerates to a
    single row: ``BLOCK_SIZE_M == 1`` with no ``SWAP_AB`` to move the operand to ``BLOCK_SIZE_N``.
    The scaled MMA has no 1-row staging and the config dies in ``PassManager::run failed`` at every
    warps/stages cell — the decode arms that DO serve BM=1 are scalar, or dot_scaled swapped (which
    puts the weight rows in M). Measured on the batched mx kernel: the last 6 dead compiles per
    tune after the swapped-scalar act fence.

    Two staging laws, both of which ``mx_config_pruner`` already enforces for NVFP4/E4M3 and
    neither of which was applied to the UE8M0 half:

    - ``num_warps`` outside {4, 8}: the scaled MMA has no staging for it (w16 s6 measured failing).
    - a 1-row M operand, per above.

    Measured on the batched mx kernel: 128 dead compiles per tune on HEAD, 2 after both clauses."""

    def ok(c, args):
        if c.kwargs.get("COMPUTE_MODE") != "dot_scaled":
            return True
        if c.num_warps not in (4, 8):
            return False
        if c.kwargs.get("SWAP_AB"):
            return True
        return config_dim(c, args, "BLOCK_SIZE_M") > 1

    return config_filter(ok)


def scale_subblock_pruner(min_ctas_per_sm: int = 4):
    """``early_config_prune`` for kernels whose compute tile (``BLOCK_SIZE_N``) may subdivide the
    quant block (``BLOCK_N``). One scale covers the whole block, so a narrower tile just reads its
    own block — and it multiplies the N grid, the lever while the whole-block grid is too thin to
    hide the loop's latency (a gate|up fusion halves that grid again by folding both into one program).

    Sub-block tiles are admitted ONLY there: below ``min_ctas_per_sm`` whole-block programs per SM.
    "Fills the device" (one program per SM) is NOT enough at decode — the loop is latency-bound, so
    a 192-448-program grid still gains from more, narrower tiles: forced BN=64 vs the BN=128 crown,
    bit-identical, DSV4 fp8 decode gate 24.9 -> 23.4us and down 13.4 -> 12.2, DSV3 down 22.3 -> 21.7
    but DSV3 gate 0.88x (2026-08-29) — a tuner call, so the fence only trims prefill, where a
    thousands-of-programs grid never wants the 3x wider config space (measurably worse winners
    when it carried it).

    A fused requant always pins the tile to the whole block: its output scale is one amax per
    (row, ``BLOCK_N``) group, which a partial tile can't compute. Raises when nothing
    survives: a tile wider than the quant block reads ONE scale across two blocks — silently
    wrong results — so a checkpoint whose ``BLOCK_N`` is off the tile grid must fail loudly,
    not fall back to the full grid."""

    def ok(c, args):
        block_n = args.get("BLOCK_N")
        if block_n is None:
            return True
        bn = config_dim(c, args, "BLOCK_SIZE_N")
        starved = args["S"] * triton.cdiv(args["N"], block_n) < min_ctas_per_sm * sm_count(args["B"].device.index)
        if args.get("OUTPUT_FORMAT") is not None or not starved:
            return bn == block_n
        return bn <= block_n and args["N"] % bn == 0

    def raise_no_block_tile(configs, args):
        raise ValueError(
            f"no BLOCK_SIZE_N in the autotune grid fits the weight quant block "
            f"(BLOCK_N={args.get('BLOCK_N')}); a wider tile would read one scale across "
            f"two quant blocks and return wrong results — extend the grid or requantize "
            f"the checkpoint to a gridded block size."
        )

    return config_filter(ok, on_empty=raise_no_block_tile)


def weight_only_swap_scope_pruner():
    """Batched FP8 integer-weight dots support the swapped MMA; the other batched weight-only
    kernels swap only for scalar decode. The scalar reduce requires the swapped row layout."""

    def ok(c, args):
        if args["A"].dtype == FP8_DTYPE and c.kwargs.get("COMPUTE_MODE") == "dot" and c.kwargs.get("SWAP_AB"):
            return c.kwargs["BLOCK_SIZE_M"] <= MMA_N_ATOM_WIDTH
        return bool(c.kwargs.get("SWAP_AB")) == (c.kwargs.get("COMPUTE_MODE") == "scalar")

    return config_filter(ok)


def single_row_tile_pruner():
    """Avoid replicating a single token across a BM=16 warp-MMA tile on sm_10x.
    BM=1 retains the same compute path with less replicated work."""

    def ok(c, args):
        return config_dim(c, args, "BLOCK_SIZE_M") == 1

    return config_filter(ok, when=lambda args: is_sm10x())


def tensor_batched_buffers(c, args):
    """Operand tiles, barriers, and layout conversion scratch for the per-expert FP8 dot."""
    k = c.kwargs
    rows = weight_rows(args, k["BLOCK_SIZE_N"])
    bk, stages, warps = k["BLOCK_SIZE_K"], c.num_stages, c.num_warps
    swap = k.get("SWAP_AB")
    arch = torch.cuda.get_device_capability()[0]
    _, tma_b = tma_operands(c)
    emulated_b = tma_b and arch == 8
    offset_a, offset_b = (args[name].data_ptr() % 16 != 0 for name in ("A", "B"))
    tcgen = swap and tcgen05_dot(rows, warps)

    weight_stages = stages if tcgen else stages - 1
    if emulated_b or offset_b:
        weight_stages = 2 if tcgen else 1
    weight = rows * bk
    if emulated_b and not swap:
        weight = min(weight, 16384 if warps == 2 else 8192 * warps)
    tiles = (weight_stages * weight,)

    row_bytes = bk * args["A"].element_size()
    raw_token = row_bytes != bk
    token_stages = 0 if offset_a else token_row_stages(row_bytes, warps, stages)
    if token_stages:
        tiles += (token_stages * row_bytes,)
    scratch = 0
    reused = offset_b and arch in (9, 10) and not tcgen
    if swap and not reused:
        tiles += (MMA_N_ATOM_WIDTH * bk,)
        # Quantization or a synchronous token load leaves a row for the lane exchange before padding.
        if tcgen and bk > MMA_N_ATOM_WIDTH * warps and (raw_token or not token_stages):
            scratch = bk
    elif not swap and (raw_token or not token_stages) and not reused:
        # Hopper and B200 stage the full FP16 row after the conversion.
        fp16_row = raw_token and arch in (9, 10) and bk >= 32 * warps
        tiles += (row_bytes if fp16_row else bk,)
    elif not swap and reused and not token_stages and bk < 32 * warps:
        scratch = bk

    barriers = (8 * weight_stages,) if tma_b and not emulated_b else ()
    if tcgen:
        barriers += (16,)
    return tiles, barriers, scratch


def tensor_batched_smem(c, args) -> int:
    if not is_nvidia():
        raise UnsupportedSharedMemoryTarget
    major, minor = torch.cuda.get_device_capability()
    if major != 10 and not ((major in (9, 12) or (major, minor) == (8, 9)) and is_triton_greater_or_equal("3.8")):
        raise UnsupportedSharedMemoryTarget
    tiles, barriers, scratch = tensor_batched_buffers(c, args)
    return shared_memory_end(sum(tiles) + scratch, barriers)


def full_precision_batched_smem(c, args) -> int:
    """Value rings and the synchronous token conversion of a batched BF16/FP16 dot."""
    if not is_nvidia():
        raise UnsupportedSharedMemoryTarget
    major, _ = torch.cuda.get_device_capability()
    if major != 10 and not (major in (8, 9, 12) and is_triton_greater_or_equal("3.8")):
        raise UnsupportedSharedMemoryTarget

    k = c.kwargs
    bm, bn, bk = (k[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    warps = c.num_warps
    a, b = args["A"], args["B"]
    _, tma_b = tma_operands(c)
    stream_a = a.data_ptr() % 16 == 0
    stream_b = tma_b or b.data_ptr() % 16 == 0
    a_tile = bm * bk * a.element_size()
    rows = weight_rows(args, bn)
    b_tile = rows * bk * b.element_size()
    a_sets = token_row_stages(a_tile, warps, c.num_stages) if stream_a else 0

    if tma_b and major < 9:
        # Descriptor emulation loads B synchronously. The swapped dot
        # stages the whole tile and reuses it for a synchronous token exchange.
        if k.get("SWAP_AB"):
            return b_tile + a_sets * a_tile
        # With a wide K axis the layout exchange batches up to eight rows
        # and 32 columns per warp. Narrow K tiles use the full weight tile.
        b_exchange = b_tile if 2 * bk <= 32 * warps else min(rows, 8 * warps) * min(bk, 32 * warps) * b.element_size()
        return b_exchange + (a_sets or 1) * a_tile

    # Triton 3.8+ exchanges a single swapped token across at most four warps.
    exchanging_warps = min(warps, 4) if bm == 1 and is_triton_greater_or_equal("3.8") else warps
    token_exchange = not k.get("SWAP_AB") or (stream_b and a_tile >= 2 * 32 * exchanging_warps)
    a_bytes = a_tile * (a_sets or int(token_exchange))

    # An unaligned weight load stages one synchronous MMA operand tile.
    b_sets = c.num_stages - 1 if stream_b else 1
    b_bytes = b_sets * b_tile
    ready = (8 * b_sets,) if tma_b else ()
    return shared_memory_end(a_bytes + b_bytes, ready)


def block_fp8_weight_only_batched_smem(c, args) -> int:
    """Shared staging of the batched FP8 weight-only dot and its block scales."""
    if not (is_nvidia() and is_triton_greater_or_equal("3.8")):
        raise UnsupportedSharedMemoryTarget
    major, minor = torch.cuda.get_device_capability()
    ada = (major, minor) == (8, 9)
    if not (ada or major in (9, 10, 12)):
        raise UnsupportedSharedMemoryTarget

    meta = c.kwargs
    bm, bn, bk = (meta[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    rows = weight_rows(args, bn)
    warps, sets = c.num_warps, c.num_stages - 1
    threads = 32 * warps
    gate, swap = args["GATE"], meta["SWAP_AB"]
    _, tma_b = tma_operands(c)
    mode = "post" if args["SCALE_POST"] else meta["SCALE_MODE"]
    block_k = args["BLOCK_K"]
    groups = max(1, bk // block_k)
    fp32_scale = args["Bs"].dtype == torch.float32
    newer = is_triton_greater_or_equal("3.9")

    a_tile = bm * bk * args["A"].element_size()
    a_aligned = args["A"].data_ptr() % 16 == 0
    scales = args["Bs"]
    packed_act_scale = (
        groups >= 4 and block_k >= threads and not a_aligned
        and scales.stride(-2) % 16 == 0 and scales.data_ptr() % 16 == 0
    )
    stream_a = a_aligned and a_tile >= 4 * threads
    stream_b = tma_b or args["B"].data_ptr() % 16 == 0
    b_tile = rows * bk
    scale_tile = rows * groups
    stream_exponents = (
        not fp32_scale and groups >= 4 and scales.data_ptr() % 16 == 0
        and affine_scales_stream(scales, rows, groups, warps)
    )
    if ada and tma_b:
        # The descriptor is emulated with synchronous loads on SM89.
        # Tile scaling can stage decoded BF16 weights. The other modes
        # reuse the layout exchange for their synchronous FP8 operand.
        a_bytes = a_tile * (sets if stream_a else int(not swap and mode != "act"))
        b_exchange = b_tile if swap and mode != "tile" else min(b_tile, 4 * threads**2)
        if mode == "tile" and (fp32_scale or stream_exponents):
            scale_width = 4 if fp32_scale else 1
            if not stream_a and swap and fp32_scale and a_aligned and a_tile > 2 * threads:
                a_bytes = min(a_tile, 4 * bm * threads)
            return a_bytes + 2 * b_tile + scale_width * sets * scale_tile
        if mode == "act":
            if not stream_a:
                a_exchange = 4 * bm * threads if swap else min(a_tile, 16 * threads)
                if swap or bm > 1 or bk >= 2 * threads:
                    b_exchange = max(b_exchange, a_exchange)
            scale_ring = sets * groups * (4 if fp32_scale else int(packed_act_scale))
            return a_bytes + b_exchange + scale_ring
        return a_bytes + b_exchange

    # A synchronous load stages decoded weights for tile scaling and one
    # raw weight tile for the other placements.
    b_bytes = (sets if stream_b else 2 if mode == "tile" else 1) * b_tile
    exchange_threads = 32 * min(warps, 4) if bm == 1 else threads
    token_exchange = stream_b and a_tile >= 2 * exchange_threads
    a_bytes = sets * a_tile if stream_a else a_tile * int(token_exchange or not swap and mode != "act")
    if not a_aligned and stream_b and (swap or mode == "act"):
        exchange = 4 * threads * bm if swap or bm <= 2 else 16 * threads
        a_bytes = min(a_bytes, exchange)
        if mode == "act":
            wide_exchange = not swap and bm >= 16 and (
                block_k <= 128 and warps >= block_k // 16 or groups >= 2 and warps >= 16
            )
            if not newer and (fp32_scale or packed_act_scale):
                a_bytes = a_tile if a_bytes else 0
            elif newer and not gate and fp32_scale and (groups >= 8 and warps >= 4 or wide_exchange):
                a_bytes = a_tile
        if ada and bm <= 2 and mode in ("tile", "act"):
            if bm == 1 and swap and groups >= 2 or groups >= 4 and (mode == "tile" or newer or not packed_act_scale):
                a_bytes = a_tile
            if bm == 2 and not newer and mode == "act" and packed_act_scale and swap:
                a_bytes = min(a_bytes, exchange)

    scale_ring = 0
    if fp32_scale and mode in ("tile", "act"):
        scale_ring = 4 * groups * sets * (rows if mode == "tile" else 1)
    elif mode == "act" and packed_act_scale:
        scale_ring = groups * sets

    scale_scratch = 0
    if mode == "acc" and stream_b:
        scale_threads = threads // 2 if gate and not fp32_scale and bm == 1 and not swap else threads
        if rows >= scale_threads:
            biased_gate_block = (
                gate and args.get("Bias") is not None
                and (args["BLOCK_N"] == bk == block_k == 128 or ada and bk < block_k)
            )
            wide_exchange = not gate or biased_gate_block
            scale_scratch = 4 * (rows if swap and wide_exchange else min(rows, 4 * threads))
            # With a gated bias, the older compiler can keep the exponents
            # packed when the scale row does not fit the destination lanes.
            scale_lanes = bm * threads if swap else (1 if bm == 1 else 4) * threads
            packed = not fp32_scale and not newer and biased_gate_block and rows > scale_lanes
            packed |= ada and stream_a and not swap and not fp32_scale
            scale_scratch = rows if packed else scale_scratch
            if not stream_a:
                a_bytes = a_bytes + scale_scratch if packed and not swap else max(a_bytes, scale_scratch)
                scale_scratch = 0
    if mode == "tile" and not fp32_scale:
        if stream_exponents:
            scale_ring = sets * scale_tile
        elif scale_tile >= threads:
            # Swapping the operands materializes the full exponent layout.
            # Without the swap, the exchange moves four bytes per lane.
            vector_exchange = groups >= 4 and not swap
            scale_scratch = min(scale_tile, 4 * threads) if vector_exchange else scale_tile
        if not stream_b and not scale_ring:
            # The FP8 layout conversion reuses its scale scratch.
            exchange_cols = min(threads, max(128, bk))
            if ada:
                exchange_cols = 256 if groups >= 4 else max(128, exchange_cols)
            b_bytes = min(b_tile, threads * exchange_cols)
            scale_scratch = 0
        elif not stream_a and (swap or tma_b and newer):
            a_bytes = max(a_bytes, scale_scratch)
            scale_scratch = 0

    ready = 8 * sets if tma_b else 0
    buffers = sorted((size for size in (ready, scale_ring) if size), reverse=True)
    mainloop = shared_memory_end(a_bytes + b_bytes + scale_scratch, buffers)
    raw_gate = args.get("PreAct")
    if raw_gate is None and gate and args.get("ACT_FN") is None:
        raw_gate = args["C"]
    if not stream_b and not swap and not fp32_scale and raw_gate is not None:
        store_scratch = bm * min(rows, 4 * threads) * raw_gate.element_size()
        return max(mainloop, store_scratch)
    return mainloop


def block_fp8_batched_smem(c, args) -> int:
    """Value rings and scale conversion in the static and dynamic block-FP8 loops."""
    if not is_nvidia():
        raise UnsupportedSharedMemoryTarget
    major, minor = torch.cuda.get_device_capability()
    emulated = (major, minor) == (8, 9)
    if not (major == 10 or is_triton_greater_or_equal("3.8") and (emulated or major in (9, 12))):
        raise UnsupportedSharedMemoryTarget
    if any(args[name].stride(-1) != 1 for name in ("A", "B")):
        raise UnsupportedSharedMemoryTarget

    k = c.kwargs
    bm, bn, bk = (config_dim(c, args, f"BLOCK_SIZE_{axis}") for axis in "MNK")
    rows = weight_rows(args, bn)
    warps, stages = c.num_warps, c.num_stages
    sets = stages - 1
    _, tma_b = tma_operands(c)
    a_width = args["A"].element_size()
    row_bytes = bk * a_width
    synchronous_a = a_width < 4 and not vectorizable_rows(args["A"])
    synchronous_b = not (tma_b or vectorizable_rows(args["B"]))
    a_tile = bm * row_bytes
    a_sets = sets if a_width == 4 else token_row_stages(a_tile, warps, stages)
    if synchronous_a:
        a_sets = 0
    swap = k.get("SWAP_AB")
    tcgen = swap and tcgen05_dot(rows, warps)
    weight_tile = rows * bk
    emulated_b = emulated and tma_b
    if emulated_b and not swap:
        # The emulated descriptor stages one panel in the warp MMA layout.
        weight_tile = min(weight_tile, 8192 * max(warps, 2))
    size = (1 if emulated_b or synchronous_b else sets) * weight_tile + a_sets * a_tile
    ready = (8 * sets,) if tma_b and not emulated_b else ()

    reuse_weight_tile = major in (9, 10) and synchronous_b and not tcgen
    if swap:
        # Each scaled partial finishes before the next dot. A single padded token
        # and completion slot cover the MMA, including the descriptor pipeline.
        done = (8,) if tcgen else ()
        padded_token = 0 if reuse_weight_tile else bk * MMA_N_ATOM_WIDTH
        # The completion slot precedes the descriptor queue.
        return shared_memory_end(size + padded_token, done + ready)

    converted = 0
    if a_width > 1 or not a_sets:
        fp16_tile = major in (9, 10) and (bm > 1 or bk >= 32 * warps)
        width = min(a_width, 2) if fp16_tile else 1
        converted = bm * bk * width
    if reuse_weight_tile:
        # A synchronous weight leaves a slot for the activation conversion.
        # A pipelined FP32 token can leave its narrow FP8 conversion live.
        token_exchange = not a_sets or a_width == 4
        converted = bk if bm == 1 and token_exchange and bk < 32 * warps else 0
    # FP32 scales cross warps at one word per lane. The single-row UE8M0
    # gate/up conversion crosses at half that tile width.
    interleaved = bm == 1 and args.get("GATE") and args["Bs"].dtype == torch.uint8
    columns_per_warp = 16 if interleaved else 32
    scales = 4 * rows if not (emulated_b or synchronous_b) and rows >= columns_per_warp * warps else 0
    return shared_memory_end(size + max(converted, scales), ready)


def _mx_batched_scalar_smem(c, args, rows, bk, weight_row_bytes, tma_b):
    """Shared staging in the scalar reduction and its output conversion."""
    if tma_b:
        return shared_memory_end(rows * weight_row_bytes, (8,))

    warps = c.num_warps
    threads = 32 * warps
    groups = bk // args["SCALE_GROUP_K"]
    scale_tile = rows * groups
    store = rows * (4 if args.get("GATE") else args["C"].element_size())
    activation_format = args.get("ACTIVATION_FORMAT")
    packed_a = args["A"].dtype in FP4_STORAGE
    swizzled = args.get("SWIZZLED_SCALES")
    if swizzled and swizzled_scale_tma(rows, groups):
        # A pointer weight can still use a separate descriptor for its scales.
        scale_buffer = shared_memory_end(scale_tile, (8,))
        reduced = 0
        swap = c.kwargs.get("SWAP_AB")
        if activation_format == "mxfp8" and groups // 2 <= warps <= groups:
            reduced = 4 * scale_tile
        elif activation_format == "mxfp4" and not packed_a and groups >= warps:
            if not swap or is_triton_greater_or_equal("3.9"):
                reduced = 4 * min(scale_tile, 4 * threads)
        return max(scale_buffer, reduced)

    if activation_format == "nvfp4":
        token = 2 * bk if threads <= bk * rows // 32 else 0
        # The affine exchange can share one register repetition at eight
        # values per thread. The swizzled load keeps the full eight-value panel.
        panel = 8
        if not swizzled and (groups == 8 or groups > 4 and scale_tile == 8 * threads):
            panel = 4
        values = min(scale_tile, panel * threads)
        reduced = 4 * values if scale_tile >= 4 * threads else 0
    elif packed_a:
        token = 2 * bk if bk <= threads <= bk * rows // 32 else 0
        reduced = 4 * min(scale_tile, 8 * threads) if scale_tile >= 4 * threads else 0
    elif activation_format == "mxfp4":
        token = 4 * threads if bk >= threads else 2 * bk if threads <= 4 * bk else 0
        # A two-group layout exchanges twice as many rows per warp as the wider layouts.
        groups_per_thread = 4 if swizzled else 8 if groups == 2 else groups
        reduced = 4 * min(scale_tile, groups_per_thread * threads) if scale_tile >= 2 * threads else 0
    else:
        # FP8 uses word products and exchanges the reduced scale groups.
        token = bk
        reduced = 4 * min(rows, 4 * threads) * groups if scale_tile >= threads else 0
    return max(store, token, reduced)


def mx_batched_smem(c, args) -> int:
    """Weight and scale rings, token staging, and barriers in the batched scaled dot."""
    if not is_sm10x():
        raise UnsupportedSharedMemoryTarget

    k = c.kwargs
    rows = weight_rows(args, k["BLOCK_SIZE_N"])
    bk, stages, warps = k["BLOCK_SIZE_K"], c.num_stages, c.num_warps
    sets = stages - 1
    a, b = args["A"], args["B"]
    _, tma_b = tma_operands(c)
    b_k = k_bytes(b, bk)
    if k.get("COMPUTE_MODE") != "dot_scaled":
        return _mx_batched_scalar_smem(c, args, rows, bk, b_k, tma_b)
    fp4_acts = a.dtype in FP4_STORAGE or args.get("ACTIVATION_FORMAT") in ("mxfp4", "nvfp4")
    swap = k.get("SWAP_AB")
    if swap and b.dtype in FP4_STORAGE and not fp4_acts and tcgen05_dot(rows, warps):
        b_k = bk  # a mixed FP8 x FP4 tcgen05 MMA (kind::f8f6f4) reads FP4 padded to a byte per value
    sb = bk // args["SCALE_GROUP_K"]
    raw_token = a.dtype in (torch.bfloat16, torch.float16)
    scale_tma = args.get("SWIZZLED_SCALES") and rows >= 128
    # The four-scale layout at eight warps assigns the 32-row weight
    # scale tile to an asynchronous copy independently of the value tile.
    short_scale_layout = raw_token and not args.get("SWIZZLED_SCALES") and bk == 128 and sb == 4 and warps == 8
    narrow_scale_ring = short_scale_layout and not swap and rows == 32 and (
        b.dtype in FP4_STORAGE or is_triton_greater_or_equal("3.9")
    )
    scale_streams = (
        scale_tma or narrow_scale_ring or affine_scales_stream(args["Bs"], rows, sb, warps)
    )
    per_set = rows * b_k + (rows * sb if scale_streams else 0)
    act_operand = MMA_N_ATOM_WIDTH * (bk // 2 if fp4_acts else bk)
    barriers = (8 * sets,) if tma_b or scale_tma else ()
    scratch = 0
    if swap:
        row_bytes = k_bytes(a, bk)
        row_stages = sets if short_scale_layout and fp4_acts else token_row_stages(row_bytes, warps, stages)
        streamed = row_stages * row_bytes
        if scale_tma and args.get("As") is not None:
            # The native dot holds the activation scale ring next to the
            # weight transfer barrier. The allocator places the larger one first.
            scale_ring = sets * sb
            barriers = (8, *sorted((*barriers, scale_ring), reverse=True))
        elif short_scale_layout and rows == 128 and not scale_streams:
            # The completion barrier reuses the converted weight scales' slot.
            scratch = rows * sb
        else:
            # The A scale exchange shares the one MMA completion barrier.
            barriers = (max(8, sb), *barriers)
    else:
        streamed = sets * k["BLOCK_SIZE_M"] * bk * a.element_size()
        if not is_triton_greater_or_equal("3.9"):
            # The older warp MMA lowers the scaled activation operand through BF16.
            act_operand = k["BLOCK_SIZE_M"] * bk * 2
        elif b.dtype == FP8_DTYPE and not (tma_b or scale_streams):
            # A synchronous scale load uses a shared conversion tile beside the FP8 operand.
            scratch = rows * sb
    size = sets * per_set + streamed
    if swap and raw_token and fp4_acts and streamed > act_operand:
        # The longer raw token ring is placed first. Align the padded FP4 MMA tile.
        size = shared_memory_end(size, (act_operand,), alignment=min(1024, act_operand // 2))
    else:
        size += act_operand
    return shared_memory_end(size + scratch, barriers)
