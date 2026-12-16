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

"""Shared and tensor memory for the forward-oriented dgrad MMA tiles."""

from functools import lru_cache
from itertools import combinations

import torch
import triton

from ..compat import is_nvidia, is_sm10x, is_triton_greater_or_equal
from .dgrad_quantized import (
    blackwell_quantized_warp_mma_smem,
    dgrad_mma_v2_quantized_smem,
    hopper_quantized_subtile_smem,
    hopper_quantized_dgrad_smem,
    quantized_dgrad_smem,
    integer_weight_descriptor_subtiles,
)
from .shared import (
    allocated_tmem_columns,
    mma_v2_store_smem,
    persistent_store_smem,
    shared_memory_end,
    sliced_mma_reduction_smem,
    tcgen05_dot,
    tma_operands,
    vectorizable_rows,
    warp_mma_descriptor_smem,
    warp_partition_state,
    warp_partition_warps,
    warp_shared_memory_end,
    wgmma_store_smem,
)


def _pointer_worker_state(warps, elements):
    # Each pointer takes two registers. The TMA producer takes two warps.
    return warp_partition_state(warps, (2 * elements, 0), (1, 2))


def _aligned_buffers(size, *buffers):
    return shared_memory_end(size, (buffer for buffer in buffers if buffer))


def dgrad_tcgen05(c):
    k = c.kwargs
    swap = k.get("SWAP_AB")
    mma_rows = k["BLOCK_SIZE_K"] if swap else k["BLOCK_SIZE_M"]
    return (
        k.get("K_SLICES", 1) == 1
        and (not swap or k["BLOCK_SIZE_M"] >= 8)
        and tcgen05_dot(mma_rows, c.num_warps)
    )


def dgrad_mma_tmem(c, args):
    """Columns of the accumulator and the FP16 activation converted for tcgen05."""
    if not dgrad_tcgen05(c):
        return 0
    k = c.kwargs
    bm, bn, bk = (k[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    swap = k.get("SWAP_AB")
    subtiles = k.get("N_SUBTILES", 1)
    rows, cols = (bk, bm) if swap else (bm, bk)
    row_tiles = triton.cdiv(rows, 128)
    # A 64-by-512 accumulator interleaves two column groups across the two row halves.
    interleaved = rows == 64 and cols > 256
    columns = row_tiles * cols // (2 if interleaved else 1)
    if subtiles > 1 and (rows >= 128 or interleaved) and not is_triton_greater_or_equal("3.9"):
        columns *= 2
    if not swap and args["A"].dtype == torch.float16 and not args.get("INT_BITS"):
        # Both descriptors keep two converted activations live. A pointer feed can reuse the slot.
        copies = subtiles if all(tma_operands(c)) else 1
        columns += row_tiles * copies * bn // (2 * subtiles)
    return allocated_tmem_columns(columns)


def dgrad_descriptor_workers(c, cast_a, cast_b, newer):
    """Warp counts for two reduction subtiles fed from activation and weight descriptors."""
    bm, bn, bk = (c.kwargs[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    decode_regs = bn * bk // (4 if newer else 2)
    workers = ((decode_regs, 1),) if cast_b else ()
    if cast_a:
        convert_regs = 0 if newer else bm * bn // 2
        workers += ((convert_regs, 4),)
    if cast_a and cast_b:
        # A single converted operand can serve both subtiles in one worker.
        workers += ((decode_regs, 1),)
    if not newer:
        # The second accumulator lives in another TMEM allocation.
        workers += ((bm * bk, 4),)
    registers, minimum = zip(*workers, (0, 1), (0, 2), strict=True)
    return warp_partition_warps(c.num_warps, registers, minimum)


def _weight_descriptor_state(c, cast_a, cast_b, newer):
    bm, bn, bk = (c.kwargs[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    subtiles = c.kwargs.get("N_SUBTILES", 1)
    act = (2 * bm * bn // subtiles, 4 if cast_a else 1)
    workers = (act, (0, 2))
    if cast_b and subtiles > 1:
        if not newer:
            workers = ((bm * bk, 4), *workers)
        workers = ((bn * bk // (4 if newer else 2), 1), *workers)
    registers, minimum = zip(*workers, strict=True)
    return warp_partition_state(c.num_warps, registers, minimum)


def _specialized_tcgen05(c, a, b, indices, cast_a, cast_b, offset_a, grouped, newer, width):
    k = c.kwargs
    bm, bn, bk = (k[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    stages, warps = c.num_stages, c.num_warps
    subtiles = k.get("N_SUBTILES", 1)
    sets = stages - 1
    tma_a, tma_b = tma_operands(c)
    ready = 8 * stages
    # One ready and one empty array per descriptor and per reduction subtile.
    transfers = (ready,) * (2 * subtiles)
    carried = (8, 8) * (1 if newer else subtiles)

    if offset_a and not tma_b and subtiles > 1:
        # Each subtile reuses the synchronous operand region. The output
        # layout exchange can take the same space after the MMA.
        store = width * bm * bk // 4
        if cast_a and cast_b:
            return max(a // subtiles, b // subtiles + 8, store)
        return max((a + b) // subtiles + 8 * (not cast_a), store)

    if offset_a and (cast_a or cast_b):
        # The FP16-to-TMEM exchange batches up to 128 values per lane.
        a_copy = min(a // subtiles, 8192 * warps)
        if not tma_b:
            if cast_a and cast_b:
                return b + 8
            return (a_copy if cast_a else 2 * a) + (b if cast_b else 2 * b) + 16
        if cast_a:
            loop = stages * b + a_copy + indices
            fixed = 2 if newer or subtiles == 1 else 4
            if cast_b:
                loop += b
                fixed += 2 * subtiles
            state = _weight_descriptor_state(c, cast_a, cast_b, newer)
            return warp_shared_memory_end(loop, state, transfers + (8,) * fixed)
    if offset_a and not cast_b:
        # Each synchronous activation subtile has a live MMA operand and a refill.
        if not tma_b:
            return 2 * (a + b) + 16
        live_a = 2 * a
        queues = (16,) * subtiles + carried
        if subtiles == 2 and not newer:
            live_a = 3 * a // 2
            queues = (16,) + carried
        state = 4
        if warps == 8 and stages > 2:
            state = (16 if bm >= 128 else 8) if subtiles == 1 else (8 if newer else 16) if bm >= 128 else 4
        state = max(state, _pointer_worker_state(warps, bm * bn // subtiles))
        return warp_shared_memory_end(stages * b + live_a + indices, state, transfers + queues)

    if tma_a and tma_b:
        live = stages * (a + b) + b * cast_b + indices
        # Each converted operand adds its rank-3 rings, barriers and offset
        # captures. The FP16 paths share two rank-2 barrier captures.
        casts = cast_a + cast_b
        conversion = 72 * cast_a + 84 * cast_b - 32 * (casts == 2)
        captures = 124 + conversion + (subtiles - 1) * (72 + conversion + 56 * (not newer))
        captures += 4 * grouped + 8 * bool(indices)
        if not casts:
            return warp_shared_memory_end(live + captures, 4, transfers + carried)

        fixed = 2 + 2 * casts + (subtiles - 1) * (2 * casts + 2 * (not newer))
        barriers = transfers + transfers + (8,) * fixed
        if subtiles == 1:
            if casts == 2:
                decode_regs = b // (4 if newer else 2)
                state = warp_partition_state(warps, (decode_regs, 0, 0), (1, 1, 2))
            else:
                state = 4
        else:
            workers = dgrad_descriptor_workers(c, cast_a, cast_b, newer)
            state = 4 * triton.cdiv(sum(workers), 4)
        return warp_shared_memory_end(live + captures, state, barriers)

    if tma_a:
        # A single descriptor overlaps a pointer-loaded weight tile. A cast weight needs only its decoded copy.
        live = stages * a + (1 if cast_b else 2) * b + indices
        state = _pointer_worker_state(warps, bn * bk)
        if cast_a or cast_b:
            state += 4 * (state > 8)
            if cast_a and cast_b:
                return _aligned_buffers(live, *transfers, 8, 8, 8, 8) + 16 + state
            barriers = (16, 8, 8, 8, 8) if cast_a else (8, 8)
            return _aligned_buffers(live, *transfers, *barriers) + state
        return _aligned_buffers(live, *transfers, 16, 8, 8) + state + 4 * (warps == 8 and bk // bn >= 8)

    if tma_b:
        a_sets = 2 if offset_a else sets if cast_a else stages
        live = a_sets * a + stages * b + indices
        if cast_b and subtiles == 2:
            # Split the reduction between two weight converts. Triton 3.8
            # keeps a separate MMA worker and reuses an activation refill.
            if newer:
                fixed = (8,) * 7 if cast_a else (16, 16) + (8,) * 6
            else:
                fixed = (8,) * 9 if cast_a else (16,) + (8,) * 9
                live -= int(not cast_a) * a // 2
            state = _weight_descriptor_state(c, cast_a, cast_b, newer)
            return warp_shared_memory_end(live + b, state, transfers + fixed)
        if cast_b:
            state = _weight_descriptor_state(c, cast_a, cast_b, newer)
            fixed = (8,) * 5 if cast_a else (16,) + (8,) * 4
            return warp_shared_memory_end(live + b, state, transfers + fixed)
        if cast_a:
            fixed = (8,) * (2 if newer or subtiles == 1 else 4)
            return _aligned_buffers(live, *transfers, *fixed) + 8
        barriers = transfers + (16,) * subtiles + carried
        return shared_memory_end(live, barriers) + _pointer_worker_state(warps, bm * bn // subtiles)

    # With pointer loads on both arms, casts change which operand is fed directly to tensor memory.
    if cast_a and cast_b:
        return sets * a + b // subtiles + 8 + 8 * (subtiles > 1 and stages > 2 and bm == 64 and bn < 128)
    if subtiles > 1 and not newer:
        if cast_a:
            return sets * a + 3 * b // 2 + 24
        if cast_b:
            return (2 * stages - 1) * a // 2 + b + 16 * subtiles
        return (2 * stages - 1) * a // 2 + 3 * b // 2 + 24
    return (sets if cast_a else stages) * a + (1 if cast_b else 2) * b + 16 * subtiles


def _mma_sync_smem(c, args) -> int:
    """Shared memory of the emulated-descriptor and pointer paths on SM8x."""
    meta = c.kwargs
    bm, bn, bk = (meta[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    stages, warps = c.num_stages, c.num_warps
    tma_a, tma_b = tma_operands(c)
    ws = meta.get("WARP_SPEC")
    subtiles = meta.get("N_SUBTILES", 1)
    grouped = "STORE" in args
    split = meta.get("SPLIT_K", 1) > 1
    k_slices = meta.get("K_SLICES", 1)
    output_width = args["C"].element_size()
    cast_a = args["A"].dtype == torch.float16
    a, b = 2 * bm * bn, 2 * bn * bk
    legacy_ws = ws and warps == 16 and not is_triton_greater_or_equal("3.9")
    synchronous = ws and not legacy_ws
    a_stream = not (tma_a or synchronous) and args["A"].data_ptr() % 16 == 0 and a >= 128 * warps
    b_stream = args["B"].stride(-1) != 1 and not synchronous
    a_live = (stages - 1) * a if a_stream else a
    b_exchange = min(b, 512 * warps * (2 if bn >= 64 and bk == 8 * warps else 1))
    b_live = (stages - 1) * b if b_stream else b_exchange if grouped and tma_b else b

    if k_slices > 1:
        # An asynchronously loaded activation ring can double as the layout
        # exchange after the reduction. With an emulated A descriptor, the
        # exchange shares its scratch with the synchronous activation instead.
        if b_stream:
            exchange = a if output_width == 4 else 2 * a // k_slices
            scratch = a_live if a_stream else min(exchange, 1024 * warps)
            return b_live + scratch
        loop = (a_live if a_stream else 0) + 32 * min(bk, 128)
        return max(loop, output_width * min(bm, 16) * min(bk, 64))
    if meta.get("SWAP_AB") and not b_stream:
        # The weight enters the swapped dot through an exchange sized
        # for the active warps, instead of a shared-memory operand tile.
        b_exchange = 4 * min(bm, 8) * min(bk, 32 if warps <= 2 else 64)
        width = 4 if split else output_width
        if output_width == 4:
            store = width * min(bm * bk, 2048 * warps)
        else:
            rows = min(bm, 8) if split else bm
            cols = bk if split or warps >= 4 else min(bk, 256)
            store = width * rows * cols
        return max((a_live if a_stream else 0) + b_exchange, store)
    # A cast from synchronous FP16 reuses the weight staging region.
    if legacy_ws:
        # The older pipeliner keeps a separate ring for each async operand subtile.
        if a_stream:
            a_live *= subtiles
        if b_stream:
            b_live *= subtiles
    loop = (max(a_live, b_live) if cast_a and not (a_stream or b_stream) else a_live + b_live) // subtiles
    if output_width == 4:
        store = mma_v2_store_smem(bm, bk, bk, warps, output_width, chained=subtiles > 1)
    else:
        store = output_width * min(bm, 64) * min(bk, 64)
        if legacy_ws:
            # A full warp of vectorized stores holds 256 BF16 or FP16 values.
            # A wider two-subtile dot reuses one half of that exchange.
            cols = min(bk, 256)
            rows = min(bm, 64) if subtiles > 1 and bk >= 256 else bm
            store = output_width * rows * cols
    return max(loop, store)


def dgrad_wgmma(c):
    meta = c.kwargs
    bm, bk = meta["BLOCK_SIZE_M"], meta["BLOCK_SIZE_K"]
    rows, cols = (bk, bm) if meta.get("SWAP_AB") else (bm, bk)
    return rows >= 64 and cols >= 8 and c.num_warps >= 4 and meta.get("K_SLICES", 1) == 1


@lru_cache(maxsize=256)
def _hopper_warpgroup_ring_end(a_ring, b_ring, store, subtiles):
    """Place the operand rings and the two consumers' scratch allocations."""
    # The allocator initially overlays the two consumer slots because each
    # belongs to a separate region. All sizes here satisfy the rings' alignment.
    buffers = [(a_ring, False), (b_ring, False)] * subtiles + [(store, True)] * 2
    buffers.sort(key=lambda buffer: (-buffer[0], buffer[1]))
    sizes, scratch = zip(*buffers, strict=True)
    offset = 0
    starts = []
    placed_scratch = False
    for size, is_scratch in zip(sizes, scratch, strict=True):
        if is_scratch and placed_scratch:
            starts.append(offset - size)
        else:
            starts.append(offset)
            offset += size
        placed_scratch |= is_scratch

    # Asynchronous consumers turn that overlay into a physical conflict.
    # As in Triton's allocator, keep the first color in place and move the
    # other buffers past the end of their current neighbors.
    while True:
        conflicts = [[] for _ in starts]
        for i, j in combinations(range(len(starts)), 2):
            if starts[i] < starts[j] + sizes[j] and starts[j] < starts[i] + sizes[i]:
                conflicts[i].append(j)
                conflicts[j].append(i)
        if not any(conflicts):
            return max(start + size for start, size in zip(starts, sizes, strict=True))
        first_color = set()
        for i, neighbors in enumerate(conflicts):
            if first_color.isdisjoint(neighbors):
                first_color.add(i)
            else:
                starts[i] = max(starts[j] + sizes[j] for j in neighbors)


def _hopper_specialized_wgmma_smem(c, args):
    """One producer warpgroup and two WGMMA consumer warpgroups."""
    bm, bn, bk = (c.kwargs[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    stages = c.num_stages
    subtiles = c.kwargs.get("N_SUBTILES", 1)
    cast_a, cast_b = (args[name].dtype == torch.float16 for name in ("A", "B"))
    a_tile, b_tile = 2 * bm * bn, 2 * bn * bk
    width = args["C"].element_size()
    # Each consumer exchanges its FP32 output tile or one 64-column panel
    # for a 16-bit output. Its store can reuse
    # the scratch left by the two consumers' FP16 weight conversions.
    store_cols = bk if width == 4 else min(64, bk)
    scratch = width * bm * store_cols
    if args["Bs"] is not None:
        # The producer stages encoded weights. Each consumer decodes a BF16
        # tile into the same slot it later uses for the epilogue exchange.
        b_tile = bn * bk * (args["INT_BITS"] or 8) // 8
        scratch = max(scratch, 2 * bn * bk)
        queue_count = 10
    else:
        scratch = max(scratch, b_tile // subtiles * cast_b)
        queue_count = 5 * subtiles * (1 + (cast_a or cast_b))
    rings = _hopper_warpgroup_ring_end(stages * a_tile // subtiles, stages * b_tile // subtiles, scratch, subtiles)
    queues = (8 * stages,) * queue_count
    # The byte IDs for two worker warpgroups follow the last queue.
    return shared_memory_end(rings, queues) + 8


def _hopper_wgmma_smem(c, args):
    """Shared rings and register layouts of the Hopper warp-group dot."""
    m = c.kwargs
    bm, bn, bk = (m[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    swap = m.get("SWAP_AB", False)
    stages, warps = c.num_stages, c.num_warps
    cast_a, cast_b = (args[name].dtype == torch.float16 for name in ("A", "B"))
    tma_a, tma_b = tma_operands(c)
    a_tile, b_tile = 2 * bm * bn, 2 * bn * bk
    grouped = "STORE" in args
    split = m.get("SPLIT_K", 1) > 1
    width = 4 if split or grouped else args["C"].element_size()
    offset_a = args["A"].data_ptr() % 16 != 0
    a_sets, b_sets = stages - int(cast_a), stages - int(cast_b)
    a = (a_sets + int(cast_a and swap)) * a_tile
    if offset_a or swap and not tma_a and a_tile < 128 * warps:
        a = a_tile
    b = b_sets * b_tile if tma_b else 0
    if not (tma_b and (not cast_b or swap)):
        if swap and cast_b:
            exchange = min(b_tile, (1024 if warps == 16 and bn > bk and bk > 64 else 512) * warps)
            if not is_triton_greater_or_equal("3.9") and not (cast_a or offset_a) and b_tile >= 65536:
                exchange = b_tile // 2
            b += exchange
            if cast_a:
                a -= min(a_tile, exchange)
        else:
            b += b_tile

    if offset_a and not swap and cast_a:
        if cast_b or not tma_b:
            # Synchronous activation conversion can reuse the weight's scratch.
            a = max(0, a - b_tile)
        elif bn >= 128:
            # With a descriptor B, the FP16 conversion exchanges one warp-group panel.
            panel_warps = 2 * warps if bn >= 256 and not is_triton_greater_or_equal("3.9") else warps
            panel_rows = min(bm, 16 * panel_warps)
            full_panel = warps == 16 or warps > 4 and bm <= 64 and bn <= 128
            panel_cols = bn if full_panel else bn // 2
            a = 2 * panel_rows * panel_cols
    ready_a, ready_b = 8 * a_sets * tma_a, 8 * b_sets * tma_b
    split_queues = tma_a and tma_b and (cast_a != cast_b or cast_a and not swap)
    queues = tuple(sorted((ready_a, ready_b), reverse=True)) if split_queues else (max(ready_a, ready_b),)
    subtiles = m.get("N_SUBTILES", 1)
    if subtiles > 1:
        # The carried accumulator exchanges layouts only when the next MMA
        # uses a different warp-group order. The weight tiles share a slot.
        exchange = 4 * min(bm, 64) * min(bk, 2 * warps) if bm < 16 * warps else 0
        if offset_a and tma_b:
            # The subtiles reuse the synchronous activation slot.
            a = a_tile // subtiles
            if cast_a:
                if cast_b:
                    weight_tile = b_tile // subtiles
                    # With a full weight subtile of activation scratch left over,
                    # the next accumulator exchange fits beside the converted weight.
                    reusable = a >= 2 * weight_tile and warps == 16
                    a = max(a - weight_tile, exchange) if reusable else max(0, a - weight_tile) + exchange
                else:
                    a = max(a, exchange)
            else:
                a += exchange
        else:
            if offset_a and not cast_a:
                a //= subtiles
            a += exchange
        if not tma_b or cast_b:
            b -= b_tile // subtiles
    loop = _aligned_buffers(a + b, *(queues * subtiles))
    # FP32 stores exchange one WGMMA layout across the participating warps.
    store = wgmma_store_smem(bm, bk, warps, width)
    if offset_a and swap and cast_b and not tma_b:
        store = min(store, 2048 * warps)
    return max(loop, store)


def _hopper_sliced_smem(c, args):
    """Warp-MMA exchanges before and after a sliced Hopper dot."""
    meta = c.kwargs
    bm, bn, bk = (meta[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    sets, warps = c.num_stages - 1, c.num_warps
    slices = meta["K_SLICES"]
    tma_a, tma_b = tma_operands(c)
    a, b = 2 * bm * bn, 2 * bn * bk
    if args["A"].data_ptr() % 16:
        panel = max(512 * warps, min(1024 * warps, 4096))
        a_live = min(a // (2 if warps < slices else 1), panel) if tma_b else 0
    else:
        a_live = sets * a if tma_a or a >= 128 * warps else a if tma_b else 0
    # The weight crosses to the warp layout one reduction slice at a time.
    lanes = min(warps, 8) * min(warps, slices)
    exchange = min(b, (1024 if warps >= 8 else 512) * lanes)
    loop = _aligned_buffers(a_live + (sets * b if tma_b else exchange), *((8 * sets,) * (tma_a + tma_b)))
    reduction = sliced_mma_reduction_smem(bm, bk, slices, warps)
    store = args["C"].element_size() * bm * min(bk, 64)
    return max(loop, reduction, store)


def _hopper_narrow_warp_mma_smem(c, args):
    """Buffers in the warp-MMA loop left by the Hopper specialization pass."""
    meta = c.kwargs
    bm, bn, bk = (meta[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    warps, stages = c.num_warps, c.num_stages
    subtiles = meta.get("N_SUBTILES", 1)
    tma_a, tma_b = tma_operands(c)
    a, b = 2 * bm * bn // subtiles, 2 * bn * bk // subtiles
    cast_a = args["A"].dtype == torch.float16
    cast_b = args["B"].dtype == torch.float16
    width = 4 if "STORE" in args or meta.get("SPLIT_K", 1) > 1 else args["C"].element_size()
    store = mma_v2_store_smem(bm, bk, bk, warps, width, chained=subtiles > 1)

    if warps == 4:
        # The loop stays synchronous. Descriptors and register casts can reuse
        # the staging slot after the operand has moved into registers.
        a_or_b = tma_a or cast_a or tma_b and cast_b
        loop = max(a + 8 * tma_a, b + 8 * tma_b) if a_or_b else a + b
        return max(loop, store)

    sets = stages - 1
    # Separate rings stay live for both subtiles. A synchronous activation
    # reuses one slot, as does a pointer-fed weight.
    stream_a = tma_a or args["A"].data_ptr() % 16 == 0 and a >= 128 * warps
    a_live = sets * subtiles * a if stream_a else a
    b_live = sets * subtiles * b if tma_b else b
    live = max(a_live, b_live) if cast_a and not (tma_b or stream_a) else a_live + b_live
    queues = (8 * sets,) * (subtiles * (tma_b + (tma_a and cast_a)))
    return max(_aligned_buffers(live, *queues), store)


def dgrad_mma_smem(c, args):
    """Shared allocation of the dense and grouped dgrad loops."""
    a, b = args["A"], args["B"]
    if not is_triton_greater_or_equal("3.8") or a.dtype not in (torch.bfloat16, torch.float16):
        return None
    major, minor = torch.cuda.get_device_capability() if is_nvidia() else (0, 0)
    if args["Bs"] is not None:
        # On warp MMA and WGMMA, aligned row padding preserves the operand copy layout.
        padded_rows = major in (8, 9, 12)
        if not (a.is_contiguous() or padded_rows and vectorizable_rows(a)):
            return None
        weight_row_major = b.is_contiguous() or padded_rows and vectorizable_rows(b)
        integer = args["INT_BITS"]
        mxfp4 = (
            major == 8 and not integer and args["WEIGHT_VALUES_PER_BYTE"] > 1
            and args["Bs"].dtype == torch.uint8 and not args["SWIZZLED_SCALES"]
        )
        if major == 8 and (integer or minor == 9 or mxfp4) and weight_row_major:
            meta = c.kwargs
            if meta.get("WARP_SPEC") or meta.get("SWAP_AB"):
                return None
            if any(meta.get(axis, 1) > 1 for axis in ("K_SLICES", "N_SUBTILES")):
                return None
            if not (integer or mxfp4) and meta.get("SPLIT_K", 1) > 1:
                return None
            if integer:
                zeros = args.get("Bz")
                if zeros is not None and (zeros.dtype not in (torch.uint8, torch.int32) or not zeros.is_contiguous()):
                    return None
                if args.get("BsGlobal") is not None and minor != 9:
                    return None
            return dgrad_mma_v2_quantized_smem(c, args, mxfp4=mxfp4)
        if major in (9, 12) and weight_row_major:
            meta = c.kwargs
            zeros = args.get("Bz")
            symmetric = zeros is None and args.get("Perm") is None and args.get("BsGlobal") is None
            if meta.get("WARP_SPEC"):
                one_tile = meta.get("N_SUBTILES", 1) == 1
                if major == 12 and integer == 8 and symmetric and one_tile:
                    return blackwell_quantized_warp_mma_smem(c, args)
                if (
                    major == 9 and c.num_warps == 4 and one_tile and symmetric and "STORE" not in args
                    and meta["BLOCK_SIZE_M"] == 64 and all(tma_operands(c)) and not args["SWIZZLED_SCALES"]
                ):
                    bn, bk = meta["BLOCK_SIZE_N"], meta["BLOCK_SIZE_K"]
                    fp8 = (
                        not integer and args["WEIGHT_VALUES_PER_BYTE"] == 1
                        and args["SCALE_GROUP_K"] == 32 and args["Bs"].dtype in (torch.float32, torch.uint8)
                    )
                    scales = bn * max(1, bk // args["SCALE_GROUP_K"])
                    if integer and bk <= 128 and scales <= 64 or fp8 and (bn, bk) == (32, 64):
                        return _hopper_specialized_wgmma_smem(c, args)
                if major == 9 and c.num_warps >= 8 and meta.get("N_SUBTILES") == 2:
                    indices = args.get("ScatterIdx")
                    fp4 = not integer and args["WEIGHT_VALUES_PER_BYTE"] == 2 and args["Bs"].dtype == torch.uint8
                    fp8_tensor = (
                        not integer and args["WEIGHT_VALUES_PER_BYTE"] == 1 and args["Bs"].dtype == torch.float32
                        and args["Bs"].stride()[-2:] == (0, 0)
                    )
                    if (
                        a.dtype == torch.bfloat16 and (args["C"].dtype == torch.bfloat16 or "STORE" in args)
                        and vectorizable_rows(a, alignment=32) and vectorizable_rows(b, alignment=32)
                        and symmetric and not args["SWIZZLED_SCALES"] and args["SCALE_ROW_DIV"] == 1
                        and ((fp4 or fp8_tensor) and args["SCALE_GROUP_K"] == 32
                             or integer == 4 and args["SCALE_GROUP_K"] == 128)
                        and not meta.get("SWAP_AB") and meta.get("K_SLICES", 1) == 1
                        and not meta.get("PACKED_SCHEDULE") and (indices is None or indices.dtype == torch.int32)
                    ):
                        return hopper_quantized_subtile_smem(c, args, dgrad_wgmma(c))
                # Hopper's eight- and sixteen-warp single-tile loops have no warp partitions in Triton 3.8/3.9 TTGIR.
                if not (major == 9 and c.num_warps >= 8 and one_tile):
                    return None
            rounded_int = integer == 4 and zeros is None and args.get("Perm") is None
            direct_int = integer and (args.get("BsGlobal") is None or rounded_int) and (
                zeros is None or zeros.dtype in (torch.uint8, torch.int32) and zeros.is_contiguous()
            )
            if major == 9:
                wgmma = dgrad_wgmma(c)
                if args["SWIZZLED_SCALES"] or integer and not direct_int:
                    return None
                if meta.get("K_SLICES", 1) > 1:
                    if (
                        "STORE" not in args and a.dtype == args["C"].dtype == torch.bfloat16 and symmetric
                        and vectorizable_rows(a, alignment=32) and vectorizable_rows(b, alignment=32)
                        and args["SCALE_ROW_DIV"] == 1
                        and (
                            integer == 8 and args["SCALE_GROUP_K"] == 128 and args["Bs"].dtype == torch.bfloat16
                            or not integer and args["WEIGHT_VALUES_PER_BYTE"] == 1
                            and args["Bs"].dtype == torch.float32 and args["SCALE_GROUP_K"] == 32
                            and args["Bs"].stride()[-2:] == (0, 0)
                        )
                    ):
                        return quantized_dgrad_smem(c, args, False)
                    return None
                if meta.get("SWAP_AB"):
                    fp8_affine = (
                        not integer and args["WEIGHT_VALUES_PER_BYTE"] == 1 and args["Bs"].dtype == torch.float32
                    )
                    if (
                        not integer and symmetric and args["WEIGHT_VALUES_PER_BYTE"] == 2
                        and args["Bs"].dtype == torch.uint8 and args["SCALE_GROUP_K"] == 32
                        and a.dtype == args["C"].dtype == torch.bfloat16 and "STORE" not in args
                        and not meta.get("WARP_SPEC")
                        and vectorizable_rows(a, alignment=32) and vectorizable_rows(b, alignment=32)
                    ):
                        return hopper_quantized_dgrad_smem(c, args, wgmma)
                    if not (integer and symmetric or fp8_affine):
                        return None
                    if not wgmma:
                        return quantized_dgrad_smem(c, args, False)
                return hopper_quantized_dgrad_smem(c, args, wgmma)
            exponent_fp8 = (
                not integer and args["WEIGHT_VALUES_PER_BYTE"] == 1
                and args["Bs"].dtype == torch.uint8 and not args["SWIZZLED_SCALES"]
            )
            if (exponent_fp8 or direct_int) and not meta.get("SWAP_AB") and meta.get("K_SLICES", 1) == 1:
                return blackwell_quantized_warp_mma_smem(c, args)
            # The symmetric decode needs only the weight and activation rings.
            if integer and symmetric:
                return quantized_dgrad_smem(c, args, False)
            if integer or args["Bs"].dtype != torch.float32 and args["WEIGHT_VALUES_PER_BYTE"] == 1:
                return None
            return quantized_dgrad_smem(c, args, False)
        if not (is_sm10x() and b.is_contiguous()):
            return None
        tcgen = dgrad_tcgen05(c)
        meta = c.kwargs
        subtiles = meta.get("N_SUBTILES", 1)
        descriptors = tma_operands(c)
        if (
            not tcgen and meta.get("WARP_SPEC") and (subtiles > 1 or any(descriptors))
            and a.dtype == torch.bfloat16 and a.data_ptr() % 16 == 0 and b.data_ptr() % 16 == 0
            and all(args.get(name) is None for name in ("Bz", "Perm", "BsGlobal"))
            and not args["SWIZZLED_SCALES"] and (
                integer or args["WEIGHT_VALUES_PER_BYTE"] > 1
                or args["Bs"].dtype == torch.float32 and (subtiles == 1 or args["SCALE_ROW_DIV"] == 1)
            )
        ):
            return blackwell_quantized_warp_mma_smem(c, args)
        affine_subtiles = subtiles > 1 and all(descriptors) and not integer and not args["SWIZZLED_SCALES"]
        fp4_subtiles = affine_subtiles and args["WEIGHT_VALUES_PER_BYTE"] > 1
        exponent_subtiles = affine_subtiles and args["Bs"].dtype == torch.uint8 and (
            args["SCALE_GROUP_K"] == 32 or args["SCALE_GROUP_K"] == args["SCALE_ROW_DIV"] == 128
        )
        integer_subtiles = subtiles > 1 and integer in (2, 4) and (
            all(descriptors) or descriptors[1] and args["Bs"].dtype == torch.bfloat16
            and integer_weight_descriptor_subtiles(c, scatter=args.get("ScatterIdx"))
        )
        if subtiles > 1 or meta.get("WARP_SPEC") and any(descriptors):
            if not tcgen or a.dtype != torch.bfloat16:
                return None
            # FP4 applies the second-level scale after the accumulator leaves the loop.
            if args.get("BsGlobal") is not None and not fp4_subtiles:
                return None
            aligned = a.data_ptr() % 16 == 0 and b.data_ptr() % 16 == 0
            if subtiles > 1 and not aligned:
                return None
            if any(descriptors):
                separate_queues = (
                    fp4_subtiles or exponent_subtiles or integer_subtiles
                    or descriptors[1] and args["Bs"].dtype == torch.float32 and not integer
                )
                if not (all(descriptors) or aligned) or subtiles > 1 and not separate_queues:
                    return None
                if args.get("Bz") is not None or args.get("Perm") is not None:
                    return None
                if integer and not descriptors[1] and not is_triton_greater_or_equal("3.9"):
                    return None
        return quantized_dgrad_smem(c, args, tcgen)
    hopper = major == 9
    if b.dtype not in (torch.bfloat16, torch.float16) or not (
        a.is_contiguous() or hopper and vectorizable_rows(a, alignment=32)
    ):
        return None
    b_rows = b.is_contiguous() or hopper and vectorizable_rows(b, alignment=32)
    if hopper and b_rows:
        if dgrad_wgmma(c):
            if c.kwargs.get("WARP_SPEC") and c.num_warps == 4:
                return _hopper_specialized_wgmma_smem(c, args)
            return _hopper_wgmma_smem(c, args)
        k = c.kwargs
        subtiles = k.get("N_SUBTILES", 1)
        if k.get("WARP_SPEC") and not k.get("SWAP_AB") and k["BLOCK_SIZE_M"] < 64:
            if c.num_warps == 4 or subtiles > 1:
                return _hopper_narrow_warp_mma_smem(c, args)
        if subtiles > 1 or k.get("WARP_SPEC") and (k.get("SWAP_AB") or c.num_warps == 4):
            return None
        if k.get("K_SLICES", 1) > 1:
            return _hopper_sliced_smem(c, args)
    if major == 8:
        if b.is_contiguous() or b.stride(-2) == 1 and b.data_ptr() % 16 == 0 and "STORE" not in args:
            return _mma_sync_smem(c, args)
    sm12x = major == 12
    if not (hopper or is_sm10x() or sm12x) or not b_rows:
        return None

    k = c.kwargs
    bm, bn, bk = (k[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    stages, warps = c.num_stages, c.num_warps
    subtiles = k.get("N_SUBTILES", 1)
    swap, ws = k.get("SWAP_AB"), k.get("WARP_SPEC") and not hopper
    sliced = k.get("K_SLICES", 1) > 1
    split = k.get("SPLIT_K", 1) > 1
    a, b = 2 * bm * bn, 2 * bn * bk
    grouped = "STORE" in args
    indices = 4 * bm if args.get("ScatterIdx") is not None else 0
    cast_a, cast_b = (args[key].dtype == torch.float16 for key in ("A", "B"))
    offset_a = args["A"].data_ptr() % 16 != 0
    newer = is_triton_greater_or_equal("3.9")
    tma_a, tma_b = tma_operands(c)
    tc = dgrad_tcgen05(c)
    sets = stages - 1
    ready = 8 * sets

    # Split reductions and grouped dgrad exchange their output in FP32.
    width = 4 if grouped or split else args["C"].element_size()
    if tc and ws:
        return _specialized_tcgen05(c, a, b, indices, cast_a, cast_b, offset_a, grouped, newer, width)
    if tc and not swap:
        if cast_a or cast_b:
            # The converted activation moves to tensor memory. The converted weight occupies a single shared tile.
            a_sets = (1 if cast_a else 2) if offset_a else sets if cast_a else stages
            b_sets = 1 + sets * tma_b if cast_b else stages if tma_b else 2
            barriers = (8 * a_sets * tma_a, (ready if cast_b else 8 * stages) * tma_b)
            if cast_a and cast_b:
                barriers = (max(barriers),)
            a_live = min(a, 8192 * warps) if offset_a and cast_a else a_sets * a
            return _aligned_buffers(a_live + b_sets * b, *sorted((16, *barriers), reverse=True))
        a_sets = 2 if offset_a else stages
        return _aligned_buffers(a_sets * a + (stages if tma_b else 2) * b, 8 * stages * (tma_a or tma_b), 16)

    if swap:
        if tc:
            # Swapping puts the converted activation on the right and stages it through shared.
            alignment = min(1024, 16 * bn)
            if tma_b and (cast_a or cast_b or offset_a):
                a_live = a * (int(cast_a or offset_a) + sets * int(not offset_a))
                b_live = b * (sets + int(cast_b))
                # The ready array follows the weight-decode barrier when the activation ring
                # sorts first among these remaining allocations.
                if cast_b and not offset_a and sets * a < b and (not cast_a or tma_a):
                    return triton.cdiv(b_live + 8, alignment) * alignment + a_live + ready
                barriers = (8, ready) if tma_a or not cast_b or not offset_a else (ready, 8)
                return _aligned_buffers(a_live + b_live, *barriers)
            if tma_b:
                return _aligned_buffers(stages * (a + b), 8 * stages, 16)
            if tma_a:
                return triton.cdiv(b + 8, alignment) * alignment + (sets + int(cast_a)) * a + ready
            return (1 if offset_a else sets + int(cast_a)) * a + b + 8
        store_cols = 32 if 2 < warps < 16 else 64
        if hopper and offset_a and not tma_b and warps == 2 and bk <= 64 and width == 2:
            store_cols = 32  # The synchronous two-warp exchange retains half of the output panel.
        store = width * min(bm, 64) * min(bk, store_cols)
        a_ring = sets * a if tma_a or not offset_a and a >= 128 * warps else 0
        if tma_b:
            a_copy = min(a, 512 * warps) if offset_a else a_ring or (0 if warps <= 2 and not split else a)
            return max(_aligned_buffers(sets * b + a_copy, ready, ready * tma_a), store)
        b_copy = min(b, 512 * warps)
        if sm12x or hopper:
            # The swapped MMA v2 exchange and the activation ring overlap in
            # lifetime. Split-K stores repack up to 512 FP32 values per warp.
            loop = _aligned_buffers(a_ring + b_copy, ready * tma_a)
            output = width * min(bm * bk, 512 * warps) if split else store
            return max(loop, output)
        loop = b_copy if a_ring < b_copy else _aligned_buffers(a_ring + b_copy, ready * tma_a)
        size = max(loop, store)
        return _aligned_buffers(size + a, ready) if not newer and tma_a and a < 128 * warps else size

    if sliced:
        # Warps exchange their partial reduction, and a pointer activation can reuse that region.
        reduction = 32 * min(bk, 128)
        a_live = sets * a if not offset_a else min(a, max(reduction, 512 * warps)) if tma_b else 0
        loop = _aligned_buffers(a_live + (sets * b if tma_b else reduction), *((ready,) * (tma_a + tma_b)))
        return max(loop, width * bm * min(bk, 64))

    store = (
        width * bm * min(bk, 64 if tma_a != tma_b else 128)
        if warps == 16 else min(width * bm * bk, 256 * width * warps)
    )
    fp32_store = sm12x and width == 4 and not grouped
    if sm12x and (subtiles > 1 or fp32_store):
        store = mma_v2_store_smem(bm, bk, bk, warps, width, chained=subtiles > 1)
    threshold = 128 * warps
    a_sync = offset_a or not tma_a and a < threshold
    if not ws or not (tma_a or tma_b):
        converted_in_registers = cast_a if hopper else cast_b
        if warps == 16 and not (tma_a or tma_b) and converted_in_registers and a < threshold:
            return max(b // subtiles, store)
        a_live = a // subtiles if a_sync else sets * a
        if offset_a and cast_a and not tma_b:
            a_live = 0
        loop = a_live + (sets if tma_b else 1) * b // subtiles
        live = _aligned_buffers(loop, *((ready,) * (tma_a + tma_b if cast_a else (tma_a or tma_b))))
        return max(live, store) if subtiles > 1 or warps == 16 or fp32_store else live
    if tma_a and tma_b:
        return warp_mma_descriptor_smem(stages, a + b, subtiles)
    a_live = a // subtiles if offset_a or a // subtiles < threshold else sets * a
    loop = stages * a + b if tma_a else stages * b + a_live
    barriers = (8 * stages,) * (2 * subtiles if tma_b else 2)
    if grouped or sm12x:
        return persistent_store_smem(loop, store, barriers)
    return max(_aligned_buffers(loop, *barriers), store) + 4
