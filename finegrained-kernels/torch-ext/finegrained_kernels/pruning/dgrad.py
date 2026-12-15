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

import torch
import triton

from ..compat import is_sm10x, is_triton_greater_or_equal
from .shared import UnsupportedSharedMemoryTarget, persistent_store_smem, shared_memory_end, tcgen05_dot, tma_operands


def warp_partition_warps(default_warps, register_counts, minimum_warps):
    """Warp counts obtained from Triton's warp-specialization register budget."""
    workers = [default_warps] * len(register_counts)
    # Triton uses twice the registers of the largest tensor in a warp partition
    # as its estimate and budgets 2,048 registers per active warp on SM100.
    while True:
        total = default_warps + sum(workers)
        for i, (warps, registers, minimum) in enumerate(zip(workers, register_counts, minimum_warps, strict=True)):
            smaller = warps // 2
            if warps > minimum and 2 * registers // (32 * smaller) <= 2048 // (total - smaller):
                workers[i] = smaller
                break
        else:
            return workers


def warp_partition_state(default_warps, register_counts, minimum_warps):
    # A byte per worker warp, including padding to a complete warpgroup.
    workers = warp_partition_warps(default_warps, register_counts, minimum_warps)
    return 4 * triton.cdiv(sum(workers), 4)


def _pointer_worker_state(warps, elements):
    # Each pointer takes two registers. The TMA producer takes two warps.
    return warp_partition_state(warps, (2 * elements, 0), (1, 2))


def _state_and_barriers(size, state, barriers):
    # The warp ID array is word-aligned. Barriers require 16-byte alignment.
    buffers = [(width, 16) for width in barriers]
    buffers.append((state, 4))
    for width, alignment in sorted(buffers, key=lambda buffer: -buffer[0]):
        size = triton.cdiv(size, alignment) * alignment + width
    return size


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
    return next((size for size in (32, 64, 128, 256, 512, 576) if columns <= size), columns)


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
            return _state_and_barriers(loop, state, transfers + (8,) * fixed)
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
        return _state_and_barriers(stages * b + live_a + indices, state, transfers + queues)

    if tma_a and tma_b:
        live = stages * (a + b) + b * cast_b + indices
        # Each converted operand adds its rank-3 rings, barriers and offset
        # captures. The FP16 paths share two rank-2 barrier captures.
        casts = cast_a + cast_b
        conversion = 72 * cast_a + 84 * cast_b - 32 * (casts == 2)
        captures = 124 + conversion + (subtiles - 1) * (72 + conversion + 56 * (not newer))
        captures += 4 * grouped + 8 * bool(indices)
        if not casts:
            return _state_and_barriers(live + captures, 4, transfers + carried)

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
        return _state_and_barriers(live + captures, state, barriers)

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
            return _state_and_barriers(live + b, state, transfers + fixed)
        if cast_b:
            state = _weight_descriptor_state(c, cast_a, cast_b, newer)
            fixed = (8,) * 5 if cast_a else (16,) + (8,) * 4
            return _state_and_barriers(live + b, state, transfers + fixed)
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


def dgrad_mma_smem(c, args):
    """Shared allocation of the full-precision dense and grouped dgrad loops."""
    if (
        not is_sm10x() or not is_triton_greater_or_equal("3.8") or args["Bs"] is not None
        or args["A"].dtype not in (torch.bfloat16, torch.float16)
        or args["B"].dtype not in (torch.bfloat16, torch.float16)
        or not (args["A"].is_contiguous() and args["B"].is_contiguous())
    ):
        raise UnsupportedSharedMemoryTarget

    k = c.kwargs
    bm, bn, bk = (k[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    stages, warps = c.num_stages, c.num_warps
    subtiles = k.get("N_SUBTILES", 1)
    swap, ws = k.get("SWAP_AB"), k.get("WARP_SPEC")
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
        store = width * min(bm, 64) * min(bk, 32 if 2 < warps < 16 else 64)
        a_ring = sets * a if tma_a or not offset_a and a >= 128 * warps else 0
        if tma_b:
            a_copy = min(a, 512 * warps) if offset_a else a_ring or (0 if warps <= 2 and not split else a)
            return max(_aligned_buffers(sets * b + a_copy, ready, ready * tma_a), store)
        b_copy = min(b, 512 * warps)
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
    threshold = 128 * warps
    a_sync = offset_a or not tma_a and a < threshold
    if not ws or not (tma_a or tma_b):
        if warps == 16 and not (tma_a or tma_b) and cast_b and a < threshold:
            return max(b // subtiles, store)
        a_live = a // subtiles if a_sync else sets * a
        if offset_a and cast_a and not tma_b:
            a_live = 0
        loop = a_live + (sets if tma_b else 1) * b // subtiles
        live = _aligned_buffers(loop, *((ready,) * (tma_a + tma_b if cast_a else (tma_a or tma_b))))
        return max(live, store) if subtiles > 1 or warps == 16 else live
    if tma_a and tma_b:
        captures = 132 + 104 * (subtiles - 1)
        return _aligned_buffers(stages * (a + b) + captures, *((8 * stages,) * (4 * subtiles))) + 4
    a_live = a // subtiles if offset_a or a // subtiles < threshold else sets * a
    loop = stages * a + b if tma_a else stages * b + a_live
    barriers = (8 * stages,) * (2 * subtiles if tma_b else 2)
    if grouped:
        return persistent_store_smem(loop, store, barriers)
    return max(_aligned_buffers(loop, *barriers), store) + 4
