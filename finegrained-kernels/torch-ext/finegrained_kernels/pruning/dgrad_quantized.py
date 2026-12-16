"""Shared allocations of the register-decoded dgrad operand."""

import torch
import triton

from ..compat import is_triton_greater_or_equal
from .layout import (
    mma_v2_integer_decode_scratch,
    mma_v2_output_scratch,
    mma_v2_sliced_a_scratch,
    wgmma_fp4_weight_scratch,
    wgmma_output_scratch,
)
from .shared import (
    mma_v2_store_smem,
    persistent_store_smem,
    shared_memory_end,
    sliced_mma_reduction_smem,
    tma_operands,
    warp_partition_state,
    warp_partition_warps,
    warp_shared_memory_end,
    wgmma_store_smem,
)


def _scalar_activation_rows(a):
    # A 16-byte stride without 32-byte alignment uses the scalar activation layout.
    return a.stride(-2) * a.element_size() % 32 != 0


def _synchronous_dgrad_rows(a, descriptor):
    return a.data_ptr() % 16 != 0 or not descriptor and _scalar_activation_rows(a)


def dgrad_mma_v2_quantized_smem(c, args, *, mxfp4):
    """Decoded-weight exchange and store for SM8x with emulated descriptors."""
    bm, bn, bk = (c.kwargs[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    warps, sets = c.num_warps, c.num_stages - 1
    values = bn * bk
    activation = 2 * bm * bn
    descriptor_a, descriptor_b = tma_operands(c)
    synchronous_a = _synchronous_dgrad_rows(args["A"], descriptor_a) or activation < 128 * warps
    if not descriptor_a and not synchronous_a:
        activation *= sets
    bits = args["INT_BITS"]
    fp4 = not bits and args["WEIGHT_VALUES_PER_BYTE"] > 1
    decoded = 2 * values
    if bits:
        packed = sets * values * bits // 8
        zeros = args.get("Bz")
        rounded = bits == 4 and args.get("BsGlobal") is not None
        if zeros is not None and zeros.element_size() == 4:
            packed += 4 * sets * bn * max(1, bk // args["SCALE_GROUP_K"])
        if bits in (2, 4) and not rounded:
            # The byte zero point changes the K span of the decoded register repetition.
            byte_zeros = zeros is not None and zeros.element_size() == 1
            k_span = 8 if byte_zeros else 16
            decoded = min(decoded, (2048 if bk == k_span * warps else 1024) * warps)
    else:
        packed = 0
        if not fp4 and args["Bs"].dtype == torch.float32:
            # The affine scale tile is pipelined beside the FP32-scale decode.
            scale_groups = max(1, bk // args["SCALE_GROUP_K"])
            packed = sets * 4 * bn * scale_groups
        elif not fp4:
            # Exponent-scaled FP8 exchanges the encoded values before decoding.
            lane_exchange = 512 * warps
            if warps == 16 and bn >= 256 and bk == 64:
                lane_exchange = values
            if descriptor_b and "STORE" not in args and bn == 128:
                if bm == 128 and bk == 64:
                    lane_exchange = values
                elif not descriptor_a and bm >= 128 and bk >= 128:
                    lane_exchange = 4096 * warps
            decoded = min(values, lane_exchange)
        if args["A"].dtype == torch.float16 and (descriptor_a or mxfp4 and synchronous_a):
            # The descriptor or synchronous A exchange ends before decoded B.
            activation, decoded = max(activation, decoded), 0
    width = args["C"].element_size()
    split = c.kwargs.get("SPLIT_K", 1) > 1
    if mxfp4 or split or bits and (zeros is not None or rounded or args.get("Perm") is not None):
        store = _dgrad_output_smem(bm, bk, warps, args, split=split, matrix_store=False)
        return max(activation + packed + decoded, store)
    if width == 2 and (warps == 16 or not bits and warps == 8 and bk >= 128 and bm >= 256):
        store = 2 * bm * min(bk, 256)
    else:
        store = mma_v2_store_smem(bm, bk, bk, warps, width)
    if bits and width == 2 and bm <= 32 * warps and bk <= 128:
        # Vectorized contiguous stores can retain the whole shared row span.
        store = max(store, 2 * bm * min(bk, 16 * warps))
    return max(activation + packed + decoded, store)


def _swapped_tcgen_smem(c, packed, decoded, a_tile, b_ring, scale, *, cast_a, offset_a, integer):
    bn = c.kwargs["BLOCK_SIZE_N"]
    tma_a, tma_b = tma_operands(c)
    stages, warps = c.num_stages, c.num_warps
    ready = 8 * (stages - 1)
    a_ring = 0 if offset_a else (stages - 1) * a_tile
    alignment = min(1024, 16 * bn)
    if tma_b and not tma_a and (offset_a or cast_a):
        # A synchronous or converted activation is live alongside the
        # decoded weight. The larger ring is allocated before these tiles.
        converted = decoded + a_tile + 8
        descriptor_alignment = min(1024, 8 * packed // bn)
        base = (
            triton.cdiv(b_ring + converted, 16) * 16
            if b_ring > converted
            else triton.cdiv(converted, descriptor_alignment) * descriptor_alignment + b_ring
        )
        return shared_memory_end(base + a_ring + scale, (ready,))
    if offset_a or cast_a:
        a_ring += a_tile
    if tma_b or tma_a and not b_ring:
        base = triton.cdiv(decoded + 8, alignment) * alignment
        return shared_memory_end(base + b_ring + a_ring + scale, (ready,))
    if b_ring and (tma_a or integer in (2, 4) and decoded <= 1024 * warps):
        base = triton.cdiv(decoded + 16 + b_ring, alignment) * alignment
        return shared_memory_end(base + a_ring + scale, (ready,) if tma_a else ())
    return shared_memory_end(decoded + b_ring + a_ring + scale, (8,))


def _descriptor_subtile_queues(stages, newer):
    # Ready and empty for both operands in each subtile. Triton 3.8 has
    # one extra pair between the accumulator and output partitions.
    return (8 * stages,) * 8 + (8,) * (6 if newer else 8)


def _descriptor_subtile_captures(args, newer):
    grouped = "STORE" in args
    gathered = args.get("ScatterIdx") is not None
    if newer:
        return 392 + 4 * grouped + 8 * gathered
    return 448 + (8 if gathered else 4 * grouped)


def _descriptor_subtile_workers(c, newer):
    bm, bn, bk = (c.kwargs[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    decode = bn * bk // 4  # One BF16 weight subtile.
    if newer:
        return warp_partition_warps(c.num_warps, (decode, 0, 0), (1, 1, 2))
    return warp_partition_warps(c.num_warps, (decode, bm * bk, 0, 0), (1, 4, 1, 2))


def _integer_descriptor_subtile_smem(c, args, rings):
    """INT2/4 operand and decode exchanges in a two-subtile descriptor loop."""
    bm, bn, bk = (c.kwargs[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    stages, warps = c.num_stages, c.num_warps
    rings += 4 * bm if args.get("ScatterIdx") is not None else 0
    newer = is_triton_greater_or_equal("3.9")
    queues = _descriptor_subtile_queues(stages, newer)
    if not newer:
        workers = _descriptor_subtile_workers(c, False)
        state = 4 * triton.cdiv(sum(workers), 4)
        return warp_shared_memory_end(rings + 2 * 1024 * warps, state, queues)

    values = bn * bk
    exchange = min(values, 1024 * warps)
    store = args["C"].element_size() * bm * bk // 4
    if values >= 32768 or warps == 8 and values >= 16384:
        # The two subtiles have independent scratch once the decode splits into two workers.
        exchange += min(1024 * warps, values // 8)
        state = 12 if warps == 8 and values >= 65536 else 8
        return warp_shared_memory_end(max(rings + exchange, store), state, queues)

    # A scale panel holds one BF16 value per group of each half of the weight tile.
    panel = bn * max(1, bk // args["SCALE_GROUP_K"])
    scale = min(128, panel) if panel >= 64 else 0
    loop = rings + exchange + scale
    if scale and loop >= store:
        # The worker IDs reuse barrier padding. Beyond four stages the allocator
        # leaves one or two extra alignment slots between the first two queues.
        padding = 16 * (1 + (scale == 64)) if stages > 4 else 0
        return shared_memory_end(loop, queues) + padding
    return warp_shared_memory_end(max(loop, store), 4, queues)


def _fp8_descriptor_subtile_smem(c, args, rings, scale_bytes, values):
    """Two-subtile FP8 decode with one producer queue per operand and subtile."""
    stages, warps = c.num_stages, c.num_warps
    grouped = "STORE" in args
    gathered = args.get("ScatterIdx") is not None
    bm = c.kwargs["BLOCK_SIZE_M"]
    index_bytes = 4 * bm * gathered
    rings += index_bytes
    newer = is_triton_greater_or_equal("3.9")
    queues = _descriptor_subtile_queues(stages, newer)
    captures = _descriptor_subtile_captures(args, newer)
    narrow_decode = values == 2048
    if newer:
        if args["SCALE_ROW_DIV"] > 1:
            captures -= 12
        size = shared_memory_end(rings + max(scale_bytes, captures), queues)
        if warps == 8 and values >= 32768:
            # Twelve worker IDs force a 16-byte slot ahead of the completion barriers.
            return size + 16
        state = 8 if values >= 16384 or values >= 8192 and warps == 8 else 4
        if stages == 2 and scale_bytes == 512 or stages == 4 and scale_bytes == 3 * index_bytes:
            # The worker IDs fit in the padding between the transfer queues.
            state = 0
        if narrow_decode and stages == 3:
            state = 0 if gathered else 16
        if narrow_decode and stages == 6 and gathered:
            state = 0
        return size + state

    size = shared_memory_end(rings + max(scale_bytes, captures), queues)
    bk = c.kwargs["BLOCK_SIZE_K"]
    # The extra output worker on 3.8 may occupy a separate warpgroup for large activations.
    if values >= 8192 or warps == 8 and (bk >= 128 or bm * values >= 524288):
        wide_decode = warps == 8 and (values >= 32768 or values >= 16384 and max(bm, bk) >= 128)
        return size + 16 * (1 + int(wide_decode and stages % 2 == 0))
    if narrow_decode and stages == 3:
        return size + 16 * grouped
    if (
        values == 4096 and (stages == 2 or gathered and stages == 4)
        or narrow_decode and (stages == 4 or stages == 6 and gathered)
    ):
        return size
    return size + 8


def weight_descriptor_worker_warps(c, *, narrow_integer=False):
    """Extra warps for the decoder, pointer load, and descriptor worker."""
    bm, bn, bk = (c.kwargs[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    # INT2 and INT4 unpack two register panels instead of one decoded tile.
    decode = bn * bk // (4 if narrow_integer else 2)
    registers, minimum = (decode, bm * bn, 0), (1, 1, 2)
    if not is_triton_greater_or_equal("3.9"):
        registers = (registers[0], bm * bk, *registers[1:])
        minimum = (1, 4, 1, 2)
    return warp_partition_state(c.num_warps, registers, minimum)


def _weight_descriptor_subtile_queues(stages, newer):
    queues = (8 * stages,) * 4
    return queues + ((16, 16) + (8,) * 6 if newer else (16,) + (8,) * 9)


def single_integer_decode_panel(c):
    """Whether both subtiles reuse one layout exchange on Triton 3.9."""
    values = c.kwargs["BLOCK_SIZE_N"] * c.kwargs["BLOCK_SIZE_K"]
    return values <= 4096 or values == 8192 and c.num_warps == 4


def integer_weight_descriptor_subtiles(c, *, scatter=None):
    """Covered decode layouts for an aligned pointer A and descriptor B."""
    values = c.kwargs["BLOCK_SIZE_N"] * c.kwargs["BLOCK_SIZE_K"]
    if scatter is not None:
        # Short queues leave the barrier layout intact with an i32 row-index tile.
        return scatter.dtype == torch.int32 and is_triton_greater_or_equal("3.9") and c.num_stages <= 4 and (
            single_integer_decode_panel(c) or values >= 32768 and c.num_warps == 4
        )
    return values >= 32768 or is_triton_greater_or_equal("3.9") and (
        single_integer_decode_panel(c) or values == 16384 and c.num_warps == 4
    )


def _integer_weight_descriptor_subtile_smem(c, args, rings, scale_panel):
    """Shared rings for two independent INT2/4 decode workers and a pointer activation."""
    bm, bn, bk = (c.kwargs[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    stages, warps = c.num_stages, c.num_warps
    newer = is_triton_greater_or_equal("3.9")
    values = bn * bk
    scatter = args.get("ScatterIdx")
    indices = bm * scatter.element_size() if scatter is not None else 0
    rings += indices
    queues = _weight_descriptor_subtile_queues(stages, newer)
    state = weight_descriptor_worker_warps(c, narrow_integer=True)
    if newer and single_integer_decode_panel(c):
        # Both packed tiles reuse one unpacked exchange. The scale conversion
        # needs at most two 64-byte layout repetitions.
        exchange = min(values, 1024 * warps)
        if scale_panel < 64:
            return warp_shared_memory_end(rings + exchange, state, queues)
        scales = min(scale_panel, 128)
        # Eight worker IDs fit between the single-barrier slots.
        padding = 16 * (state > 8)
        if 8 * stages > 32 and values <= 4096:
            # Long ready/empty arrays may intervene between the completion slots.
            padding += 16 * (2 if scales == 64 else args["INT_BITS"] == 2)
        return shared_memory_end(rings + exchange + scales, queues) + padding

    if newer and values == 16384:
        # The first worker exchanges a full register panel. The second worker
        # either exchanges half a panel or retains a narrow weight in registers.
        panel = 1024 * warps
        if bn < 64 and bm < 128:
            return shared_memory_end(rings + panel + min(128, scale_panel), queues)
        live = rings + panel + panel // 2
        store = args["C"].element_size() * bm * bk // 4
        if store > live:
            # The output exchange reuses both MMA completion slots.
            return warp_shared_memory_end(store, state, (8 * stages,) * 4 + (8,) * 6)
        return warp_shared_memory_end(live, state, queues)

    # Each reduction step exchanges one register panel of BF16 weights.
    exchange = 2 * 1024 * warps
    narrow_a = bm * bn == 4096 and bk == 512
    if newer:
        # A single refill can leave the scale panel live outside the decoder.
        # INT4 can place it inside the packed-ring slot when the activation is wider.
        full_panel = values == 4 * 1024 * warps and warps == 8
        if stages == 2 and full_panel and scale_panel >= 64 * warps and (args["INT_BITS"] == 2 or narrow_a):
            exchange += scale_panel
        if indices and scale_panel >= 64 * warps:
            # The second BF16 scale conversion moves past the row-index tile
            # when it is no larger than the tile. A single refill can alias that conversion.
            scale_exchange = min(scale_panel, 128 * warps)
            single_refill = stages == 2 and values == 32768 and (args["INT_BITS"] == 2 or narrow_a)
            if scale_exchange <= indices and not single_refill:
                exchange += scale_exchange
    else:
        rings -= bm * bn  # The two subtiles share one activation refill.
        if narrow_a and warps == 4 and stages == 2 and scale_panel >= 64 * warps:
            exchange += min(scale_panel, 128 * warps)
        elif narrow_a and warps == 8 and stages <= 3 and scale_panel >= 64 * warps:
            exchange += (4 - stages) * scale_panel
    return warp_shared_memory_end(rings + exchange, state, queues)


def _fp8_weight_descriptor_subtile_smem(c, args, rings, scale_bytes):
    """The FP8 decode and pointer activation have separate producer partitions."""
    bm, bn, bk = (c.kwargs[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    stages, warps = c.num_stages, c.num_warps
    gathered = args.get("ScatterIdx") is not None
    rings += 4 * bm * gathered
    newer = is_triton_greater_or_equal("3.9")
    queues = _weight_descriptor_subtile_queues(stages, newer)
    state = weight_descriptor_worker_warps(c)
    narrow = bn * bk == 2048
    if newer:
        if narrow and (stages == 2 or gathered and stages in (4, 5)):
            state = 0  # The worker IDs occupy completion-barrier padding.
        return warp_shared_memory_end(rings + scale_bytes, state, queues)

    # The older pipeline shares one activation half-tile and has a separate MMA worker.
    rings -= bm * bn
    if narrow and (stages <= 3 or gathered and stages < 6):
        state = 0
    elif gathered and (bn, bk, warps, stages) == (32, 128, 4, 3):
        state = 0
    return warp_shared_memory_end(rings + scale_bytes, state, queues)


def _fp4_subtile_scale_exchange(scale_tile, decode_warps, warps, e4m3, newer):
    """Space for the scale tilings that meet between two FP4 decode subtiles."""
    if e4m3:
        # E4M3 conversion stages both subtiles when the decode partition keeps
        # more than one warp. A partial group may also exchange a scale panel.
        if decode_warps == 1:
            return scale_tile // 2 if newer else 0
        if decode_warps == warps:
            return scale_tile
        if newer or warps == 4:
            return 5 * scale_tile // 2
        return (8 + (decode_warps == 4)) * scale_tile // 2
    if not newer:
        return warps * scale_tile if 1 < decode_warps < warps else 0
    if decode_warps == 1:
        return scale_tile
    return 4 * scale_tile if decode_warps < warps == 8 else 0


def _fp4_descriptor_subtile_smem(c, args, rings, scale_tile, e4m3):
    """Decode partitions for two affine FP4 subtiles fed by TMA."""
    bm = c.kwargs["BLOCK_SIZE_M"]
    stages, warps = c.num_stages, c.num_warps
    gathered = args.get("ScatterIdx") is not None
    rings += 4 * bm * gathered
    newer = is_triton_greater_or_equal("3.9")
    queues = _descriptor_subtile_queues(stages, newer)
    captures = _descriptor_subtile_captures(args, newer)
    workers = _descriptor_subtile_workers(c, newer)
    exchange = _fp4_subtile_scale_exchange(scale_tile, workers[0], warps, e4m3, newer)
    state = 4 * triton.cdiv(sum(workers), 4)
    return warp_shared_memory_end(rings + max(captures, exchange), state, queues)


def _mxfp8_descriptor_subtile_smem(c, args, rings, scale_tile):
    """Scale layout exchanges in the two independently fed MXFP8 subtiles."""
    bm = c.kwargs["BLOCK_SIZE_M"]
    stages, warps = c.num_stages, c.num_warps
    rings += 4 * bm if args.get("ScatterIdx") is not None else 0
    newer = is_triton_greater_or_equal("3.9")
    queues = _descriptor_subtile_queues(stages, newer)
    captures = _descriptor_subtile_captures(args, newer)
    if newer or "STORE" in args and args.get("ScatterIdx") is None:
        # MXFP8 passes one fewer scalar to the decode worker.
        captures -= 4
    if scale_tile <= 256:
        # The captures alias both short scale panels.
        workers = _descriptor_subtile_workers(c, newer)
        state = 4 * triton.cdiv(sum(workers), 4)
        return warp_shared_memory_end(rings + captures, state, queues)

    if scale_tile == 512 and (newer or warps == 4):
        # The second decode reuses part of the first worker's scale exchange.
        reuse = scale_tile // (4 if newer and warps == 4 else 2)
        exchange = scale_tile + reuse
        if newer:
            state = 8 if warps == 8 and stages == 2 else 0
        else:
            state = 12
        # Long ready arrays cross the first trailing allocation's alignment boundary.
        padding = (16 if newer and warps == 4 else 32) if stages > 4 else 0
        return warp_shared_memory_end(rings + exchange, state, queues) + padding

    if newer:
        if scale_tile == 1024 and warps == 8:
            return warp_shared_memory_end(rings + 3 * scale_tile // 2, 8, queues)
        exchange = min(2 * scale_tile, 1024 * warps)
        state = 12 if warps == 8 else 8
    else:
        exchange = min(2 * scale_tile, 1024 * warps)
        workers = _descriptor_subtile_workers(c, newer)
        state = 4 * triton.cdiv(sum(workers), 4)
        if state > 16 and stages % 2:
            # The extra warp ID word fits into padding in the odd-sized ready arrays.
            state -= 4
    return warp_shared_memory_end(rings + exchange, state, queues)


def _block_fp8_descriptor_subtile_smem(c, args, rings, scale_tile):
    """Block exponent broadcast feeding the two descriptor decode workers."""
    bm, bn, bk = (c.kwargs[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    stages, warps = c.num_stages, c.num_warps
    grouped = "STORE" in args
    scattered = args.get("ScatterIdx") is not None
    rings += 4 * bm * scattered
    newer = is_triton_greater_or_equal("3.9")
    queues = _descriptor_subtile_queues(stages, newer)
    group = args["SCALE_GROUP_K"]
    cross_group = bk > group
    column_panel = bn > args["SCALE_ROW_DIV"]
    values = bn * bk

    if scale_tile > 256:
        # Both scale panels are resident beside the value rings and captures.
        state = 8 if newer else 12
        if warps == 8:
            state += 8 * (not newer and stages % 2 == 0 or newer and scale_tile > 512)
            state += 4 * (newer and scale_tile <= 512)
        return warp_shared_memory_end(rings + 2 * scale_tile, state, queues)

    if newer:
        captures = _descriptor_subtile_captures(args, newer) - 12 + 8 * (not cross_group) + 4 * column_panel
        if warps == 4 and values >= 32768:
            # The worker IDs reuse ready-array padding after the scale exchanges.
            slots = triton.cdiv(stages, 2) - 1
            if cross_group and not scattered:
                slots = max(0, slots - 1)
            elif not cross_group and scattered:
                slots = 0
            return shared_memory_end(rings + 2 * scale_tile, queues) + 16 * slots
        state = 4 if warps == 4 or values <= 8192 else 8
        return warp_shared_memory_end(rings + captures, state, queues)

    if warps == 4 and scale_tile >= 256:
        # The grouped output's captures reach into the column-panel exchange.
        if column_panel and grouped:
            padding = 16 if 2 < stages <= 4 else 0
        else:
            padding = 32 if stages > 4 else 0
        return warp_shared_memory_end(rings + 2 * scale_tile, 12, queues) + padding

    captures = 448 + (8 if scattered else 16 * (grouped and column_panel))
    state = 8 if values <= 8192 and (warps == 4 or bm * bk < 8192) else 12
    size = warp_shared_memory_end(rings + captures, state, queues)
    wide_decode = warps == 8 and values >= 32768
    if wide_decode and stages % 2 == 0 and (stages > 2 or column_panel and not grouped):
        size += 16
    return size


def _warp_mma_scale_panel(rows, bk, group, warps):
    """Bytes exchanged after removing register repetitions common to both layouts."""
    panel_rows = max(64, 128 * group * warps // bk) if warps <= 4 else rows
    return min(rows, panel_rows) * max(1, bk // group)


def _dgrad_output_smem(bm, bk, warps, args, *, split, wgmma=False, matrix_store=True, transpose=False):
    permuted = args.get("Perm") is not None
    width = args["C"].element_size()
    vector = 1 if permuted else max(1, min(16 // width, bm * bk // (32 * warps)))
    exchange = wgmma_output_scratch if wgmma else mma_v2_output_scratch
    options = {} if wgmma else {"matrix_store": matrix_store, "transpose": transpose}
    store = exchange(bm, bk, warps, width, vector=vector, **options)
    if split:
        # Split-K writes an independently vectorized FP32 tile before the output.
        partial_vector = max(1, min(4, bm * bk // (32 * warps)))
        store = max(store, exchange(bm, bk, warps, 4, vector=partial_vector, **options))
    # The column-index exchange and the accumulator exchange have disjoint lifetimes.
    return max(store, 4 * bk) if permuted else store


def hopper_quantized_subtile_smem(c, args, wgmma):
    """Independent operand rings and reused decoded weight tiles in Hopper's two-subtile loop."""
    meta = c.kwargs
    bm, bn, bk = (meta[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    subtiles, sets, warps = meta["N_SUBTILES"], c.num_stages - 1, c.num_warps
    tma_a, tma_b = tma_operands(c)
    a_sets = c.num_stages if wgmma else sets
    a_tile = 2 * bm * bn // subtiles
    stream_a = tma_a or a_tile >= 128 * warps
    a_ring = a_tile * (a_sets * subtiles if stream_a else 1)
    integer = args["INT_BITS"]
    fp4 = args["WEIGHT_VALUES_PER_BYTE"] > 1
    bits = integer or (4 if fp4 else 8)
    b_ring = bn * bk * bits * sets // 8 if tma_b or integer else 0
    scale_ring = 4 * bn * max(1, bk // args["SCALE_GROUP_K"]) * sets if not (integer or fp4) else 0
    decoded = 2 * (bn // subtiles) * bk if wgmma or not tma_b or fp4 or integer else 0
    if integer and not wgmma:
        per_warp = 2048 if bk == 16 * warps and bk <= 128 else 1024
        decoded = min(decoded, per_warp * warps)
        if tma_b and not stream_a:
            # The synchronous activation can reuse the descriptor weight's decode scratch.
            a_ring = max(0, a_ring - decoded)
    # The two warp-group dots exchange the carried accumulator when the
    # warp layout spans more M rows than the operand.
    exchange = 4 * min(bm, 64) * min(bk, 2 * warps) if wgmma and bm < 16 * warps else 0
    ready = ((8 * a_sets,) if tma_a and wgmma else ()) + (8 * sets,) * (tma_b or tma_a and not wgmma)
    loop = shared_memory_end(a_ring + b_ring + scale_ring + decoded + exchange, ready * subtiles)
    width = 4 if "STORE" in args or meta.get("SPLIT_K", 1) > 1 else args["C"].element_size()
    store = (
        wgmma_store_smem(bm, bk, warps, width)
        if wgmma else mma_v2_store_smem(bm, bk, bk, warps, width, chained=True)
    )
    return max(loop, store)


def hopper_quantized_dgrad_smem(c, args, wgmma):
    """Operand staging for Hopper's register-decoded weight dot."""
    meta = c.kwargs
    bm, bn, bk = (meta[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    stages, warps = c.num_stages, c.num_warps
    sets = stages - 1
    tma_a, tma_b = tma_operands(c)
    integer = args["INT_BITS"]
    fp4 = not integer and args["WEIGHT_VALUES_PER_BYTE"] > 1
    fp32_scales = not integer and args["Bs"].dtype == torch.float32
    cast = not integer and args["A"].dtype == torch.float16
    offset = _synchronous_dgrad_rows(args["A"], tma_a)
    newer = is_triton_greater_or_equal("3.9")
    split = meta.get("SPLIT_K", 1) > 1
    group = args["SCALE_GROUP_K"]
    scale_cols = max(1, bk // group)
    scale_tile = bn * scale_cols
    a_tile = 2 * bm * bn
    b_values = bn * bk
    b_tile = b_values * (integer or (4 if fp4 else 8)) // 8
    synchronous = offset or not tma_a and a_tile < 128 * warps
    a_sets = 1 if synchronous else stages if wgmma and not cast else sets
    activation = a_sets * a_tile
    decoded = 2 * b_values
    scales = 0
    rounded = integer == 4 and args.get("BsGlobal") is not None
    swapped_wgmma = wgmma and meta.get("SWAP_AB")
    cast_swapped_fp8 = fp32_scales and cast and swapped_wgmma
    if integer:
        if integer < 8 and swapped_wgmma:
            # The packed weight converts one register panel, or two at the
            # pipelined MMA span of sixteen columns per warp.
            panel = 1024 * warps
            if synchronous and bk <= 8 * warps:
                panel //= 2
            elif not synchronous and bk == 16 * warps:
                panel *= 2
            decoded = min(decoded, panel)
        elif integer == 8 and swapped_wgmma and not synchronous:
            # The transposed weight exchanges a register panel before WGMMA.
            if tma_b:
                half_panel = bk == 256 and warps == 4 or bk == 128 and bn <= 4 * warps
                panel_rows = 128 if bk == 64 and warps == 4 and bn >= 16 * warps else min(bk, 128)
                panel = (4 if half_panel else 8) * panel_rows * warps
            else:
                repetitions = 2 if bk == 32 * warps or warps == 4 and bk < 128 else 1
                panel = 2048 * warps * repetitions
            # Triton 3.8 also stages the BF16 tile consumed by WGMMA.
            decoded = (0 if newer else decoded) + min(decoded, panel)
        zeros = args.get("Bz")
        if zeros is not None and zeros.element_size() == 4:
            scales = 4 * scale_tile * sets
        if integer < 8 and not (wgmma or rounded):
            # The narrow integer unpack converts one warp-distributed panel.
            per_warp = 2048 if bk == 16 * warps and bk <= 128 else 1024
            wide_panel = warps == 16 and zeros is not None and zeros.element_size() == 1
            if bk == group == 128 and bn >= 128 and warps >= 8 and not wide_panel and (
                zeros is not None or args.get("Perm") is not None
            ):
                # The indexed or asymmetric path retains one decoded register repetition.
                per_warp //= 2
            decoded = min(decoded, per_warp * warps)
    elif fp4 and swapped_wgmma and tma_b and not synchronous:
        # A descriptor-fed FP4 tile exchanges one register panel before WGMMA.
        # Triton 3.8 also stages the converted BF16 operand.
        panel = wgmma_fp4_weight_scratch(bn, bk, warps)
        decoded = panel if newer else decoded + panel
    elif fp32_scales:
        # With swapped operands WGMMA accepts the descriptor-fed decoded
        # weight from registers. The pointer path still stages it.
        if tma_b and (not wgmma or swapped_wgmma):
            decoded = 0
        scales = 4 * scale_tile * sets
    elif not fp4 and not wgmma:
        if tma_b:
            decoded = 0
            # The scale conversion can reuse the synchronous activation tile.
            reuse = offset and (cast or newer)
            block_panel = group > 32 and (warps == 16 and bk == 64 or split and bk == 8 * warps)
            shuffle = group == 32 and bm == 16 and bn == 32 and bk == 512 and warps == 16 and not tma_a
            if not (reuse or shuffle and (newer or cast)) and (scale_tile >= 32 * warps or block_panel):
                # The two smaller warp groups exchange up to 128 scale values
                # per warp, with a minimum 64-row panel.
                scales = _warp_mma_scale_panel(bn, bk, group, warps)
        else:
            # At sixteen warps a specialized 64-column tile exchanges both encoded panels.
            panel = 1024 if meta.get("WARP_SPEC") and warps == 16 and bk == 64 else 512
            decoded = min(b_values, panel * warps)
    swapped_fp4 = fp4 and meta.get("SWAP_AB")
    synchronous_tma = swapped_fp4 and not wgmma and newer and tma_a and a_tile == 64
    if swapped_fp4 and not wgmma and (synchronous or synchronous_tma):
        # The synchronous activation exchange or descriptor refill can reuse
        # the decoded weight slot. A single 64-byte TMA refill waits in that slot.
        activation = 0
    alias_activation = cast and not cast_swapped_fp8 or (
        newer and integer in (2, 4) and tma_b and not rounded and (not wgmma or swapped_wgmma)
    )
    if synchronous and alias_activation:
        activation, decoded = max(activation, decoded), 0

    if cast_swapped_fp8:
        # The FP16 ring and BF16 operand coexist, with one readiness barrier
        # per pipelined step even when both raw operands arrive by TMA.
        activation += a_tile * (not synchronous)
        ready = (8 * sets * (tma_a or tma_b),)
    elif wgmma or cast or swapped_fp4:
        ready = (8 * a_sets * (tma_a and not synchronous_tma), 8 * sets * tma_b)
    else:
        ready = (8 * sets * (tma_a or tma_b),)
    loop = activation + sets * b_tile * bool(tma_b or integer) + decoded + scales
    loop = shared_memory_end(loop, (size for size in ready if size))

    width = 4 if "STORE" in args or split else args["C"].element_size()
    if integer and (rounded or args.get("Bz") is not None or args.get("Perm") is not None):
        return max(loop, _dgrad_output_smem(bm, bk, warps, args, split=split, wgmma=wgmma))
    if swapped_fp4 and not wgmma:
        return max(loop, _dgrad_output_smem(bm, bk, warps, args, split=split, transpose=True))
    store = wgmma_store_smem(bm, bk, warps, width) if wgmma else mma_v2_store_smem(bm, bk, bk, warps, width)
    return max(loop, store)


def blackwell_quantized_warp_mma_smem(c, args):
    """Operand rings and weight conversion for Blackwell warp MMA."""
    bm, bn, bk = (c.kwargs[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    subtiles = c.kwargs.get("N_SUBTILES", 1)
    bn //= subtiles
    stages, warps = c.num_stages, c.num_warps
    sets = stages - 1
    tma_a, tma_b = tma_operands(c)
    specialized = c.kwargs.get("WARP_SPEC") and (tma_a or tma_b)
    offset = _synchronous_dgrad_rows(args["A"], tma_a)
    integer = args["INT_BITS"]
    fp4 = not integer and args["WEIGHT_VALUES_PER_BYTE"] > 1
    fp32_scales = not integer and args["Bs"].dtype == torch.float32
    cast = not integer and args["A"].dtype == torch.float16
    newer = is_triton_greater_or_equal("3.9")
    a_tile = 2 * bm * bn
    synchronous = offset or not tma_a and a_tile < 128 * warps
    a_sets = stages if specialized and tma_a else 1 if synchronous else sets
    # Synchronous subtiles refill one activation slot. The pipelined copies
    # keep a ring for each subtile.
    activation = a_sets * a_tile * (1 if synchronous else subtiles)
    values = bn * bk
    group = args["SCALE_GROUP_K"]
    groups = max(1, bk // group)
    split = c.kwargs.get("SPLIT_K", 1) > 1
    rounded = integer == 4 and args.get("BsGlobal") is not None
    b_sets = stages if specialized and tma_b else sets
    bits = integer or (4 if fp4 else 8)
    weights = b_sets * values * bits // 8 if integer or fp4 or tma_b else 0
    if integer:
        zeros = args.get("Bz")
        if zeros is not None and zeros.element_size() == 4:
            # One asynchronous i32 zero point for each group in each buffered weight row.
            weights += 4 * sets * bn * groups
        exchange = 2 * values
        if integer < 8 and not rounded:
            if specialized or subtiles > 1:
                exchange = mma_v2_integer_decode_scratch(bm, bn, bk, warps, chained=subtiles > 1)
            else:
                # A single scale group can retain one decoded register repetition.
                half_panel = bk <= group and (warps == 16 or bk == 8 * warps or warps == 2 and bk == 64 and bm >= 128)
                if integer == 4 and zeros is not None and zeros.element_size() == 4 and warps == 16 and bk <= 8 * warps:
                    half_panel = True
                if zeros is not None and zeros.element_size() == 1 and warps == 16 and bk == group == 128:
                    half_panel = False
                exchange = min(exchange, (512 if half_panel else 1024) * warps)
            if newer and tma_b and not tma_a:
                if offset:
                    activation, exchange = max(activation, exchange), 0
                elif synchronous:
                    activation = 0
    elif fp4 or fp32_scales:
        exchange = 2 * values if fp4 or not tma_b else 0
        if fp32_scales:
            weights += 4 * sets * bn * groups
    elif tma_b:
        exchange = 0
        # With a shared exponent the loader can exchange the row panel even
        # when the subtile has fewer scale values than threads.
        block_scales = group > 32 and (warps <= 4 or split and bk == 8 * warps or warps == 16 and bk < group)
        if bn * groups >= 32 * warps or block_scales:
            # The 256-column MMA at eight warps can retain the upper scale panel
            # in registers when the activation occupies a full 128-row tile.
            scale_rows = bn // 2 if group == 32 and warps == 8 and bm >= 128 and bn == bk == 256 else bn
            exchange = _warp_mma_scale_panel(scale_rows, bk, group, warps)
    else:
        # Pointer loads convert encoded values before the BF16 unpack,
        # reusing that space for the scale exchange.
        exchange = min(bn * bk, (1024 if warps == 16 and bk == 64 else 512) * warps)

    if not (integer or fp4 or fp32_scales) and synchronous and (cast or tma_b and newer):
        activation, exchange = max(activation, exchange), 0
    loop = activation + subtiles * weights + exchange
    width = 4 if "STORE" in args or split else args["C"].element_size()
    if integer and (rounded or args.get("Perm") is not None):
        store = _dgrad_output_smem(bm, bk, warps, args, split=split)
    else:
        store = mma_v2_store_smem(bm, bk, bk, warps, width, chained=subtiles > 1)
    if specialized:
        # Each specialized descriptor producer has independent ready and empty arrays.
        return persistent_store_smem(loop, store, (8 * stages,) * (2 * subtiles * (tma_a + tma_b)))
    queues = (8 * sets,) * (tma_a + tma_b if cast else int(tma_a or tma_b))
    return max(shared_memory_end(loop, queues), store)


def quantized_dgrad_smem(c, args, tcgen):
    """Physical value rings, scale exchanges, and decode tiles in the dgrad loop."""
    m = c.kwargs
    bm, bn, bk = (m[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    tma_a, tma_b = tma_operands(c)
    stages, warps = c.num_stages, c.num_warps
    sets = stages - 1
    sliced = m.get("K_SLICES", 1) > 1
    split = m.get("SPLIT_K", 1) > 1
    grouped = "STORE" in args
    newer = is_triton_greater_or_equal("3.9")
    integer = args["INT_BITS"]
    group = args["SCALE_GROUP_K"]
    local_groups = max(1, bk // group)
    full_scale = bn * local_groups
    scale_dtype = args["Bs"].dtype
    fp32_scales = not integer and scale_dtype == torch.float32
    major, _ = torch.cuda.get_device_capability()
    sm12x = not tcgen and major == 12
    hopper_sliced = sliced and major == 9
    fp4 = not integer and args["WEIGHT_VALUES_PER_BYTE"] > 1
    e4m3_scales = fp4 and scale_dtype != torch.uint8
    exponent_scales = not integer and not fp4 and scale_dtype == torch.uint8
    block_exponents = exponent_scales and group > 32
    mx_exponents = exponent_scales and group == 32
    cast_a = not integer and args["A"].dtype == torch.float16
    offset_a = _synchronous_dgrad_rows(args["A"], tma_a)
    rounded = integer == 4 and args.get("BsGlobal") is not None
    a_tile, b_values = 2 * bm * bn, bn * bk
    b_width = integer or (4 if fp4 else 8)
    packed = b_values * b_width // 8
    b_ring = sets * packed if integer or fp4 or tma_b else 0
    decoded = 2 * b_values if tcgen or fp4 or integer == 8 or rounded or fp32_scales and not tma_b else 0
    scale = 4 * full_scale * sets if fp32_scales else 0
    subtiles = m.get("N_SUBTILES", 1)
    if subtiles > 1:
        rings = stages * (a_tile + packed) + decoded
        if tma_a and tma_b:
            if integer in (2, 4):
                return _integer_descriptor_subtile_smem(c, args, rings)
            if block_exponents and group == args["SCALE_ROW_DIV"] == 128:
                return _block_fp8_descriptor_subtile_smem(c, args, rings, full_scale)
            if not args["SWIZZLED_SCALES"]:
                if mx_exponents:
                    return _mxfp8_descriptor_subtile_smem(c, args, rings, full_scale)
                if fp4:
                    return _fp4_descriptor_subtile_smem(c, args, rings, full_scale, e4m3_scales)
            if fp32_scales:
                return _fp8_descriptor_subtile_smem(c, args, rings, scale, b_values)
        if tma_b:
            if integer in (2, 4):
                return _integer_weight_descriptor_subtile_smem(c, args, rings, full_scale)
            if fp32_scales:
                return _fp8_weight_descriptor_subtile_smem(c, args, rings, scale)
        # The MMA keeps a decoded tile and uses independent accumulator slots for the subtiles.
        exchange = 0
        if fp32_scales and bk >= group and bn <= args["SCALE_ROW_DIV"] and sets > 1:
            # The two subtiles read the same block-scale rows.
            scale //= subtiles
        if integer in (2, 4) and newer:
            exchange = min(1024 * warps, decoded // subtiles)
        if newer and block_exponents and full_scale >= 32 * warps * subtiles:
            exchange = full_scale
        if mx_exponents and (bk >= 256 or newer and full_scale >= 32 * warps * subtiles):
            exchange = full_scale if newer and warps >= 8 else full_scale // 2
        if fp4 and (bk >= 512 or newer and full_scale >= 32 * warps * subtiles):
            exchange = min(full_scale, 512 * warps if newer else 8 * bn)
        if newer and fp4 and decoded // subtiles <= 256 * warps:
            # A narrow FP4 tile exchanges one complete decoded subtile.
            exchange = decoded // subtiles
        if integer == 8 and bk >= 512:
            exchange = full_scale if newer and warps == 4 else 0 if newer else 2 * full_scale
        if newer:
            return stages * a_tile + b_ring + decoded + scale + exchange + 16 * subtiles

        # Before 3.9 the alternating subtiles share the last activation slot.
        activation = stages * a_tile - a_tile // subtiles
        if fp32_scales and args["SCALE_ROW_DIV"] > 1 and stages == 2 and full_scale >= 512:
            exchange = max(exchange, min(1024, 16 * bn // subtiles))
        if bk >= 512 and stages * a_tile < decoded and (integer in (2, 4) or fp32_scales):
            exchange = max(exchange, 8 * bn)
        return shared_memory_end(activation + b_ring + decoded + max(exchange, 16), (scale, 16))

    if m.get("SWAP_AB"):
        if tcgen:
            return _swapped_tcgen_smem(
                c, packed, decoded, a_tile, b_ring, scale,
                cast_a=cast_a, offset_a=offset_a, integer=0 if rounded else integer,
            )
        activation = 0 if offset_a else sets * a_tile
        hopper_fp32_scales = fp32_scales and torch.cuda.get_device_capability()[0] == 9
        if (sm12x or hopper_fp32_scales) and not tma_a and a_tile < 128 * warps:
            # Pointer loads below one async-copy quantum use registers, with a
            # single activation exchange when paired with a weight descriptor.
            activation = a_tile if fp32_scales and tma_b and not offset_a else 0
        exchange = (1024 if warps == 16 and bk == 64 else 512) * warps
        scratch = min(packed, exchange) if not (b_ring or decoded) else 0
        if integer in (2, 4) and not decoded:
            scratch = min(2 * b_values, 1024 * warps)
        ready = (8 * sets,) * (tma_a + tma_b)
        if exponent_scales and tma_b:
            if offset_a:
                scratch = 0
            elif mx_exponents:
                scratch = min(full_scale, 2 * bk)
            elif warps == 2:
                scratch = min(full_scale, 256)
            else:
                scratch = full_scale
            if offset_a:
                activation = min(a_tile, 512 * warps)
        elif offset_a and tma_b and fp32_scales:
            activation = min(a_tile, 512 * warps)
            if hopper_fp32_scales:
                # In the scalar source layout the exchange repeats after two K values per lane.
                activation = min(activation, 2 * bm * (64 * warps))
        if integer and (sm12x or torch.cuda.get_device_capability()[0] == 9):
            store = _dgrad_output_smem(bm, bk, warps, args, split=split, transpose=True)
        else:
            store = 4 * min(bm * bk, 512 * warps) if split else 2 * bm * min(bk, 256 if warps == 2 else bk)
        if offset_a and exponent_scales and not (tma_b or split):
            store //= 2
        return max(shared_memory_end(activation + b_ring + decoded + scale + scratch, ready), store)

    activation_sets = (2 if tcgen else int(not sliced)) if offset_a else stages if tcgen and not cast_a else sets
    if sm12x and not (tma_a or offset_a) and a_tile < 128 * warps:
        activation_sets = int(not sliced or newer or fp32_scales and tma_b)
    if hopper_sliced and not newer and not tma_a and a_tile < 128 * warps and (integer == 8 or not tma_b):
        # A sub-quantum pointer load stays in registers on Triton 3.8.
        activation_sets = 0
    synchronous = offset_a or not tma_a and a_tile < 128 * warps
    if sm12x and cast_a and synchronous and (not tma_b or fp4):
        activation_sets = 0  # The synchronous FP16 cast reuses the weight exchange.
    activation = activation_sets * a_tile
    if offset_a and sliced and tma_b and not (fp4 or integer):
        if sm12x and _scalar_activation_rows(args["A"]):
            activation = mma_v2_sliced_a_scratch(bn, m["K_SLICES"], warps)
        else:
            # A base-pointer offset with vector-aligned rows converts a warp panel.
            exchange_rows = min(bn, max(64, 16 * warps)) if sm12x else bn // m["K_SLICES"]
            activation = min(max(1024, 2 * bm * exchange_rows), 1024 * warps)

    # Affine exponent loads exchange one scale tile unless their source
    # layout packs two decoded scale slices for the tcgen operand.
    exchange = (1024 if sliced or warps == 16 and bk == 64 else 512) * warps
    if block_exponents:
        if tcgen:
            if full_scale >= 32 * warps:
                scale = full_scale if not tma_b and (bk >= 512 or (bk >= 256 and bm == 64)) else 2 * full_scale
        elif tma_b:
            shuffles_scale = warps <= 4 or 32 * warps <= full_scale
            if shuffles_scale or warps == 16 and local_groups == 1 and bk < group:
                scale = min(full_scale, 256) if warps == 2 else full_scale
        else:
            scale = min(packed, exchange)
    if mx_exponents:
        if tcgen and bk >= 256:
            if tma_b or warps >= 8:
                scale = min(2 * full_scale, 512 * warps)
            else:
                scale = min(full_scale // 2, 128 * warps)
        elif not tcgen:
            if not tma_b:
                scale = max(min(packed, exchange), full_scale)
            elif sliced and bn >= 64 and warps == 4:
                # K slicing converts the scale tile before splitting the dot operands.
                scale = full_scale
            elif bn >= 64 and bk >= 128:
                scale = full_scale if warps > 4 or warps == 2 and bn == 64 and bk >= 256 else full_scale // 2
            elif warps == 2 and (bm >= 64 or not grouped) or warps == 16 and full_scale >= 32 * warps:
                scale = full_scale
    if fp4 and tcgen:
        if tma_b:
            scale = full_scale if e4m3_scales and (bk >= 512 or full_scale >= 128 * warps) else 0
        elif bk >= 512 or full_scale >= 32 * warps:
            scale = min(2 * full_scale, 512 * warps)
    if offset_a and not tcgen and tma_b and exponent_scales and (newer or sliced):
        scale = 0

    decode = 0
    if integer in (2, 4) and not rounded:
        decode = min(1024 * warps, 2 * b_values)
        if sm12x and sliced and bk == 64:
            slices = m["K_SLICES"]
            if newer:
                # The operand layout retains a second register repetition when the tile spans both panels.
                repeats = 2 if bn >= 16 * warps and (warps == 4 and slices == 2 or warps >= 8 and slices == 4) else 1
                panel = 1024 * warps * repeats
            else:
                extra_panel = offset_a and bn >= (128 if warps == 8 else 256)
                repetitions = max(slices // 2, 2 if extra_panel else 1)
                panel = min(1024 * warps, max(2048, 256 * warps) * repetitions)
            decode = min(2 * b_values, panel)
        elif not tcgen and bk <= group:
            if not newer and sliced:
                decode = min(decode, max(2048, 256 * warps))
            elif not sliced and warps == 16:
                decode = min(decode, 512 * warps)
        if not tcgen and not tma_a and tma_b and a_tile < 128 * warps and newer:
            activation = 0
        if grouped and integer == 2 and bm == 16 and bn == 32 and bk == 64 and warps == 2:
            decode += packed
            tma_a = tma_b = False
        if offset_a and newer and not tcgen and tma_b:
            activation, decode = max(activation, decode), 0
    if tcgen:
        if integer == 8 and bk >= 512:
            decode = 2 * full_scale if tma_b else min(2 * full_scale, 128 * warps)
        if rounded:
            decode = min(1024 * warps, 2 * b_values)
            if bk <= 128:
                decode = min(512 * warps, 2 * b_values)
            elif tma_b and bk >= 512:
                decode = min(4096 * warps, 2 * b_values)
        if m.get("WARP_SPEC") and tma_a and not tma_b:
            # The decode worker handles packed FP4 words or byte operands.
            # One- and two-warp decodes fit with the producer in one warpgroup.
            worker_tile = 32768 if fp4 else 8192
            decode_warps = min(warps, max(1, warps * b_values // worker_tile))
            state = 4 if decode_warps <= 2 else decode_warps + 4
            if integer:
                # The integer worker's largest live tensor is the decoded BF16 tile.
                state = warp_partition_state(warps, (b_values // 2, 0), (1, 2))
            gathered = args.get("ScatterIdx") is not None
            scale_ring = 4 * full_scale * sets if fp32_scales else 0
            tiles = stages * a_tile + b_ring + decoded + scale_ring + 4 * bm * gathered
            width = 4 if split else args["C"].element_size()
            store = width * bm * bk // 4
            queues = (8 * stages, 8 * stages, 8, 8)
            if newer:
                return warp_shared_memory_end(max(tiles, store), state, queues)
            return max(warp_shared_memory_end(tiles, state, queues), store + state * grouped)
        if m.get("WARP_SPEC") and tma_a and tma_b:
            # Separate producer queues feed the activation and the decoded weight.
            queues = (8 * stages,) * 4 + (8,) * 4
            gathered = args.get("ScatterIdx") is not None
            captures = 208 + 4 * (grouped + (block_exponents or bool(integer))) + 8 * gathered
            exchange = 2 * full_scale if (mx_exponents or integer == 8) and full_scale >= 32 * warps else 0
            tiles = stages * (a_tile + packed) + decoded + 4 * bm * gathered
            return shared_memory_end(tiles + max(captures, scale, decode, exchange), queues) + 4
        if m.get("WARP_SPEC") and tma_b:
            # A pointer activation worker and the weight descriptor's ready
            # and empty arrays are live alongside the decoded operand.
            queues = (8 * stages, 8 * stages, 16, 8, 8, 8, 8)
            exchange = 0
            if mx_exponents and full_scale >= 32 * warps:
                exchange = min(2 * full_scale, 512 * warps)
            elif e4m3_scales and full_scale >= 64 * warps:
                exchange = full_scale
            elif block_exponents or integer == 8 and full_scale >= 32 * warps:
                exchange = scale if block_exponents else 2 * full_scale
            activation_warps = min(warps, max(1, warps * bm * bn // 8192))
            state = 4 if activation_warps <= 2 else activation_warps + 4
            indices = 4 * bm if args.get("ScatterIdx") is not None else 0
            scale_ring = scale if fp32_scales else 0
            live = stages * (a_tile + packed) + decoded + indices
            live += (exchange if integer == 8 else max(exchange, decode)) + scale_ring
            width = 4 if split else args["C"].element_size()
            store = width * bm * bk // 4
            if newer:
                if grouped and integer == 2 and store >= live:
                    # The store can reuse the accumulator barrier's padding
                    # or the warp-ID slot when the loop and store tie.
                    if store > live:
                        queues = (8 * stages, 8 * stages, 8, 8, 8, 8)
                    else:
                        state = 0
                return warp_shared_memory_end(max(live, store), state, queues)
            return max(warp_shared_memory_end(live, state, queues), store + state * grouped)
        transfer = (8 * sets,) if cast_a and (tma_a or tma_b) else (8 * stages * tma_a, 8 * sets * tma_b)
        buffers = tuple(sorted((16, *(size for size in transfer if size)), reverse=True))
        return shared_memory_end(activation + b_ring + decoded + scale + decode, buffers)

    width = 4 if grouped or split else args["C"].element_size() if sm12x and integer else 2
    store = width * (bm if warps == 16 else min(bm, 16)) * min(bk, 64) if warps == 16 or split or mx_exponents else 0
    if grouped:
        store = mma_v2_store_smem(bm, bk, bk, warps, width)
    elif sm12x:
        store = max(store, mma_v2_store_smem(bm, bk, bk, warps, width))
    if (sm12x or hopper_sliced) and sliced and newer and args["SCALE_ROW_DIV"] == 1 and warps >= 8:
        store = max(store, sliced_mma_reduction_smem(bm, bk, m["K_SLICES"], warps))
    elif offset_a and split and exponent_scales and not tma_b:
        store = min(4 * bm * bk, 8192 * warps)
    count = tma_a + tma_b if sliced or cast_a else int(tma_a or tma_b)
    loop = shared_memory_end(activation + b_ring + decoded + scale + decode, (8 * sets,) * count)
    return max(loop, store)
