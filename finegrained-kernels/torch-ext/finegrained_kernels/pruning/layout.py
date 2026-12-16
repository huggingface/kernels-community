# The layout and swizzle rules specialize Triton's GenericSwizzling.cpp.
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Shared exchange size of register layouts with independent coordinate bits."""

from functools import lru_cache
from itertools import product


def _axis_bits(start, end):
    return tuple(1 << bit for bit in range(start.bit_length() - 1, end.bit_length() - 1))


def _layout_bases(shape, levels):
    """Flatten the register, lane and warp basis vectors with column bits first."""
    spans = [1, 1]
    shift = shape[1].bit_length() - 1
    bases = []
    for sizes, order in levels:
        level = []
        for axis in order:
            stop = spans[axis] * sizes[axis]
            level.extend(
                bit << (shift if axis == 0 else 0) if bit < shape[axis] else 0
                for bit in _axis_bits(spans[axis], stop)
            )
            spans[axis] = stop
        bases.append(tuple(level))
    repeats = _axis_bits(spans[1], shape[1]) + tuple(bit << shift for bit in _axis_bits(spans[0], shape[0]))
    return (*bases, repeats)


def _shared_segment(elements, width, vector, src_phase, dst_phase):
    """Place conflict-free address bits outside the 32 four-byte banks."""
    src_phase, dst_phase = set(vector + src_phase) - {0}, set(vector + dst_phase) - {0}
    segment_bits = max(0, (elements * width // 128).bit_length() - 1)
    segment = [bit for bit in _axis_bits(1, elements) if bit not in src_phase and bit not in dst_phase]
    src_only, dst_only = sorted(src_phase - dst_phase), sorted(dst_phase - src_phase)
    if len(src_only) > len(dst_only):
        src_only, dst_only = dst_only, src_only
    conflicts = min(len(src_only), max(0, segment_bits - len(segment) - len(src_only)))
    segment.extend(a ^ b for a, b in zip(src_only[conflicts:], dst_only[conflicts:]))
    segment.extend(src_only[:conflicts])
    segment.extend(dst_only[:conflicts])
    return segment[:segment_bits]


def _bank_conflicts(segment, addresses):
    # Segment vectors use disjoint coordinate bits. A conflict is one whose
    # entire address is covered by a single load or store instruction.
    covered = 0
    for address in addresses:
        covered |= address
    return 1 << sum(bit & covered == bit for bit in segment)


def _exchange_bytes(elements, width, src, dst, matrix_store):
    """Count the register repetitions left live by Triton's NVIDIA swizzle."""
    src_regs, src_lanes, src_warps = src
    dst_regs, dst_lanes, dst_warps = dst
    if src_lanes == dst_lanes and src_warps == dst_warps:
        return 0
    common = tuple(bit for bit in src_regs if bit and bit in dst_regs)
    vec_bits = (16 // width).bit_length() - 1
    shared_tile = ((), (0, 1, 2))
    matrix_tile = ((0, 1), (2, 3, 4))
    transposed_matrix_tile = ((2, 3, 4), (0, 1))
    reads = (shared_tile, matrix_tile)
    if width == 2:
        reads += (transposed_matrix_tile,)
    writes = reads if matrix_store else (shared_tile,)
    choices = []
    for (src_contiguous, src_address), (dst_contiguous, dst_address) in product(writes, reads):
        src_bits = tuple(src_lanes[i] for i in src_contiguous)
        dst_bits = tuple(dst_lanes[i] for i in dst_contiguous)
        if len(src_bits) > len(dst_bits):
            shorter, longer, regs = dst_bits, src_bits, dst_regs
        else:
            shorter, longer, regs = src_bits, dst_bits, src_regs
        prefix = len(longer) - len(shorter)
        needed = vec_bits - len(longer)
        if len(common) < needed or 0 in longer or 0 in shorter:
            continue
        if longer[prefix:] != shorter or any(bit not in regs for bit in longer[:prefix]):
            continue
        vector = common[:needed] + longer
        src_fill, dst_fill = 3 - len(src_address), 3 - len(dst_address)
        src_tile = tuple(bit for bit in src_regs if bit and bit not in vector)[:src_fill]
        dst_tile = tuple(bit for bit in dst_regs if bit and bit not in vector)[:dst_fill]
        if len(src_tile) != src_fill or len(dst_tile) != dst_fill:
            continue
        src_tile += tuple(src_lanes[i] for i in src_address)
        dst_tile += tuple(dst_lanes[i] for i in dst_address)
        segment = _shared_segment(elements, width, vector, src_tile, dst_tile)
        # Two repetitions stay in the matrix instruction tile for ldmatrix.x4/stmatrix.x4.
        reserved = 2 if src_contiguous and dst_contiguous else 0
        repetitions = max(0, sum(bit in common for bit in segment) - reserved)
        conflicts = _bank_conflicts(segment, src_tile) + _bank_conflicts(segment, dst_tile)
        choices.append((conflicts, elements * width >> repetitions))
    if choices:
        return min(choices)[1]

    # When a vector instruction cannot be used, fill at least one four-byte bank.
    vector = common[:vec_bits]
    bank_bits = (4 // width).bit_length() - 1
    if len(vector) < bank_bits:
        candidates = (
            tuple(bit for bit in src_regs if bit and bit in dst_warps and bit not in vector),
            tuple(bit for bit in dst_regs if bit and bit in src_warps and bit not in vector),
        )
        best = max(candidates, key=lambda bits: (len(bits), -min(bits, default=0)))
        overlapping_warps = tuple(bit for bit in src_warps if bit and bit in dst_warps)
        warp_bits = tuple(bit for pair in zip(src_warps, dst_warps) for bit in pair if bit)
        vector = tuple(dict.fromkeys(vector + best + overlapping_warps + warp_bits))[:bank_bits]
    phase_lanes = 5 - max(0, len(vector) - bank_bits)
    segment = _shared_segment(elements, width, vector, src_lanes[:phase_lanes], dst_lanes[:phase_lanes])
    return elements * width >> sum(bit in common for bit in segment)


def _mma_v2_warps(rows, cols, warps):
    mma_m, mma_n = 16, 8
    while mma_m * mma_n < 16 * 8 * warps:
        if rows // mma_m >= cols // mma_n:
            mma_m *= 2
        else:
            mma_n *= 2
    return mma_m // 16, mma_n // 8


def _blocked_layout(shape, warps, vector):
    cols = shape[1]
    col_lanes = min(32, cols // vector)
    col_warps = min(warps, cols // (col_lanes * vector))
    registers, lanes, warp_bases, repeats = _layout_bases(
        shape, (((1, vector), (1, 0)), ((32 // col_lanes, col_lanes), (1, 0)),
                ((warps // col_warps, col_warps), (1, 0))),
    )
    return registers + repeats, lanes, warp_bases


def _accumulator_layout(shape, warp_shape, instr_cols, warp_order):
    registers, lanes, instr_repeats, warp_bases, repeats = _layout_bases(
        shape, (((1, 2), (1, 0)), ((8, 4), (1, 0)), ((2, instr_cols // 8), (0, 1)), (warp_shape, warp_order)),
    )
    return registers + instr_repeats + repeats, lanes, warp_bases


@lru_cache(maxsize=2048)
def mma_v2_output_scratch(
    rows, cols, warps, width, *, vector, matrix_store=True, split_gate=False, transpose=False
):
    """Bytes of one MMA v2 to blocked output exchange for a rank-two store."""
    mma_shape = (cols, rows) if transpose else (rows, cols * (2 if split_gate else 1))
    warp_shape = _mma_v2_warps(*mma_shape, warps)
    source = _accumulator_layout(mma_shape, warp_shape, 8, (1, 0))
    if transpose:
        # Move the accumulator's row bits into the store's column axis.
        source = tuple(tuple(bit % rows * cols + bit // rows for bit in level) for level in source)
    if split_gate:
        # The fused gate selects one value from each adjacent accumulator pair.
        source = tuple(tuple(bit >> 1 for bit in level) for level in source)
    destination = _blocked_layout((rows, cols), warps, vector)
    return _exchange_bytes(rows * cols, width, source, destination, matrix_store)


@lru_cache(maxsize=256)
def mma_v2_sliced_a_scratch(reduction, slices, warps):
    """BF16 activation exchange from scalar loads to a sliced 16-row MMA v2 tile."""
    source = _blocked_layout((16, reduction), warps, vector=1)
    slice_width = reduction // slices
    slice_warps = min(warps, slices)
    warp_bases = (0,) * ((warps // slice_warps).bit_length() - 1)
    warp_bases += _axis_bits(slice_width, slice_width * slice_warps)
    # The lane coordinates cover eight activation rows and both pairs of K columns.
    lanes = (4, 8, reduction, 2 * reduction, 4 * reduction)
    registers = (1, 2, 8 * reduction)
    registers += tuple(bit for bit in _axis_bits(16, reduction) if bit not in warp_bases)
    return _exchange_bytes(16 * reduction, 2, source, (registers, lanes, warp_bases), True)


@lru_cache(maxsize=2048)
def mma_v2_fp8_weight_scratch(bm, rows, bk, warps, vector):
    """Exchange from an emulated descriptor's blocked FP8 weight to MMA v2."""
    row_warps, col_warps = _mma_v2_warps(bm, rows, warps)
    shape = (rows, bk)
    source = _blocked_layout(shape, warps, vector)
    registers, lanes, warp_bases, repeats = _layout_bases(
        shape, (((1, 4), (1, 0)), ((8, 4), (1, 0)), ((col_warps, 1), (0, 1))),
    )
    # Each warp computing a distinct M panel reads the same weight panel.
    warp_bases += (0,) * (row_warps.bit_length() - 1)
    return _exchange_bytes(rows * bk, 1, source, (registers + repeats, lanes, warp_bases), False)


@lru_cache(maxsize=2048)
def mma_v2_integer_decode_scratch(bm, reduction, cols, warps, *, chained=False):
    """BF16 exchange from two decoded values per thread to the warp-MMA weight operand."""
    if chained:
        row_warps, col_warps = (warps, 1) if bm >= cols else (1, warps)
    else:
        row_warps, col_warps = _mma_v2_warps(bm, cols, warps)
    source = _blocked_layout((reduction, cols), warps, vector=2)
    registers = (cols,) + tuple(bit * cols for bit in _axis_bits(8, reduction))
    registers += _axis_bits(8 * col_warps, cols)
    lanes = (2 * cols, 4 * cols, 1, 2, 4)
    warp_bases = tuple(bit if bit < cols else 0 for bit in _axis_bits(8, 8 * col_warps))
    warp_bases += (0,) * (row_warps.bit_length() - 1)
    return _exchange_bytes(reduction * cols, 2, source, (registers, lanes, warp_bases), True)


@lru_cache(maxsize=2048)
def wgmma_output_scratch(rows, cols, warps, width, *, vector):
    """Bytes of a Hopper warp-group MMA to blocked output exchange."""
    row_warps = min(warps, rows // 16)
    col_warps = warps // row_warps
    instr_cols = min(256, max(8, cols // col_warps))
    shape = rows, cols
    source = _accumulator_layout(shape, (row_warps, col_warps), instr_cols, (0, 1))
    return _exchange_bytes(rows * cols, width, source, _blocked_layout(shape, warps, vector), True)



@lru_cache(maxsize=256)
def wgmma_fp4_weight_scratch(rows, bk, warps):
    """Shared exchange from a decoded MXFP4 descriptor to WGMMA's register operand."""
    # A 16-byte packed load decodes to 32 contiguous BF16 values. Smaller
    # tiles spread those values over the available lanes before decoding.
    regs_k = min(32, bk * rows // (32 * warps))
    lanes_k = min(32, bk // regs_k)
    levels = (((regs_k, 1), (0, 1)), ((lanes_k, 32 // lanes_k), (0, 1)), ((1, warps), (0, 1)))
    regs, lanes, warp_bits, repeats = _layout_bases((bk, rows), levels)
    source = (regs + repeats, lanes, warp_bits)

    # WGMMA's register operand distributes eight K values over the lane
    # group, with the other lane bits selecting groups of four weight rows.
    n_regs = (rows // 2, 1, *_axis_bits(8, rows // 2))
    k_regs = (8, *_axis_bits(16 * warps, bk))
    mma_regs = n_regs + tuple(bit * rows for bit in k_regs)
    mma_lanes = (2, 4, rows, 2 * rows, 4 * rows)
    mma_warps = tuple(bit * rows if bit < bk else 0 for bit in _axis_bits(16, 16 * warps))
    return _exchange_bytes(bk * rows, 2, source, (mma_regs, mma_lanes, mma_warps), True)
