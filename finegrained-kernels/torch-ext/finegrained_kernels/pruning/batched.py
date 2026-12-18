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

from ..compat import FP8_DTYPE, get_active_device_type, is_sm10x, is_triton_greater_or_equal, sm_count
from ..mma import MMA_N_ATOM_WIDTH
from .shared import (
    affine_scales_stream,
    config_dim,
    config_filter,
    FP4_STORAGE,
    k_bytes,
    shared_memory_end,
    tcgen05_dot,
    token_row_stages,
    tma_operands,
    weight_rows,
)


def full_precision_batched_smem(c, args) -> int | None:
    """Value rings and the synchronous token conversion of a batched BF16/FP16 dot."""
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

    # Triton 3.8+ exchanges a single swapped token across at most four warps.
    exchanging_warps = min(warps, 4) if bm == 1 and is_triton_greater_or_equal("3.8") else warps
    token_exchange = not k.get("SWAP_AB") or (stream_b and a_tile >= 2 * 32 * exchanging_warps)
    a_bytes = a_tile * (a_sets or int(token_exchange))

    # An unaligned weight load stages one synchronous MMA operand tile.
    b_sets = c.num_stages - 1 if stream_b else 1
    b_bytes = b_sets * b_tile
    ready = (8 * b_sets,) if tma_b else ()
    return shared_memory_end(a_bytes + b_bytes, ready)


def int_weight_only_batched_smem(c, args) -> int:
    """``int_weight_only_matmul_batched_kernel`` (one token row per program, padded to BM MMA rows): ``num_stages - 1``
    packed weight tiles and A tiles, plus the A tile the dot reads; the ``scalar`` reduce stages only an unbuffered
    TMA weight tile. Measured fit verdicts: 11800 compiled configs over 3 launches, none mispredicted."""
    k = c.kwargs
    rows = weight_rows(args, config_dim(c, args, "BLOCK_SIZE_N"))
    bk, stages = k["BLOCK_SIZE_K"], c.num_stages
    weight_tile = rows * (bk * 4 * args["B"].shape[-1] // args["K"])
    _, tma_b = tma_operands(c)
    if k.get("COMPUTE_MODE") == "scalar":
        return weight_tile if tma_b else 0
    a_tile = config_dim(c, args, "BLOCK_SIZE_M") * bk * args["A"].element_size()
    return (stages - 1) * (weight_tile + a_tile + 8 * tma_b) + a_tile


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


def tensor_batched_smem(c, args) -> int:
    """``w8a8_tensor_dynamic_fp8_matmul_batched_kernel`` (one token row per program): the weight tile, buffered
    ``num_stages`` deep when the swapped dot (weight rows on M) runs on tcgen05, else ``num_stages - 1``; the token row
    at its launch width (a raw bf16 row on the calibrated arm), ``num_stages - 1`` deep; and the swapped dot's 16-row
    FP8 operand. Measured fit verdicts: 9120 compiled configs over 8 launches, none mispredicted."""
    k = c.kwargs
    rows = weight_rows(args, k["BLOCK_SIZE_N"])
    bk, stages = k["BLOCK_SIZE_K"], c.num_stages
    swap = k.get("SWAP_AB")
    weight_sets = stages if swap and tcgen05_dot(rows, c.num_warps) else stages - 1
    return weight_sets * rows * bk + (stages - 1) * bk * args["A"].element_size() + (16 * bk if swap else 0)


def mx_batched_smem(c, args) -> int:
    """``mx_dynamic_matmul_batched_kernel`` (one token row per program): ``num_stages - 1`` weight tiles (FP4 packed,
    byte-padded for a mixed FP8 x FP4 tcgen05 swap) with their scale tiles when ``affine_scales_stream``, plus the
    quantized activation row padded to 16 MMA rows; unswapped, the raw activation tile streams too. The ``scalar``
    reduce stages only an unbuffered TMA weight tile. Measured fit verdicts: 12720 compiled configs over 9 launches,
    none mispredicted."""
    k = c.kwargs
    rows = weight_rows(args, k["BLOCK_SIZE_N"])
    bk, stages, warps = k["BLOCK_SIZE_K"], c.num_stages, c.num_warps
    a, b = args["A"], args["B"]
    _, tma_b = tma_operands(c)
    b_k = k_bytes(b, bk)
    if k.get("COMPUTE_MODE") != "dot_scaled":
        return rows * b_k if tma_b else 0
    fp4_acts = a.dtype in FP4_STORAGE or args.get("ACTIVATION_FORMAT") in ("mxfp4", "nvfp4")
    swap = k.get("SWAP_AB")
    if swap and b.dtype in FP4_STORAGE and not fp4_acts and tcgen05_dot(rows, warps):
        b_k = bk  # a mixed FP8 x FP4 tcgen05 MMA (kind::f8f6f4) reads FP4 padded to a byte per value
    sb = bk // (16 if args["Bs"].dtype == torch.float8_e4m3fn else 32)
    per_set = rows * b_k + (rows * sb if affine_scales_stream(args["Bs"], rows, sb, warps) else 0)
    act_operand = 16 * (bk // 2 if fp4_acts else bk)  # the quantized activation row, padded to 16 MMA rows
    if swap:
        return (stages - 1) * per_set + act_operand
    return (stages - 1) * (per_set + k["BLOCK_SIZE_M"] * bk * a.element_size()) + act_operand
