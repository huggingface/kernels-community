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

"""Tuning grids, pre-hooks and config pruners of the grouped GEMMs (``grouped``, ``backward``, ``gluon``)."""

import itertools

import torch
import triton

from ..compat import (
    block_fp8_scale_mode_configs,
    clone_config,
    FP8_DTYPE,
    get_accelerator_autotuning_configs,
    get_active_device_type,
    int_scale_mode_configs,
    is_nvidia,
    is_sm10x,
    is_sm90,
    is_triton_greater_or_equal,
    MX_SCALE_GROUP_K,
    narrow_scalar_autotuning_configs,
    persistent_programs_per_sm,
    pipeline_autotuning_configs,
)
from ..descriptors import rebind_grouped_descriptors, rebind_grouped_mx_descriptors
from ..scheduling import fill_packed_schedule, single_buffered_acc
from .dgrad import dgrad_descriptor_workers, dgrad_tcgen05, dgrad_wgmma
from .dgrad_quantized import weight_descriptor_worker_warps
from .layout import mma_v2_output_scratch
from .shared import (
    accumulator_buffers,
    affine_scales_stream,
    allocated_tmem_columns,
    config_dim,
    config_filter,
    emulated_mma_v2_weight_smem,
    epilogue_store_scratch,
    FP4_STORAGE,
    k_bytes,
    mx_affine_smem,
    persistent_store_smem,
    shared_memory_end,
    tcgen05_accumulator_columns,
    tcgen05_dot,
    tma_operands,
    vectorizable_rows,
    weight_rows,
)


def warp_spec_small_act_box_pruner(
    row_tile: str = "BLOCK_SIZE_M", col_tile: str = "BLOCK_SIZE_N", min_box_bytes: int = 128
):
    """Miscompile gate: warp specialization with a host-TMA activation box under ``min_box_bytes`` traps the device
    (sticky CUDA 716 "misaligned address"). Charted on B200 / Triton 3.9 on the 2D dgrad, one fresh process per
    config (swapped, BM 1-16, BN 32/64/128, BK 64/128, stages 2-5, both weight memory modes, INT4 and MXFP4):
    - every ``[1, 32]`` bf16 box (64 B) traps;
    - the same tile with a pointer activation, or without warp specialization, runs correct;
    - every box of 128 B or more runs correct."""

    def ok(c, args):
        if not c.kwargs.get("WARP_SPEC") or c.kwargs.get("A_MEMORY_MODE", "pointer") == "pointer":
            return True
        cols = config_dim(c, args, col_tile) // c.kwargs.get("N_SUBTILES", 1)  # the dgrad loads one sub-step per box
        return config_dim(c, args, row_tile) * cols * args["A"].element_size() >= min_box_bytes

    return config_filter(ok, when=lambda args: get_active_device_type() == "cuda")


def dgrad_subtile_pruner(min_rows: int = 16):
    """Dgrad warp-specialization and ``N_SUBTILES`` constraints:
    - a sub-step keeps at least ``min_rows`` reduction rows (the MMA's K atom);
    - only a warp-specialized loop overlaps one sub-step's decode with the other's MMA, so the axis is dropped
      elsewhere;
    - miscompile gate: sub-steps with a host-TMA activation and a pointer weight return wrong results (block FP8,
      MXFP8, MXFP4, per-tensor FP8; 0.17-0.63 relative error). Charted on B200 / Triton 3.9 over
      warp specialization x both memory modes x sub-steps, one fresh process per config: only that pair
      under warp specialization is wrong; the swapped pair, matched modes and one sub-step run correct."""

    def ok(c, args):
        meta = c.kwargs
        sub = meta.get("N_SUBTILES", 1)
        tma_a, tma_b = tma_operands(c)
        if (
            meta.get("WARP_SPEC") and c.num_warps == 4 and "STORE" not in args
            and dgrad_wgmma(c) and is_sm90() and is_triton_greater_or_equal("3.8")
            and all(t.is_contiguous() or vectorizable_rows(t, alignment=32) for t in (args["A"], args["B"]))
        ):
            if args.get("Bs") is None:
                # H100, Triton 3.8/3.9: 3,500+ partition or descriptor failures outside this WGMMA geometry.
                if not (tma_a and meta["BLOCK_SIZE_M"] == 64 and meta["BLOCK_SIZE_K"] <= 128):
                    return False
                # H100, Triton 3.8/3.9: pointer-weight cubin probes lowered illegal 2-byte cp.async copies.
                if not tma_b:
                    return False
            elif (
                sub == 1 and meta["BLOCK_SIZE_M"] == 64 and tma_a and tma_b and args.get("INT_BITS")
                and all(args.get(name) is None for name in ("Bz", "Perm", "BsGlobal"))
            ):
                bn, bk = meta["BLOCK_SIZE_N"], meta["BLOCK_SIZE_K"]
                # H100, Triton 3.8/3.9: 184 scale tiles above 64 values failed the WGMMA producer commit.
                if bn <= 64 and bk <= 128 and bn * max(1, bk // args["SCALE_GROUP_K"]) > 64:
                    return False
        if (
            meta.get("WARP_SPEC") and c.num_warps == 16 and "STORE" not in args
            and is_sm90() and is_triton_greater_or_equal("3.8") and args.get("Bs") is not None
            and (meta["BLOCK_SIZE_M"], meta["BLOCK_SIZE_N"], meta["BLOCK_SIZE_K"]) == (128, 64, 512)
        ):
            scale_dtype, scale_group = args["Bs"].dtype, args["SCALE_GROUP_K"]
            if sub == 1 and tma_b and scale_dtype == torch.uint8 and scale_group == 32:
                # H100, Triton 3.8/3.9: this MXFP4/MXFP8 tile exceeded PTXAS's 128-register budget.
                return False
            if (
                sub == 2 and args["A"].dtype == args["C"].dtype == torch.bfloat16
                and all(args.get(name) is None for name in ("Bz", "Perm", "BsGlobal"))
                and not args.get("SWIZZLED_SCALES")
                and (
                    args.get("INT_BITS") == 4 and scale_group == 128
                    or args.get("WEIGHT_VALUES_PER_BYTE") == 2 and scale_dtype == torch.uint8 and scale_group == 32
                    or scale_dtype == torch.float32 and scale_group == 32 and args["Bs"].stride()[-2:] == (0, 0)
                )
            ):
                # H100, Triton 3.8/3.9: 82 two-subtile probes needed 154 registers with a 128-register budget.
                return False
        if sub == 1:
            return True
        bn = config_dim(c, args, "BLOCK_SIZE_N")
        if not meta.get("WARP_SPEC") or tma_a and not tma_b or bn // sub < min_rows:
            return False
        legacy_blackwell = is_sm10x() and is_triton_greater_or_equal("3.8") and not is_triton_greater_or_equal("3.9")
        if (
            is_sm90() and is_triton_greater_or_equal("3.9") and "STORE" not in args and args.get("Bs") is None
            and tma_b and c.num_warps == 16 and meta["BLOCK_SIZE_M"] == 64
            and meta["BLOCK_SIZE_K"] == 512 and bn <= 64
            and args["A"].dtype == torch.float16 and args["B"].dtype == torch.bfloat16
        ):
            # H100, Triton 3.9: 20 FP16 activation probes failed PTXAS register allocation at this WGMMA geometry.
            return False
        if (
            legacy_blackwell and tma_b and not tma_a and c.num_warps == 8 and dgrad_tcgen05(c)
            and args["A"].dtype == torch.bfloat16 and args.get("Bs") is not None and args["Bs"].dtype == torch.float32
            and not args.get("INT_BITS") and args["A"].data_ptr() % 16 == 0 and args["B"].is_contiguous()
            and args.get("BsGlobal") is None
        ):
            # B200 / Triton 3.8: 125 two-subtile allocations used 36 warps, exceeding the 1,024-thread CTA limit.
            if c.num_warps + weight_descriptor_worker_warps(c) > 32:
                return False
        if (
            legacy_blackwell and tma_a and tma_b and c.num_warps == 8 and meta["BLOCK_SIZE_M"] >= 64
            and args["A"].dtype == torch.float16 and args["B"].dtype in (torch.bfloat16, torch.float16)
            and args.get("Bs") is None
        ):
            cast_b = args["B"].dtype == torch.float16
            workers = dgrad_descriptor_workers(c, True, cast_b, False)
            # B200 / Triton 3.8: shrinking the FP16 to TMEM worker failed relayout in 94 two-subtile probes.
            if workers[int(cast_b)] < c.num_warps and (not cast_b or c.num_stages > 2):
                return False
        if (
            legacy_blackwell and tma_b and c.num_warps in (4, 8) and meta["BLOCK_SIZE_M"] >= 64
            and args.get("INT_BITS") in (2, 4) and args.get("BsGlobal") is None
        ):
            bk, bm = meta["BLOCK_SIZE_K"], meta["BLOCK_SIZE_M"]
            symmetric = args.get("Bz") is None and args.get("Perm") is None
            bf16 = args["A"].dtype == torch.bfloat16
            # B200 / Triton 3.8: 147 mixed and 286 dual-descriptor INT2/4 probes failed relayout below this extent.
            if bn // sub * bk < 16384 and (not tma_a or symmetric and bf16):
                return False
            aligned = args["A"].data_ptr() % 16 == 0 and args["B"].is_contiguous()
            if not tma_a and symmetric and c.num_warps == 8 and bf16 and aligned:
                # B200, Triton 3.8: 100 INT2/4 weight-descriptor probes exceeded the CTA limit at 36 warps.
                if c.num_warps + weight_descriptor_worker_warps(c, narrow_integer=True) > 32:
                    return False
            if not tma_a and symmetric and "STORE" in args and c.num_warps == 8 and bf16:
                bits = args["INT_BITS"]
                sorted_rows = args.get("ScatterIdx") is None and args.get("GatherIdx") is None
                # B200, Triton 3.8.0: 16 sorted and three routed/sorted INT2/4 probes failed PTXAS allocation.
                if sorted_rows and bn in (128, 256) and c.num_stages in (2, 5):
                    if bm == 64 and bk == 512 or bits == 4 and bm in (64, 128) and bk == 256:
                        return False
                if bits == 2 and (bm, bn, bk) == (128, 128, 256) and c.num_stages == 5:
                    return False
        return True

    return config_filter(ok)


def grouped_pre_hook(nargs):
    """Per-config pre_hook of the grouped kernels: the operand descriptor boxes, and the packed schedule for the
    configs that read it."""
    rebind_grouped_descriptors(nargs)
    fill_packed_schedule(nargs)


def grouped_mx_pre_hook(nargs):
    """``grouped_pre_hook`` plus the MX scale boxes."""
    rebind_grouped_mx_descriptors(nargs)
    fill_packed_schedule(nargs)


# ``GROUP_SIZE_M`` depths the grouped tiles are tuned over (1 is the row-major tile id). ``tile_order_pruner`` keeps
# only 1 where an expert averages fewer than two M-tiles. Fresh 100-trial tunes, B200, Mixtral gate|up at T=16384
# (32 M-tiles per expert) crown 32: MXFP8 1.23x and row-wise FP8 1.06x the previous fixed order.
GROUPED_GROUP_SIZES_M = (1, 4, 8, 32)


def mx_grouped_configs():
    configs = get_accelerator_autotuning_configs(
        group_sizes_m=GROUPED_GROUP_SIZES_M,
        packed_schedule=True,
        mx=True,
        tune_block_nk=True,
        tune_block_m=True,
        compute_modes=("dot_scaled", "dot"),
        a_memory_modes=("descriptor", "pointer"),
        b_memory_modes=("descriptor", "pointer"),
        pre_hook=grouped_mx_pre_hook,
        warp_spec=True,  # dot_scaled+WS+TMA compiles+wins on a clean context (was a num_warps=2 misread)
    )  # prefill: no scalar branch; TMA descriptor vs pointer loads on both operands

    for config in configs:
        config.kwargs["PIPELINE"] = "k_loop"

    seeds = (
        [
            c
            for c in configs
            if c.kwargs["WARP_SPEC"]
            and c.kwargs["COMPUTE_MODE"] == "dot_scaled"
            and c.kwargs["BLOCK_SIZE_M"] == 128
            and c.kwargs["A_MEMORY_MODE"] == c.kwargs["B_MEMORY_MODE"] == "host_descriptor"
            and c.kwargs["BLOCK_SIZE_N"] >= 128
            and c.kwargs["BLOCK_SIZE_K"] in (128, 256)
            and c.num_warps == 4
        ]
        if is_sm10x()
        else []
    )

    for config in configs:
        config.kwargs["SWAP_AB"] = False

    # BK=512 halves the swapped tile's K steps: GLM-5.2 NVFP4 T=64 (E256 H6144 I2048) 762 -> 713 us at 2 stages.
    # No warp-specialized swapped tile: they fail TritonGPU lowering (PassManager::run failed, Triton 3.9).
    swapped = (
        [
            triton.Config(
                dict(
                    BLOCK_SIZE_M=bm,
                    BLOCK_SIZE_N=bn,
                    BLOCK_SIZE_K=bk,
                    COMPUTE_MODE="dot_scaled",
                    WARP_SPEC=False,
                    GROUP_SIZE_M=1,
                    PACKED_SCHEDULE=False,
                    A_MEMORY_MODE=a_mode,
                    B_MEMORY_MODE=b_mode,
                    PIPELINE="k_loop",
                    SWAP_AB=True,
                ),
                num_warps=4,
                num_stages=stages,
                pre_hook=grouped_mx_pre_hook,
            )
            for bm in (16, 32, 64)
            for bn in (64, 128)
            for bk in (128, 256, 512)
            for stages in (2, 3, 4)
            for a_mode in ("pointer", "host_descriptor")
            for b_mode in ("pointer", "host_descriptor")
        ]
        if is_sm10x()
        else []
    )
    return configs + pipeline_autotuning_configs(seeds, ("tile_loop", "flattened")) + swapped


def grouped_dot_configs():
    return get_accelerator_autotuning_configs(
        group_sizes_m=GROUPED_GROUP_SIZES_M,
        packed_schedule=True,
        tune_block_nk=True,
        warp_spec=True,
        tune_block_m=True,
        a_memory_modes=("descriptor", "pointer"),
        b_memory_modes=("descriptor", "pointer"),
        pre_hook=grouped_pre_hook,
    )


def block_fp8_grouped_configs():
    """The block-FP8 grouped grid (quant-block N/K pinned at launch), plus warp-specialized host-TMA tiles over the
    output-tile pipelines (sm10x)."""
    configs = get_accelerator_autotuning_configs(
        group_sizes_m=GROUPED_GROUP_SIZES_M,
        packed_schedule=True,
        warp_spec=True,
        tune_block_m=True,
        a_memory_modes=("descriptor", "pointer"),
        b_memory_modes=("descriptor", "pointer"),
        pre_hook=grouped_pre_hook,
    )
    for config in configs:
        config.kwargs["PIPELINE"] = "k_loop"
    if is_sm10x():
        seeds = [
            c
            for c in configs
            if c.kwargs["WARP_SPEC"]
            and c.kwargs["A_MEMORY_MODE"] == c.kwargs["B_MEMORY_MODE"] == "host_descriptor"
            and c.kwargs["BLOCK_SIZE_M"] == 128
            and c.num_stages in (3, 4)
            and c.num_warps in (4, 8)
        ]
        configs.extend(pipeline_autotuning_configs(seeds, ("tile_loop", "flattened")))
    return configs


def block_dynamic_fp8_grouped_configs():
    """The block-FP8 grouped grid plus swapped token tiles (weight rows on the tcgen05 M side) for experts holding
    16-64 rows, where an unswapped BM <= 32 tile runs on mma.sync."""
    configs = block_fp8_grouped_configs()
    for config in configs:
        config.kwargs["SWAP_AB"] = False
    if is_sm10x():
        configs.extend(
            clone_config(c, SWAP_AB=True)
            for c in list(configs)
            if c.kwargs["BLOCK_SIZE_M"] in (16, 32, 64) and c.kwargs["PIPELINE"] == "k_loop"
        )
    return configs


def tensor_grouped_configs():
    """The shared grouped dot grid, plus warp-specialized host-TMA tiles over the output-tile pipelines (sm10x)."""
    configs = grouped_dot_configs()
    for config in configs:
        config.kwargs["PIPELINE"] = "k_loop"
        config.kwargs["SWAP_AB"] = False
    if is_sm10x():
        seeds = [
            c
            for c in configs
            if c.kwargs["WARP_SPEC"]
            and c.kwargs["A_MEMORY_MODE"] == c.kwargs["B_MEMORY_MODE"] == "host_descriptor"
            and c.kwargs["BLOCK_SIZE_M"] == 128
            and c.kwargs["BLOCK_SIZE_K"] == 128
            and c.num_stages in (3, 4)
            and (c.kwargs["BLOCK_SIZE_N"], c.num_warps) in ((128, 8), (256, 4))
        ]
        configs.extend(pipeline_autotuning_configs(seeds, ("tile_loop", "flattened")))
        # Swapped small-token tiles put the weight rows on the MMA M side, for experts averaging a few routed rows
        # (grouped_swap_scope_pruner), as in the INT grid. Mistral-4 FP8 static MoE: T=512 737 -> 616 us, T=256
        # 585 -> 561 us; the gate|up tile wants BK=256 (BN=128, 3 stages: a further 482 -> 473 us at T=64).
        # No warp-specialized swapped tile: they fail TritonGPU lowering (PassManager::run failed, Triton 3.9).
        configs += [
            triton.Config(
                dict(
                    BLOCK_SIZE_M=bm,
                    BLOCK_SIZE_N=bn,
                    BLOCK_SIZE_K=bk,
                    WARP_SPEC=False,
                    GROUP_SIZE_M=1,
                    A_MEMORY_MODE=a_mode,
                    B_MEMORY_MODE="host_descriptor",
                    PACKED_SCHEDULE=False,
                    PIPELINE="k_loop",
                    SWAP_AB=True,
                ),
                num_warps=4,
                num_stages=stages,
                pre_hook=grouped_pre_hook,
            )
            for bm, bn, (bk, stages), a_mode in itertools.product(
                (16, 32), (64, 128), ((128, 3), (128, 4), (256, 2), (256, 3)), ("pointer", "host_descriptor")
            )
        ]
    return configs


def tensor_grouped_warp_spec_pruner():
    def ok(c, args):
        if not c.kwargs.get("WARP_SPEC"):
            return True
        packed = c.kwargs.get("PACKED_SCHEDULE")
        # RTX 4090, Triton 3.8 and 3.9: 80 row-major unpacked WS probes failed in NVGPUWarpSpecialization.
        if is_nvidia() and torch.cuda.get_device_capability() == (8, 9) and is_triton_greater_or_equal("3.8"):
            return packed or c.kwargs.get("GROUP_SIZE_M") != 1
        # H100, Triton 3.9: 24 packed or M-major WS probes failed in TaskIdPropagation.
        if is_sm90() and is_triton_greater_or_equal("3.9"):
            return not (packed or c.kwargs.get("GROUP_SIZE_M") == 1)
        return True

    return config_filter(ok)


def mx_weight_only_grouped_configs():
    configs = get_accelerator_autotuning_configs(
        group_sizes_m=GROUPED_GROUP_SIZES_M,
        packed_schedule=True,
        swap_ab_prefill=True,
        tune_block_nk=True,
        tune_block_m=True,
        warp_spec=True,
        compute_modes=("dot", "dot_scaled"),
        a_memory_modes=("descriptor", "pointer"),
        b_memory_modes=("descriptor", "pointer"),
        pre_hook=grouped_pre_hook,
    )
    for config in configs:
        config.kwargs["PIPELINE"] = "k_loop"
    # Overlap consecutive output tiles behind the computed-lhs prefill seeds.
    for config in [c for c in configs if c.kwargs["SWAP_AB"] and c.num_stages == 2]:
        for packed in (False, True):
            seed = triton.Config(
                dict(config.kwargs, PACKED_SCHEDULE=packed),
                num_warps=config.num_warps,
                num_stages=config.num_stages,
                pre_hook=config.pre_hook,
            )
            configs.extend(pipeline_autotuning_configs([seed], ("tile_loop", "flattened")))
    # one-row tiles on the CUDA-core reduce (the batched kernel's decode arm), below half a routed row per expert
    # (grouped_scalar_decode_pruner): a fine decode grid instead of a mostly empty MMA tile
    scalar = narrow_scalar_autotuning_configs(
        block_ms=(1,),
        block_ns=(8, 16, 32),
        WARP_SPEC=False,
        PACKED_SCHEDULE=False,
        SWAP_AB=True,
        PIPELINE="k_loop",
        GROUP_SIZE_M=1,
        A_MEMORY_MODE="pointer",
        B_MEMORY_MODE="pointer",
    )
    for config in scalar:
        config.pre_hook = grouped_pre_hook
    return configs + scalar


def full_precision_grouped_configs():
    """The grouped dot grid, plus on sm_100 the output-tile pipelines, 256-row tiles, and swapped token tiles: weight
    rows on the tcgen05 M side and a 16-128-row token tile on N, for experts holding a few dozen rows
    (``grouped_swap_scope_pruner``)."""
    configs = grouped_dot_configs()

    for config in configs:
        config.kwargs["PIPELINE"] = "k_loop"
        config.kwargs["SWAP_AB"] = False

    if is_sm10x():
        seeds = [
            c
            for c in configs
            if c.kwargs["WARP_SPEC"]
            and c.kwargs["A_MEMORY_MODE"] == c.kwargs["B_MEMORY_MODE"] == "host_descriptor"
            and c.kwargs["BLOCK_SIZE_M"] == 128
            and c.kwargs["BLOCK_SIZE_K"] == 64
            and c.num_stages == 4
            and (c.kwargs["BLOCK_SIZE_N"], c.num_warps) in ((128, 8), (256, 4))
        ]
        configs.extend(pipeline_autotuning_configs(seeds, ("tile_loop", "flattened")))
        # 256-row tiles: two M=128 MMAs per CTA read each weight tile once for an expert's ~192-256 rows, where
        # two 128-row tiles fetch it twice (DeepSeek-V4 gate|up + GLU, B200: 2238 vs 2460us). The packed schedule
        # is built for BM=128 only.
        configs.extend(
            triton.Config(
                dict(
                    BLOCK_SIZE_M=256,
                    BLOCK_SIZE_N=bn,
                    BLOCK_SIZE_K=64,
                    WARP_SPEC=True,
                    GROUP_SIZE_M=g,
                    PACKED_SCHEDULE=False,
                    A_MEMORY_MODE="host_descriptor",
                    B_MEMORY_MODE="host_descriptor",
                    PIPELINE="k_loop",
                    SWAP_AB=False,
                ),
                num_warps=w,
                num_stages=st,
                pre_hook=grouped_pre_hook,
            )
            for bn in (64, 128)
            for g in (1, 8)
            for w in (4, 8)
            for st in (3, 4)
        )
        configs.extend(
            clone_config(c, SWAP_AB=True)
            for c in list(configs)
            if c.kwargs["BLOCK_SIZE_M"] in (16, 32, 64, 128)
            and c.kwargs["BLOCK_SIZE_N"] == 128
            and c.kwargs["PIPELINE"] == "k_loop"
            and not c.kwargs["SWAP_AB"]
        )

    return configs


def _block_fp8_grouped_store_smem(c, args, bm, rows, rings, scale_scratch=0):
    """Shared slots that stay live across the output-tile boundary."""
    mma = 8 if rows > 128 else 16
    ready = 8 * c.num_stages
    schedule = () if c.kwargs.get("PACKED_SCHEDULE") else (4 * args["NUM_EXPERTS_POW2"],) * 2
    buffers = sorted((ready, ready, mma, mma) + schedule, reverse=True)
    gathered = args["GatherIdx"] is not None
    combined = rings + epilogue_store_scratch(c, args) + (2 * bm if gathered else 0) + scale_scratch
    if scale_scratch and schedule and schedule[0] < 8:
        # The worker state precedes the one-element schedule buffers. The
        # ungathered exit reduction shares their alignment budget.
        size = shared_memory_end(combined, sorted((ready, ready, mma, mma), reverse=True)) + 8
        if gathered:
            return shared_memory_end(size, schedule)
        if rows <= 128:
            size = shared_memory_end(size, schedule[:1])
            schedule = schedule[1:]
        return shared_memory_end(triton.cdiv(size, 128) * 128 + 8, schedule)
    size = shared_memory_end(combined, buffers)
    if gathered:
        return size + (8 if scale_scratch else 4)
    # The output partition's reduction scratch starts on a 128-byte boundary.
    if scale_scratch:
        size = triton.cdiv(size + 4, 128) * 128
    else:
        size = max(size + 4, triton.cdiv(size, 128) * 128)
    return size + 8


def _block_fp8_grouped_mma_v2_smem(c, args, bm, rows, bk, *, dynamic):
    """Value rings, descriptor barriers and block-scale reduction scratch."""
    if not is_nvidia() or not is_triton_greater_or_equal("3.8"):
        return None
    major, minor = torch.cuda.get_device_capability()
    emulated = (major, minor) == (8, 9)
    if not (emulated or major in (9, 12)):
        return None
    offset_a, offset_b = (args[k].data_ptr() % 16 != 0 for k in ("A", "B"))

    stages, sets = c.num_stages, c.num_stages - 1
    tma_a, tma_b = tma_operands(c)
    a = bm * bk * args["A"].element_size()
    b = rows * bk
    cast = bm * bk if a != bm * bk else 0
    scale_reduction = 4 * min(c.num_warps, 4) if dynamic and not args.get("GATE") else 0
    a_sets = int(not cast) if offset_a else sets
    b_sets = 1 if offset_b else sets
    ws = c.kwargs.get("WARP_SPEC")
    if ws and major == 12:
        warps = c.num_warps
        if dynamic and args["As"].dtype == torch.uint8 and bm >= 128 and not c.kwargs.get("SWAP_AB"):
            # The scaled MMA carries an FP32 accumulator through shared.
            tiles = a_sets * a + b_sets * b + 4 * bm * rows
            scale_copy = bm if warps == 4 else 0
            return shared_memory_end(tiles + scale_copy, (8 * sets,) * int(tma_a or tma_b)) + warps

        loop = (stages if tma_a else a_sets) * a + (stages if tma_b else b_sets) * b + cast
        scale_copy = 4 * bm if dynamic and bm >= 128 and warps == 4 else 0
        if offset_a or offset_b:
            # Software scaling can reuse the synchronous operand exchange.
            scale_copy = scale_reduction = 0
        if tma_a and tma_b:
            return shared_memory_end(loop + max(132, scale_copy), (8 * stages,) * 4) + 4
        if tma_a or tma_b:
            size = shared_memory_end(loop + scale_copy, (8 * stages,) * 2)
            if scale_reduction and not scale_copy:
                size = shared_memory_end(size, (scale_reduction,), alignment=128)
            return size + 4
        return loop + max(scale_copy, scale_reduction)

    if emulated:
        # Four-warp specialization lowers the loop to synchronous FP8 tiles on Ada.
        synchronous = ws and c.num_warps == 4
        if synchronous:
            a_live = bm * bk
            b_live = b
            cast = 0
        else:
            a_live = a if tma_a else a_sets * a
            b_live = min(b, 8192 * c.num_warps) if tma_b else b_sets * b
        scaled = ws and dynamic and bm >= 128 and tma_a and args["As"].dtype == torch.uint8
        if scaled:
            # The exponent-scaled dot can reuse the activation slot for its decoded BF16 weight.
            decoded = 2 * b
            if offset_b and not synchronous:
                # The synchronous weight feeds the BF16 conversion directly without a packed FP8 stage.
                return max(a_live, decoded)
            return max(a_live + b_live, decoded) if synchronous or tma_b else b_live + max(a_live, decoded)
        # The per-block reduction can reuse a synchronous operand exchange.
        reduction = 0 if synchronous or tma_a or tma_b or offset_a or offset_b else scale_reduction
        return a_live + b_live + cast + reduction

    # The grouped legality pruners leave ordinary warp MMA on Hopper.
    # Its inline cast exchanges one FP16 tile and can reuse a synchronous weight tile.
    converted = (0 if offset_b else 2 * cast) if major == 9 else cast
    loop = a_sets * a + b_sets * b + converted
    queues = tma_a + tma_b if major == 9 else int(tma_a or tma_b)
    size = shared_memory_end(loop, (8 * sets,) * queues)
    if scale_reduction and not (offset_a or offset_b):
        return shared_memory_end(size, (scale_reduction,), alignment=128)
    return size


def block_static_grouped_smem(c, args) -> int | None:
    """Operand and epilogue staging for the grouped static FP8 dot."""
    meta = c.kwargs
    bm, bn, bk = (config_dim(c, args, f"BLOCK_SIZE_{axis}") for axis in "MNK")
    rows = weight_rows(args, bn)
    if not (is_sm10x() and is_triton_greater_or_equal("3.8")):
        return _block_fp8_grouped_mma_v2_smem(c, args, bm, rows, bk, dynamic=False)
    stages = c.num_stages
    ws = meta.get("WARP_SPEC")
    tcgen = tcgen05_dot(bm, c.num_warps)
    raw = args["A"].element_size() > 1
    tma_a, tma_b = tma_operands(c)
    a_tile, b_tile = bm * bk * args["A"].element_size(), rows * bk
    gathered = args["GatherIdx"] is not None
    b_streams = tma_b or args["B"].data_ptr() % 16 == 0

    if not b_streams:
        # A synchronous weight load keeps one tile, so only the activation transfers
        # can have a ring. The register MMA reuses the weight slot for its A cast.
        if ws and tma_a:
            indices = 4 * bm if gathered else 0
            return shared_memory_end(stages * a_tile + b_tile + indices, (8 * stages, 8 * stages, 16, 16)) + 8
        sets = stages - 1
        ready = ((8 * sets,) if tma_a else ()) + ((8,) if tcgen else ())
        synchronous = max(a_tile, b_tile) if raw and not tcgen else b_tile
        return shared_memory_end(sets * a_tile + synchronous, ready)

    if meta.get("PIPELINE", "k_loop") != "k_loop":
        return _block_fp8_grouped_store_smem(c, args, bm, rows, stages * (a_tile + b_tile))

    if ws and (tma_a or tma_b):
        indices = 4 * bm if gathered else 0
        ready = (8 * stages, 8 * stages)
        if raw:
            # The pointer A ring is released at the cast, one stage before TMA B.
            return shared_memory_end((stages - 1) * a_tile + stages * b_tile + indices, ready + (16, 16)) + 8
        size = stages * (a_tile + b_tile) + indices
        if tma_a and tma_b:
            # A gathered TMA adds the row-index memdesc to the partition captures.
            captures = 140 + 16 * gathered
            return shared_memory_end(size + captures, ready + (16, 16)) + 4
        return shared_memory_end(size, ready + (16, 16)) + 24

    sets = stages - 1
    if tcgen:
        if raw:
            return sets * (a_tile + b_tile) + 8
        if ws:
            return (stages + 1) * (a_tile + b_tile) + 24
        ready = (8 * stages,) if tma_a or tma_b else ()
        return shared_memory_end(stages * (a_tile + b_tile), ready + (16,))

    ready = (8 * sets,) * (tma_a + tma_b)
    converted = a_tile if raw else 0
    return shared_memory_end(sets * (a_tile + b_tile) + converted, ready)


def block_dynamic_grouped_smem(c, args) -> int | None:
    """Shared rings and software scale exchanges of the grouped dynamic FP8 dot."""
    meta = c.kwargs
    bm, bn, bk = (config_dim(c, args, f"BLOCK_SIZE_{axis}") for axis in "MNK")
    rows = weight_rows(args, bn)
    if not (is_sm10x() and is_triton_greater_or_equal("3.8")):
        return _block_fp8_grouped_mma_v2_smem(c, args, bm, rows, bk, dynamic=True)
    stages, warps = c.num_stages, c.num_warps
    ws, swap = meta.get("WARP_SPEC"), meta.get("SWAP_AB")
    tma_a, tma_b = tma_operands(c)
    a_tile, b_tile = bm * bk, rows * bk
    gathered = args["GatherIdx"] is not None
    native = bm >= 128 and not swap and args["As"].dtype == torch.uint8
    tcgen = tcgen05_dot(rows if swap else bm, warps)
    gate = args.get("GATE")
    packed = meta.get("PACKED_SCHEDULE")

    if meta.get("PIPELINE", "k_loop") != "k_loop":
        # The persistent native dot retains an extra activation-scale exchange.
        return _block_fp8_grouped_store_smem(c, args, bm, rows, stages * (a_tile + b_tile), bm if native else 0)

    sets = stages - 1
    indices = 4 * bm if gathered else 0
    b_streams = tma_b or args["B"].data_ptr() % 16 == 0
    if native:
        rings = (sets + tma_a) * a_tile + ((sets + tma_b) if b_streams else 1) * b_tile
        # The scales and completion slot reuse the partition captures.
        # The mixed loop can also reuse its pointer operand ring for those captures.
        captures = bm
        if tma_a and tma_b:
            captures = 148 + 16 * gate + 16 * (gathered and packed and not gate)
        return shared_memory_end(rings + indices + captures, (8 * stages, 8 * stages, 8, 8)) + 8

    # Ungated software rescaling reduces the broadcast weight-scale vector to a scalar.
    reduction = 0 if gate else 4 * min(warps, triton.cdiv(rows, 32))
    if not b_streams:
        a_ring = sets * a_tile
        if ws and tma_a:
            size = shared_memory_end(a_ring + a_tile + b_tile + indices, (8 * stages, 8 * stages, 16, 16))
            if reduction:
                reduce_start = triton.cdiv(size, 128) * 128
                return reduce_start + reduction + (8 if reduce_start == size else 0)
            return size + 8
        if tma_a and swap and tcgen:
            # With a synchronous B, the MMA's done slot follows B. If B is
            # larger than the A ring, the swizzle aligns the A ring after it.
            if b_tile > a_ring:
                alignment = min(1024, 8 * bk)
                size = shared_memory_end(b_tile + 8, (a_ring,), alignment=alignment)
                return shared_memory_end(size, (8 * sets,))
            return shared_memory_end(a_ring + b_tile, (8, 8 * sets))
        return a_ring + b_tile + (8 * sets if tma_a else 8 if tcgen else 0)
    # The swapped gated FP32 path stages the token's scale in the accumulator layout on 3.8.
    exchange_scale = gate and swap and args["As"].dtype == torch.float32 and not is_triton_greater_or_equal("3.9")
    scale = 4 * bm if exchange_scale else 0
    if tcgen:
        ready_empty = (8 * stages, 8 * stages, 16, 16)
        if ws and tma_a and tma_b:
            size = stages * (a_tile + b_tile) + indices + 144 + 16 * gathered
            return shared_memory_end(size, ready_empty) + 4
        if ws and (tma_a or tma_b):
            size = shared_memory_end(stages * (a_tile + b_tile) + indices, ready_empty) + 24
        elif ws:
            size = (stages + 1) * (a_tile + b_tile) + 24
        else:
            ready = (8 * stages,) if tma_a or tma_b else ()
            size = shared_memory_end(stages * (a_tile + b_tile), ready + (16,))
        return triton.cdiv(size, 128) * 128 + reduction if reduction else size + scale

    ready = (8 * sets,) * (tma_a + tma_b)
    size = sets * (a_tile + b_tile)
    if reduction and ready and reduction <= ready[0]:
        return triton.cdiv(shared_memory_end(size, ready), 128) * 128 + reduction
    return shared_memory_end(size + reduction, ready)


def full_precision_grouped_smem(c, args) -> int | None:
    """Allocation of the grouped BF16/FP16 dot, including the persistent store."""
    if not (is_nvidia() and is_triton_greater_or_equal("3.8")):
        return None
    major, minor = torch.cuda.get_device_capability()
    if major not in (8, 9, 10, 12):
        return None

    k = c.kwargs
    bm, bn, bk = (k[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    rows = weight_rows(args, bn)
    stages, warps = c.num_stages, c.num_warps
    swap, ws = k["SWAP_AB"], k["WARP_SPEC"]
    if major != 10 and k["PIPELINE"] != "k_loop":
        return None
    tc = tcgen05_dot(rows if swap else bm, warps)
    tma_a, tma_b = tma_operands(c)
    a_tile, b_tile = bm * bk * args["A"].element_size(), rows * bk * args["B"].element_size()
    stream_a = tma_a or args["A"].data_ptr() % 16 == 0
    stream_b = tma_b or args["B"].data_ptr() % 16 == 0
    gathered = args["GatherIdx"] is not None

    if major != 10:
        if major == 12 and ws:
            # SM12x keeps one extra stage for each specialized descriptor copy.
            if tma_a or tma_b:
                a_sets = stages if tma_a else stages - 1 if stream_a else 1
                b_sets = stages if tma_b else stages - 1 if stream_b else 1
                captures = 144 if tma_a and tma_b else 0
                queues = (8 * stages,) * (2 * (tma_a + tma_b))
                return shared_memory_end(a_sets * a_tile + b_sets * b_tile + captures, queues) + 4
            if stream_a and stream_b:
                # Both pointer tiles are transferred synchronously in the active partition.
                return a_tile + b_tile
        # Hopper lowers this schedule to ordinary pipelining even with warp_specialize.
        wgmma = major == 9 and (rows if swap else bm) >= 64 and warps >= 4
        sets = stages if wgmma else stages - 1
        emulated = major == 8
        a_sync = (emulated and tma_a) or args["A"].data_ptr() % 16 != 0
        a_live = (1 if a_sync else sets) * a_tile
        if emulated and tma_b:
            # Emulated descriptors feed a synchronous layout exchange.
            b_live = emulated_mma_v2_weight_smem(
                bm, rows, bk, warps, b_tile, ampere=minor < 9,
                contiguous_order=k["GROUP_SIZE_M"] == 1,
            )
            # A small row tile can exchange its complete accumulator at the store.
            if warps == 2 and not args["GATE"] and bm <= 32 and rows <= 128:
                return max(a_live + b_live, args["C"].element_size() * bm * rows)
            return a_live + b_live
        b_live = (sets if stream_b else 1) * b_tile
        queues = () if emulated or not (tma_a or tma_b) else (8 * sets,)
        return shared_memory_end(a_live + b_live, queues)

    if k["PIPELINE"] != "k_loop":
        rings = stages * (a_tile + b_tile)
        # The ready arrays, completion pairs, and unpacked expert starts
        # and ends stay live across output tiles.
        packed = k["PACKED_SCHEDULE"]
        schedule = () if packed else (4 * args["NUM_EXPERTS_POW2"],) * 2
        barriers = (8 * stages, 8 * stages, 16, 16)
        # Gathered indices exchange half a tile across partitions. With
        # contiguous input, the output partition has its own 8-byte slot.
        row_exchange = 2 * bm if gathered else 0
        size = shared_memory_end(rings + epilogue_store_scratch(c, args) + row_exchange, barriers + schedule)
        if gathered:
            return size + 4
        # The output partition's reduction scratch is aligned to 128 bytes.
        # The four warp-state bytes occupy padding when it is available.
        reduction = triton.cdiv(size, 128) * 128
        return max(size + 4, reduction) + 8

    sets = stages if tc else stages - 1
    a_sets = sets if stream_a else 2 if tc else 1
    b_sets = sets if stream_b else 2 if tc else 1
    a_live = a_sets * a_tile
    if swap and not stream_a and not tc:
        # A synchronous activation feeds the MMA v2 layout one panel at a time.
        if warps == 16:
            panel_rows = min(64, max(32, bm))
            a_live = min(a_tile, 2 * 256 * panel_rows) if bk >= 512 else a_tile
        else:
            a_live = min(a_tile, max(512 * warps, 16 * bm if bm >= rows else 0))
    rings = a_live + b_sets * b_tile
    if not ws:
        # Synchronous swapped MMAs schedule the TMA copies independently.
        ready_arrays = tma_a + tma_b if swap and not tc else int(tma_a or tma_b)
        return shared_memory_end(rings, (8 * sets,) * ready_arrays + ((16,) if tc else ()))

    if tc:
        ready_empty = (8 * stages,) * 2
        indices = 4 * bm if gathered else 0
        if tma_a and tma_b:
            captures = 136 if gathered else 124
            return shared_memory_end(rings + indices + captures, ready_empty + (8, 8)) + 4
        if tma_a or tma_b:
            # The asynchronously copied pointer operand determines the extra worker warps.
            pointer_tile = b_tile if tma_a else a_tile
            worker_warps = 8 if pointer_tile >= 16384 else 4
            return shared_memory_end(rings + indices, ready_empty + (16, 8, 8)) + worker_warps
        return rings + 16

    width = args["C"].element_size()
    gated = args["GATE"]
    full_gate = gated and (args["ACT_FN"] is None or args["PreAct"] is not None)
    if swap and warps == 16 and (gated or width == 4):
        # A native weight descriptor interleaves the gate and up halves at the store.
        store_columns = 128 if tma_b and width == 2 else 256
        store_values = bm * min(rows, store_columns)
        store = 4 * (min(store_values, 1024 * warps) if width == 2 else store_values)
    elif swap:
        store = min(bm, 64) * min(rows, 128) * (4 if gated and not full_gate else width)
    else:
        store = bm * min(rows, 128) * width if full_gate else 0

    if swap and not stream_a and not tma_b:
        return max(rings, store)

    # Synchronous WS stages a descriptor one slot deeper. Pointer-only loops
    # reuse the staging tile after converting the swapped activation to registers.
    if tma_a and tma_b:
        rings = stages * (a_tile + b_tile) + 132
        barriers = (8 * stages,) * 4
    elif tma_a or tma_b:
        rings += a_tile * tma_a + b_tile * tma_b
        barriers = (8 * stages,) * 2
    else:
        pointer_a_sets = int(not swap) if stream_b else sets
        return max(pointer_a_sets * a_tile + b_tile, store)

    return persistent_store_smem(rings, store, barriers)


def full_precision_grouped_tmem(c, args) -> int:
    """Tensor-memory columns of the grouped BF16/FP16 accumulator."""
    k = c.kwargs
    bm = k["BLOCK_SIZE_M"]
    bn = weight_rows(args, k["BLOCK_SIZE_N"])
    rows, columns = (bn, bm) if k["SWAP_AB"] else (bm, bn)
    if not tcgen05_dot(rows, c.num_warps):
        return 0
    return tcgen05_accumulator_columns(rows, columns, accumulator_buffers(c))


# Widest N tile the raw-activation (per-expert calibrated) arm survives; see
# raw_activation_pointer_pruner for the bisect.
RAW_ACT_MAX_BN = 128


def grouped_scalar_decode_pruner():
    """``early_config_prune`` admitting the grouped kernels' ``"scalar"`` CUDA-core arm only below half a routed
    row per expert (``2 * S < num_experts``): there the one-row tiles give single-token decode a fine grid (B200,
    Qwen3-30B-A3B INT4 gate|up T=1: 11.1 -> 7.0 us); from half a row up the MMA tile measured faster (T=8: 34.5 vs
    37.1 us), and at four rows the extra path anchor spent the down projection's trials on the wrong tiles (T=64:
    35.3 -> 60.6 us)."""

    def ok(c, args):
        return c.kwargs.get("COMPUTE_MODE") != "scalar" or 2 * args["S"] < args["num_experts"]

    return config_filter(ok)


def mxfp4_operand_warps_pruner():
    """``early_config_prune`` for a Triton 3.6 trap in the grouped MX kernel when an E2M1 operand meets MX (32-group)
    scales, either MXFP4 activations or the fused MXFP4 requant of the gate|up GLU: non-warp-specialized
    ``dot_scaled`` configs with a TMA-descriptor A and a 128-row tile at 4 or 8 warps hit an illegal instruction,
    which poisons the context for every later launch. Measured by running every admitted config in order on B200
    (MXFP8 weights, N=128 K=256): with MXFP4 output, 32 of 200 trap with swizzled output scales and 116 of 1200 with
    row-major ones; with MXFP4 activations every config outside this set runs. All traps are inside the set. Pointer
    A, BM <= 64, warp specialization, 2 and 16 warps all run. Some 8-warp 5-6 stage configs also run, but which ones
    moves with BN and the scale layout, so all of 8 warps is fenced. MXFP8 activations and output, and NVFP4, run the
    same configs. Applies below Triton 3.7 only."""

    def ok(c, args):
        if c.kwargs.get("COMPUTE_MODE") != "dot_scaled" or c.kwargs.get("WARP_SPEC"):
            return True
        if c.kwargs.get("A_MEMORY_MODE", "pointer") == "pointer":
            return True
        return c.kwargs["BLOCK_SIZE_M"] < 128 or c.num_warps not in (4, 8)

    def when(args):
        e2m1 = args["A"].dtype == torch.uint8 or args.get("OUTPUT_FORMAT") == "mxfp4"
        return args.get("SCALE_GROUP_K") == 32 and e2m1 and not is_triton_greater_or_equal("3.7")

    return config_filter(ok, when=when)


def mx_grouped_wgmma_register_pruner():
    def ok(c, args):
        m = c.kwargs
        if c.num_warps != 16 or m["COMPUTE_MODE"] != "dot_scaled" or m.get("SWAP_AB"):
            return True
        bm, rows = m["BLOCK_SIZE_M"], weight_rows(args, m["BLOCK_SIZE_N"])
        # H100, Triton 3.8/3.9: ptxas needs at least 158 registers for the 128x512 tile with a 128-register limit.
        return bm < 64 or bm * rows < 128 * 32 * c.num_warps

    return config_filter(ok, when=lambda args: is_sm90() and is_triton_greater_or_equal("3.8"))


def dgrad_grouped_warps_pruner():
    """Prune grouped dgrad configurations with known compile or numerical failures."""
    legacy_miscompile = not is_triton_greater_or_equal("3.7")
    bad = {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 256,
        "A_MEMORY_MODE": "pointer",
        "B_MEMORY_MODE": "host_descriptor",
        "num_warps": 2,
        "num_stages": 3,
    }

    def ok(c, args):
        if c.kwargs.get("WARP_SPEC") and is_triton_greater_or_equal("3.8"):
            full_precision = args.get("Bs") is None
            sm8x = is_nvidia() and torch.cuda.get_device_capability()[0] == 8
            # A100 and RTX 4090, Triton 3.8 and 3.9: all 118 full-precision WS probes failed in the pipeliner.
            if full_precision and sm8x:
                return False
            # H100, Triton 3.8/3.9: warp specialization failed 294 full-precision and 1,231 quantized four-warp probes.
            if c.num_warps == 4 and is_sm90():
                return False
            # Triton 3.8/3.9: four-warp INT2/4/8 task ID propagation failed for 635 A100 and 634 RTX 4090 probes.
            if sm8x and c.num_warps == 4 and args.get("INT_BITS"):
                return False
        # B200, Triton 3.8 and 3.9: descriptor gathers failed relayout outside 128-row, four-warp tiles.
        if (
            args.get("ScatterIdx") is not None and c.kwargs.get("WARP_SPEC")
            and c.kwargs.get("A_MEMORY_MODE", "pointer") != "pointer"
            and is_sm10x() and is_triton_greater_or_equal("3.8")
            and (c.kwargs["BLOCK_SIZE_M"] != 128 or c.num_warps != 4)
        ):
            return False
        # B200, Triton 3.6: the two-warp MXFP8 top-k config had 1.39 relative error in all three runs.
        if legacy_miscompile:
            kw = c.all_kwargs()
            return not all(kw.get(k) == v for k, v in bad.items())
        return True

    return config_filter(ok)


def gated_pointer_weight_warp_spec_pruner():
    """``early_config_prune`` dropping the ``warp_specialize`` configs that cannot lower on the
    weight-only grouped MX kernel's GATE arm, where the stacked gate|up tile doubles the weight
    extent to ``2 * BLOCK_SIZE_N``. With a pointer-mode weight (its masked load carries the
    ``other=0.0`` constant the WS partitioner cannot tag) the automatic-warp-specialization pass
    fails in ``TritonGPUOptimizePartitionWarps`` with ``RuntimeError: PassManager::run failed``,
    but only where the partitioner also has to split a descriptor-mode A, 16 warps, or a
    sub-128 M tile — plain pointer/pointer at BM=128 and w4/w8 compiles and is often the winner.

    Region measured by tuning the GPT-OSS W4A16 problem (N=K=2880) with a fresh Triton cache and
    an autotune ``log_path``: of 129 WS configs, the 12 that failed are exactly the ones this
    predicate names, and it drops none of the 117 that compiled. Every failure sat in the GATE
    shape — the ungated shape's 63 WS configs all compiled. Unfenced these are wasted compiles per
    new shape (the tuner memoizes them only after paying once). The ``BM < 128`` clause rests on a
    single observation, so it is the clause to revisit if a later probe contradicts it. CUDA-only;
    a no-op for ungated launches.

    NOT covered: the later ``dot_scaled`` arm adds 4 UNGATED failures (descriptor-A +
    pointer-B at num_warps>=8), outside this predicate's GATE scope. Left unfenced on
    purpose — the region separates only on a GATE x COMPUTE_MODE x A-mode x warps
    interaction, and every predicate wide enough to catch it also dropped working configs
    across the five probes. The tuner memoizes the 4 after paying once per shape, and this
    fence was re-checked against the two-arm grid: 0/207 working configs dropped."""

    def ok(c, args):
        if not c.kwargs.get("WARP_SPEC"):
            return True
        if c.kwargs.get("B_MEMORY_MODE", "pointer") != "pointer":
            return True
        # Triton 3.9 lowers them (GPT-OSS 60/60 and Qwen3 59/60 forced drops correct, the 60th a clean OutOfResources)
        return is_triton_greater_or_equal("3.9") or not (
            c.kwargs.get("A_MEMORY_MODE", "pointer") != "pointer"
            or c.num_warps >= 16
            or config_dim(c, args, "BLOCK_SIZE_M") < 128
        )

    return config_filter(ok, when=lambda args: args.get("GATE", False) and get_active_device_type() == "cuda")


def affine_scale_warp_spec_pruner():
    """``early_config_prune`` dropping ``warp_specialize`` on the grouped MX AFFINE (row-major,
    non-``SWIZZLED_SCALES``) scale path. Its per-(gathered-row, K-group) 2D pointer-gather scale
    load carries an ``other=0.0`` constant the WS partitioner cannot tag — the automatic-warp-
    specialization pass fails with ``'arith.constant' op does not have expected attribute
    ttg.partition``. The swizzled arm (gate + non-gate) loads the scale through a TMA descriptor
    (no such constant) and WS-compiles + wins, so the fused / deployment path keeps WS. CUDA-only;
    a no-op where ``SWIZZLED_SCALES`` isn't a kernel arg (defaults to allowing WS)."""

    def ok(c, args):
        if not c.kwargs.get("WARP_SPEC"):
            return True
        return args.get("SWIZZLED_SCALES", True)

    return config_filter(ok, when=lambda args: get_active_device_type() == "cuda")


def packed_schedule_scope_pruner(min_bm: int = 128):
    """``early_config_prune`` scoping ``PACKED_SCHEDULE`` rows to big-BM configs — the only
    regime the packed resolve wins (register relief unlocking pressure-walled tiles: DSV3
    bf16 forced pairs +10.7% at BM128 vs −12.5% at BM64/BN256 and a wash at BM32,
    2026-08-06; both tuned crowns chose BM128). Everywhere else the inline resolve's free
    ALU beats the packed arm's per-tile dependent loads, so those rows are tune-budget
    dilution (the axis would double the grid; this keeps it +25%). Swapped tiles, whose BLOCK_SIZE_M is the token side,
    do not lower with it in the MX, tensor and INT grouped kernels (Triton 3.9: every forced one a CompilationError)."""

    def ok(c, args):
        if not c.kwargs.get("PACKED_SCHEDULE"):
            return True
        return config_dim(c, args, "BLOCK_SIZE_M") >= min_bm

    return config_filter(ok)


def weight_only_dot_scaled_warps_pruner():
    """``early_config_prune`` keeping the weight-only grouped kernel's non-warp-specialized
    ``dot_scaled`` rows at ``num_warps=4``, the only count where that basin wins. On sm_10x the
    basin is a sharp peak, and the tuner's anchor for it lands on 2 or 8 warps (the interior-anchor
    rule ties 4 against 8, and 2 against 4), measures it 2-3x slow, and the TPE writes the whole
    branch off. GPT-OSS-120B MXFP4 gate|up at T=2048 (B200, Triton 3.9), BM=32 BN=64 BK=128,
    pointer A, TMA weight: 836 us at 4 warps, 1314 us at 2, 2097 us at 8; every tuned
    ``dot_scaled`` crown on these shapes is at 4 warps. Real tunes with and without it::

        gate|up MXFP4  T=512   982 -> 358 us     T=2048  1462 -> 924 us    T=8192 unchanged (dot)
        down    MXFP4  T=2048  848 -> 461 us     gate|up MXFP8  T=2048  1089 -> 1039 us

    Warp-specialized ``dot_scaled`` rows keep their counts: the partitioner sets their warps."""

    def ok(c, args):
        if c.kwargs.get("COMPUTE_MODE") != "dot_scaled" or c.kwargs.get("WARP_SPEC"):
            return True
        return c.num_warps == 4

    return config_filter(ok, when=lambda args: is_sm10x())


def tile_order_pruner(min_m_tiles_per_expert: int = 2):
    """``early_config_prune`` on the grouped ``GROUP_SIZE_M`` tile order: where an expert averages fewer than two
    M-tiles (``ceil(S / num_experts) < 2 * BLOCK_SIZE_M``, the quantity ``tokens_per_expert_bit_length`` buckets, so
    one key never mixes regimes) no adjacent M-tiles share a weight tile, so only the row-major order (1) is kept and
    the space is not widened (the remap is pure overhead there: DSV3 E256 block-FP8 down T2048, BM16: 1.016x).
    Above that every depth is searched: the best one follows the expert size (fresh tunes, B200, Mixtral gate|up
    T=16384 crowns 32, MXFP8 1.23x and row-wise FP8 1.06x the previous fixed order)."""

    def ok(c, args):
        bm = config_dim(c, args, "BLOCK_SIZE_M")
        ordered = triton.cdiv(args["S"], args["num_experts"]) >= min_m_tiles_per_expert * bm
        return ordered or c.kwargs.get("GROUP_SIZE_M", 1) == 1

    return config_filter(ok)


def warp_spec_scatter_epilogue_pruner(max_tile_bytes: int = 64 * 1024):
    """``early_config_prune`` dropping warp-specialized K-loop configs whose scattered epilogue tile
    exceeds ``max_tile_bytes``. The scattered store stages the tile through shared memory that reuses
    the loop's operand ring, and a 128 KB tile (fp32 output, BM=128 by 256 columns: BN=256, or BN=128
    gated with ``act_fn=None``) reads back corrupted rows (~2% of elements, up to 1e37) whenever the
    K-iteration count is 1 modulo ``num_stages`` (B200, Triton 3.9: s=2 at 3/5 iterations, s=3 at
    4/16, s=4 at 5). Descriptor stores, bf16 output, 64 KB tiles and non-warp-specialized loops
    are correct. ``ACT_FN`` is not a tune key, so a gated tile counts as 2*BN wide."""

    def ok(c, args):
        if (
            not c.kwargs.get("WARP_SPEC")
            or c.kwargs.get("PIPELINE", "k_loop") != "k_loop"
            or args.get("ScatterIdx") is None
        ):
            return True
        knobs = {**args, **c.all_kwargs()}  # block-scaled kernels fix BLOCK_SIZE_N to the scale block as an argument
        cols = (2 if knobs.get("GATE") else 1) * knobs["BLOCK_SIZE_N"]
        return knobs["BLOCK_SIZE_M"] * cols * args["C"].element_size() <= max_tile_bytes

    return config_filter(ok)


def raw_activation_pointer_pruner():
    """``early_config_prune`` scoping the RAW-activation arm to the pointer load and away from
    warp specialization. A calibrated scale held per expert leaves ``A`` unquantized for the
    kernel to quantize per tile (a gathered row serves several experts, so there is no single
    pre-quantized form), which puts a quantize INSIDE the K-loop and changes its structure:

    - the TMA gather cannot serve it at all (``async_tma_gather`` wants 4 contiguous elements
      per thread and the lowering fails), which at a deployment shape left the tuner no config;
    - ``BLOCK_SIZE_N`` above 128 traps the device at prefill scale — a sticky misaligned
      address. Bisected on B200 / Triton 3.8 with a COLD tune cache (a warm one replays a safe
      crown and hides it): holding BN <= 128 runs clean, while fencing warp specialization, the
      packed schedule, or BK < 128 each still trap. So the tile width is the variable, not the
      schedule, the memory mode or WS.

    A pre-quantized ``A`` keeps the full grid, unchanged — which is what the grouped prefill
    now hands it (``quantize_routed_rows_per_expert`` lays the routed rows out quantized once
    the row count pays for the copy), so the raw arm is reached below that regime, or above it
    when ``expand_regime`` keeps the gather. The BN fence is load-bearing there."""

    def ok(c, args):
        a = args.get("A")
        if getattr(a, "dtype", None) == FP8_DTYPE or args.get("As") is None:
            return True
        return (
            c.kwargs.get("A_MEMORY_MODE", "pointer") == "pointer"
            and config_dim(c, args, "BLOCK_SIZE_N") <= RAW_ACT_MAX_BN
        )

    return config_filter(ok)


def grouped_mx_swap_scope_pruner():
    """``early_config_prune`` scoping the grouped MX kernel's ``SWAP_AB`` tiles (weight rows on the scaled MMA's M
    operand, the token tile on N): ``dot_scaled`` only, the weight tile exactly the native 128 rows (``2 * BN`` under
    GATE), ``BK >= 128`` (swapped scaled MMAs below it trap on UE8M0 scales, ``mx_config_pruner``), and affine scales:
    the pre-swizzled activation-scale slab is laid out in 128-row expert tiles, which a BM < 128 token tile cannot
    index yet. Non-swapped configs pass untouched."""

    def ok(c, args):
        if not c.kwargs.get("SWAP_AB"):
            return True
        rows = weight_rows(args, config_dim(c, args, "BLOCK_SIZE_N"))
        if args.get("SWIZZLED_SCALES"):
            # whole 128-row swizzled weight blocks: the gate|up tile is its two blocks (256 rows, two native MMAs)
            rows_ok = config_dim(c, args, "BLOCK_SIZE_N") % 128 == 0 and rows <= 256
        else:
            rows_ok = rows == 128
        return (
            c.kwargs.get("COMPUTE_MODE") == "dot_scaled"
            and rows_ok
            and config_dim(c, args, "BLOCK_SIZE_K") >= 128
            and not c.kwargs.get("PACKED_SCHEDULE")
        )

    return config_filter(ok)


def grouped_swap_scope_pruner(max_rows_per_expert: int = 128):
    """``early_config_prune`` admitting a grouped kernel's swapped token tiles (weight rows on the MMA M side) only
    while experts average fewer than ``max_rows_per_expert`` routed rows: there a 16-64-row token tile beats the
    mostly empty unswapped tile (BF16, B200: up to 6% per GEMM at T=64-1024), while from 128 rows the unswapped
    tcgen05 tiles win every key and the swapped rows only spend the tune's trials. Non-swapped configs pass."""

    def ok(c, args):
        # tokens_per_expert_bucket: bit_length(ceil(S / E)) + 4 from one row per expert up
        max_bucket = (max_rows_per_expert - 1).bit_length() + 4
        return not c.kwargs.get("SWAP_AB") or args["tokens_per_expert_bit_length"] <= max_bucket

    return config_filter(ok)


def swizzled_scales_bm_pruner():
    """``early_config_prune`` pinning the grouped MX pre-swizzled (``SWIZZLED_SCALES``) arm to
    ``BLOCK_SIZE_M == 128`` and a whole-128-block ``BLOCK_SIZE_N``. BM: the offline act-quant lays each expert's scale
    slab out 128-padded, and the kernel's per-tile scale-block index (``pid_m``) only lines up
    when the M tile is exactly 128 (``build_tile_layout`` pads experts on the same granularity).
    BN: the scale is read as whole 128-row SWIZZLE_32_4_4 blocks off the descriptor (under GATE,
    the gate 128-block + the up 128-block stacked into the 2*BN tile); a sub-128 BN would need a
    partial-block read the descriptor can't express, while any whole multiple is a multi-block bulk
    load the pre_hook sizes per config — BN=256 wins the down GEMM (665 -> 576us at DSV4 prefill,
    bit-identical; GATE at 256 is the scaled-MMA width cap's veto, ``mx_config_pruner``).

    Both pins are swizzled-slab properties, so the un-swizzled (affine) arm keeps every BM and
    BN: ``build_tile_layout`` tiles any BM with a row mask, and the affine act-scale read is
    indexed by the gathered row, not ``pid_m``."""

    def ok(c, args):
        # a swapped token tile gathers its act scales by row (grouped_mx_swap_scope_pruner): only BN is pinned
        return (c.kwargs.get("SWAP_AB") or config_dim(c, args, "BLOCK_SIZE_M") == 128) and config_dim(
            c, args, "BLOCK_SIZE_N"
        ) % 128 == 0

    return config_filter(ok, when=lambda args: args.get("SWIZZLED_SCALES"))


def block_static_grouped_matmul_pruner():
    """``early_config_prune`` for the static block-FP8 grouped kernel's own dead cell, on top of the
    inherited block-dynamic map: a warp-specialized ``BLOCK_SIZE_M = 128`` gate|up tile with a
    pointer A and a descriptor B overflows tensor memory (576 > 512 columns) at every stage count,
    while pointer/pointer at the same tile compiles (B200, Triton 3.8, BN = 128 stacked)."""

    def ok(c, args):
        return not (
            args.get("GATE")
            and c.kwargs.get("WARP_SPEC")
            and config_dim(c, args, "BLOCK_SIZE_M") == 128
            and c.kwargs.get("A_MEMORY_MODE", "pointer") == "pointer"
            and c.kwargs.get("B_MEMORY_MODE", "pointer") != "pointer"
        )

    return config_filter(ok, when=lambda args: get_active_device_type() == "cuda")


def block_dynamic_grouped_matmul_pruner():
    """``early_config_prune`` for the block-dynamic grouped kernel: the Triton 3.7.1
    pipeliner-race guard, sized to its four-load-stream single-dot K-loop. The GATE arm
    shares the guard: post-activation-prequant it dots the stacked gate|up as the same
    single-dot loop (one wider weight tile, not a second dot/load stream) and was
    flake-verified race-free cross-process. Measured on sm_100, 15-fresh-process flake
    runs per cell, big and tiny shapes:

    - ``warp_specialize`` compiles iff ``num_warps % 4 == 0`` (its async partitions) and
      ``BLOCK_SIZE_M >= 64``, and is race-free everywhere it compiles — but on the POINTER
      arm it hits a lowering wall: "'arith.constant' op does not have expected attribute
      ttg.partition" -> PassManager::run failed (TritonGPUPipeline). The descriptor arm
      always compiles. The obvious suspect — the masked activation load's ``other=0.0``,
      which is the known cause of the analogous mx-grouped fence — was PROBED and is NOT
      it: dropping the mask entirely leaves every pointer cell below still failing, so the
      trigger is structural to the pointer arm, not that constant. Do not re-try the
      clamp-not-mask rewrite on this basis. Two INDEPENDENT legs, forced-config matrices,
      2026-08-21 B200:
        * ``num_warps >= 16`` fails at BM 64 AND 128, with fp32 scales as well as UE8M0 —
          a property of this loop under WS, not of the scaled MMA.
        * uint8/UE8M0 ``As`` on a native-M ``BLOCK_SIZE_M >= 128`` tile (the implicit
          ``dot_scaled`` arm) fails at every warps/stages cell: pointer 0/6, descriptor
          4/6 + 2 smem.
      Combined with the race guard below, the descriptor arm is the only BM=128 route for
      UE8M0 grouped — which is what makes the native tcgen05 tile reachable at all here.
    - The default pipeliner RACES at ``BLOCK_SIZE_M >= 64`` (3/15 wrong at BM64/w8) and is
      clean at BM16/32.

    The regions are disjoint, so per ``BLOCK_SIZE_M``: BM >= 64 keeps only the compilable
    WS configs, BM < 64 keeps only non-WS. CUDA-only — the race is a CUDA pipeliner
    artifact and the WS axis isn't emitted elsewhere.

    Also attached to the STATIC grouped kernel as an INHERITED guard: its three-load-stream
    K-loop (scalar act scale preloaded, no per-row ``as`` stream) was never flake-mapped —
    race soundness is per-loop-structure, so this map may over-fence it (perf cost) or, if
    the 3-stream loop races elsewhere, under-fence it. Re-map with multi-process flake runs
    before trusting the static attachment."""

    def ok(c, args):
        # On RTX 4090, NVGPUWarpSpecialization failed for 60 four-warp ordered configs on Triton 3.8 and 188 on 3.9.
        if (
            c.kwargs.get("WARP_SPEC") and c.num_warps == 4 and not c.kwargs.get("PACKED_SCHEDULE")
            and torch.cuda.get_device_capability() == (8, 9)
        ):
            return False
        bm = config_dim(c, args, "BLOCK_SIZE_M")
        if bm < 64:
            return not c.kwargs.get("WARP_SPEC")
        if not (c.kwargs.get("WARP_SPEC") and c.num_warps % 4 == 0):
            return False
        if c.kwargs.get("A_MEMORY_MODE") == "pointer":
            if c.num_warps >= 16:
                return False
            if getattr(args.get("As"), "dtype", None) == torch.uint8 and bm >= 128:
                return False
        return True

    return config_filter(ok, when=lambda args: get_active_device_type() == "cuda")


def _mx_grouped_dot_store_smem(c, args, bm):
    warps = c.num_warps
    bn = c.kwargs["BLOCK_SIZE_N"] * args["C"].shape[-1] // args["N"]
    output_width = args["C"].element_size()
    # Narrow accumulator layouts exchange a full tile before the vector store.
    full_bf16 = output_width == 2 and (bm == 64 and bn == 32 or warps == 8 and bm * bn == 4096)
    full_fp32 = output_width == 4 and bm == 64 and bn == 32 and warps == 8
    return bm * bn * output_width if full_bf16 or full_fp32 else epilogue_store_scratch(c, args)


def _mx_grouped_fp8_dot_smem(c, args, bm, rows, operands):
    """FP8 rings and FP32 scale broadcast for the affine software dot."""
    stages, warps = c.num_stages, c.num_warps
    scale_rows = min(rows, 16384 // bm) if warps == 4 else rows
    broadcast = 4 * scale_rows if rows >= 32 * warps else 0
    ready = (8 * stages,) if any(tma_operands(c)) else ()
    loop = shared_memory_end(stages * operands + broadcast, ready + (16,))
    return max(loop, _mx_grouped_dot_store_smem(c, args, bm))


def _mx_grouped_fp8_warp_mma_smem(c, args, bm, rows, bk):
    """FP8 rings and overlapping activation, weight, and scale conversions."""
    sets, warps = c.num_stages - 1, c.num_warps
    tma_a, tma_b = tma_operands(c)
    a_tile, b_tile = bm * bk, rows * bk
    a_sync = not tma_a and a_tile < 128 * warps
    b_sync = not tma_b and b_tile < 128 * warps
    rings = sets * (a_tile * (not a_sync) + b_tile * (not b_sync))

    # An eight-column MMA in a two-warp CTA shares the upper scale repetition.
    a_scale = 4 * bm if bm >= 32 * warps else 0
    b_scale_rows = min(rows, 256) if warps == 2 else rows
    b_scale = 4 * b_scale_rows if rows >= 32 * warps else 0
    scratch = max(a_tile * a_sync, b_tile * b_sync, a_scale, b_scale)
    loop = shared_memory_end(rings + scratch, (8 * sets,) * (tma_a + tma_b))

    bn = c.kwargs["BLOCK_SIZE_N"] * args["C"].shape[-1] // args["N"]
    width = args["C"].element_size()
    vector = max(1, min(16 // width, bm * bn // (32 * warps)))
    store = mma_v2_output_scratch(bm, bn, warps, width, vector=vector, split_gate=bn < rows)
    return max(loop, store)


def _mx_grouped_fp4_dot_smem(c, args, bm, rows, bk):
    """Packed rings and one decoded weight tile for a software dot."""
    sets, warps = c.num_stages - 1, c.num_warps
    tma_a, tma_b = tma_operands(c)
    a_ring = sets * bm * bk // 2
    b_tile = rows * bk // 2
    b_ring = sets * b_tile if tma_b or b_tile >= 128 * warps else 0
    ready = (8 * sets,) if tma_a or tma_b else ()
    if bk == args["SCALE_GROUP_K"]:
        decoded = rows * bk  # MXFP4 decodes to FP8 when the dot covers one scale group.
        if tma_b and sets == 1:
            # The packed descriptor tile starts after the MMA completion slot.
            tiles = shared_memory_end(a_ring + decoded + 8, (b_ring,), alignment=128)
            loop = shared_memory_end(tiles, ready)
        else:
            loop = shared_memory_end(a_ring + b_ring + decoded, (8, *ready))
    else:
        decoded = 2 * rows * bk
        # The multi-group dot redistributes the affine scales with the decoded BF16 operands.
        a_scale = (2 if warps == 4 else 8) * bm if bm == 128 else 0
        b_scale = 2 * rows if rows >= 32 * warps else 0
        queues = sorted((16, *ready), reverse=True)
        loop = shared_memory_end(a_ring + b_ring + decoded + max(a_scale, b_scale), queues)
    return max(loop, _mx_grouped_dot_store_smem(c, args, bm))


def _hopper_mx_grouped_smem(c, args, bm, rows, bk):
    """Packed MX operands and one decoded BF16 weight tile for WGMMA."""
    m = c.kwargs
    a, b, a_scales, b_scales = (args[name] for name in ("A", "B", "As", "Bs"))
    fp4 = b.dtype == torch.uint8
    warps = c.num_warps
    if not (
        is_triton_greater_or_equal("3.8") and bm >= 64 and warps >= 4
        and a.dtype == b.dtype and (fp4 or b.dtype == FP8_DTYPE)
        and all(vectorizable_rows(t, alignment=32) for t in (a, b))
        and all(t is not None and t.dtype == torch.uint8 and vectorizable_rows(t) for t in (a_scales, b_scales))
        and args["SCALE_GROUP_K"] == MX_SCALE_GROUP_K and args["K"] % bk == 0
        and args["N"] % m["BLOCK_SIZE_N"] == 0
        and all(args.get(name) is None or args[name].dtype == torch.int32 for name in ("GatherIdx", "ScatterIdx"))
        and args.get("PreAct") is None and not args.get("SWIZZLED_SCALES") and not args.get("SWIZZLED_OUT")
        and (args.get("OUTPUT_FORMAT") in ("mxfp4", "mxfp8") or args["C"].dtype == torch.bfloat16)
        and m["COMPUTE_MODE"] == "dot_scaled" and not m.get("WARP_SPEC") and not m.get("SWAP_AB")
    ):
        return None

    sets, groups = c.num_stages - 1, bk // MX_SCALE_GROUP_K
    tma_a, tma_b = tma_operands(c)
    tile_a, tile_b = bm * k_bytes(a, bk), rows * k_bytes(b, bk)
    values = tile_a * (tma_a or tile_a >= 128 * warps) + tile_b * (tma_b or tile_b >= 128 * warps)
    scales = 0
    if groups >= 4:
        # The packed dot broadcasts short scale panels. At BM=64, W=16
        # and four groups, the activation instead reads its scales synchronously.
        broadcast_a = fp4 and bm * groups <= 16 * warps and (groups, bm, warps) != (4, 64, 16)
        broadcast_b = fp4 and rows * groups <= 16 * warps
        if broadcast_a or affine_scales_stream(a_scales, bm, groups, warps):
            scales += bm * groups
        if broadcast_b or affine_scales_stream(b_scales, rows, groups, warps):
            scales += rows * groups

    # Triton 3.9 merges the MXFP8 TMA ready queues. The packed FP4
    # copies retain separate queues through the unpacking pipeline.
    merged = not fp4 and is_triton_greater_or_equal("3.9")
    queues = int(tma_a or tma_b) if merged else tma_a + tma_b
    # The gated and requantized stores reuse the mainloop's allocation.
    return shared_memory_end(sets * (values + scales) + 2 * rows * bk, (8 * sets,) * queues)


def mx_grouped_smem(c, args) -> int | None:
    """Operand and scale rings, compiler conversions, and barriers for grouped MX."""
    hopper = is_sm90()
    if not (hopper or is_sm10x()):
        return None
    k = c.kwargs
    rows = weight_rows(args, k["BLOCK_SIZE_N"])
    bm, bk, stages, warps = k["BLOCK_SIZE_M"], k["BLOCK_SIZE_K"], c.num_stages, c.num_warps
    if hopper:
        return _hopper_mx_grouped_smem(c, args, bm, rows, bk)

    per_set = bm * k_bytes(args["A"], bk) + rows * k_bytes(args["B"], bk)

    if k.get("COMPUTE_MODE") != "dot_scaled":
        if (
            not k.get("WARP_SPEC") and not k.get("PACKED_SCHEDULE") and args.get("PreAct") is None
            and args["A"].data_ptr() % 16 == args["B"].data_ptr() % 16 == 0
        ):
            group = args["SCALE_GROUP_K"]
            tc = tcgen05_dot(bm, warps)
            if bk == group and args["A"].dtype == args["B"].dtype == FP8_DTYPE:
                if tc:
                    return _mx_grouped_fp8_dot_smem(c, args, bm, rows, per_set)
                return _mx_grouped_fp8_warp_mma_smem(c, args, bm, rows, bk)
            fp4 = args["A"].dtype == args["B"].dtype == torch.uint8
            mx_dot = bk == group and not tma_operands(c)[0]
            nv_dot = bk == 2 * group and args["Bs"].dtype == FP8_DTYPE
            if tc and fp4 and (mx_dot or nv_dot) and args.get("OUTPUT_FORMAT") is None:
                return _mx_grouped_fp4_dot_smem(c, args, bm, rows, bk)
        return (stages - 1) * per_set

    group = 16 if args["Bs"].dtype == torch.float8_e4m3fn else 32
    sb = bk // group
    swap, swizzled = k.get("SWAP_AB"), args.get("SWIZZLED_SCALES")
    tc = tcgen05_dot(64, warps)
    native = tc and not swap and bm >= 128

    fp4_a, fp4_b = (args[operand].dtype in FP4_STORAGE for operand in ("A", "B"))
    if (native or tc and swap) and fp4_a != fp4_b:
        # The mixed scaled MMA reads its packed operand padded to one byte per value.
        per_set += (bm if fp4_a else rows) * bk // 2

    quantized_a = fp4_a or args["A"].dtype == FP8_DTYPE
    if not swap and not swizzled and not k.get("WARP_SPEC") and quantized_a and 16 <= bm <= 128:
        return mx_affine_smem(c, args, bm, rows, bk, sb, per_set)

    if swap and tcgen05_dot(rows, warps) and not k.get("WARP_SPEC"):
        # The swapped MMA keeps its token scales affine below a 128-row tile.
        a_scales = bm * sb
        b_scales = rows * sb
        a_stream = affine_scales_stream(args["As"], bm, sb, warps)
        b_stream = swizzled or affine_scales_stream(args["Bs"], rows, sb, warps)
        sets = stages - 1
        size = sets * (per_set + a_stream * a_scales + b_stream * b_scales)
        scratch = max(0 if a_stream else a_scales, 0 if b_stream else b_scales)
        transfer = (8 * sets,) if any(tma_operands(c)) or swizzled else ()
        # The MMA completion barrier reuses a full shared conversion tile.
        completion = () if scratch >= 128 else (8,)
        return shared_memory_end(size + scratch, transfer + completion)

    if swizzled and not swap and bm >= 128 and rows >= 128:
        if not k.get("WARP_SPEC") or args.get("GatherIdx") is not None:
            return _mx_grouped_swizzled_smem(c, args, bm, rows, sb, per_set, tc)

    if swizzled:
        per_set += (bm + rows) * sb
    else:
        affine = ((args.get("As"), bm), (args["Bs"], rows))
        per_set += sum(n * sb for t, n in affine if affine_scales_stream(t, n, sb, warps))

    sets = stages if native and swizzled else stages - 1
    # its decoded weight tile and the scale-broadcast scratch (<= 8 B a thread, measured)
    upcast = 2 * bk * rows + 256 * warps if tc and not swap and bm == 64 else 0
    return sets * per_set + upcast


def _mx_grouped_swizzled_smem(c, args, bm, rows, sb, values, tc):
    """Operand and swizzled-scale rings, with the partition handoffs of the grouped loop."""
    k = c.kwargs
    stages = c.num_stages
    tma_a, tma_b = tma_operands(c)
    scales = (bm + rows) * sb
    fp4_store = c.num_warps == 16 and args.get("OUTPUT_FORMAT") in ("mxfp4", "nvfp4")
    pack_scratch = 4 * bm * k["BLOCK_SIZE_N"] if fp4_store else 0
    if not k.get("WARP_SPEC"):
        sets = stages if tc else stages - 1
        # Native MMA and Triton 3.9's FP8 warp MMA share the activation and scale ready array.
        fp4 = args["A"].dtype in FP4_STORAGE
        separate_a = not tc and (fp4 or not is_triton_greater_or_equal("3.9"))
        transfers = 2 + tma_b + (tma_a and separate_a)
        barriers = (8 * sets,) * transfers + ((16,) if tc else ())
        loop = shared_memory_end(sets * (values + scales), barriers)
        # FP4 output changes the accumulator's column layout before packing.
        return max(loop, pack_scratch)

    if not tc:
        size = (stages - 1) * values + stages * scales
        return persistent_store_smem(size, pack_scratch, (8 * stages,) * 4)

    size = stages * (values + scales)
    transfer = (8 * stages, 8 * stages)
    pipeline = k.get("PIPELINE", "k_loop")
    if pipeline != "k_loop":
        # The output layouts overlap the scale rings. Gather exchanges half the i32 row indices.
        size += epilogue_store_scratch(c, args) + 2 * bm
        schedule = () if k.get("PACKED_SCHEDULE") else (4 * args["NUM_EXPERTS_POW2"],) * 2
        # Each live accumulator has one completion-barrier slot.
        mma_barrier = 8 if single_buffered_acc(pipeline, rows) else 16
        return shared_memory_end(size, transfer + schedule + (mma_barrier,) * 2) + 4

    size += 4 * bm
    if tma_a and tma_b:
        # Two value rings, two rank-six scale rings, three barriers and a
        # rank-one row-index memdesc. Also four descriptors, a TMEM handle
        # and five scalar arguments.
        captures = 2 * (8 + 3 * 4) + 2 * (8 + 6 * 4) + 3 * (8 + 2 * 4) + 12 + 5 * 8 + 5 * 4
        return shared_memory_end(size + captures, transfer + (8, 8)) + 4
    if not tma_b:
        size += 4 * rows
    return shared_memory_end(size, transfer + (16, 8, 8)) + 2 * c.num_warps


def mx_grouped_tmem(c, args):
    """Tensor-memory allocation of the scaled MMA and its decode operands."""
    meta = c.kwargs
    bm, bk = meta["BLOCK_SIZE_M"], meta["BLOCK_SIZE_K"]
    rows = weight_rows(args, meta["BLOCK_SIZE_N"])
    mma_m, mma_n = (rows, bm) if meta.get("SWAP_AB") else (bm, rows)
    if not tcgen05_dot(mma_m, c.num_warps):
        return 0
    pipeline = meta.get("PIPELINE", "k_loop")
    buffers = 1 if pipeline == "k_loop" or single_buffered_acc(pipeline, rows) else 2
    # Compute the occupied columns before rounding. In particular, scales
    # start immediately after a 16-column swapped accumulator.
    row_blocks = triton.cdiv(mma_m, 128)
    interleaved = mma_m == 64 and mma_n > 256
    columns = row_blocks * buffers * (mma_n // 2 if interleaved else mma_n)
    group = args["SCALE_GROUP_K"]
    if meta["COMPUTE_MODE"] == "dot_scaled":
        if mma_m >= 128:
            # Scale tiles have a column for each group per 128 operand rows.
            columns += (row_blocks + triton.cdiv(mma_n, 128)) * (bk // group)
        else:
            columns += bk // 2  # The scaled-dot fallback stages its decoded BF16 LHS.
    elif bk > group:
        columns += row_blocks * bk // 2
    elif args["A"].dtype in FP4_STORAGE:
        columns += row_blocks * bk // 4
    return allocated_tmem_columns(columns)


def _hopper_mx_weight_only_grouped_smem(c, args):
    """BF16 activations and one decoded MX weight tile for the Hopper WGMMA loop."""
    m = c.kwargs
    bm, bn, bk = (m[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    a, b, scales = args["A"], args["B"], args["Bs"]
    if not (
        is_triton_greater_or_equal("3.8") and bm >= 64 and c.num_warps in (4, 8)
        and a.dtype == args["C"].dtype == torch.bfloat16 and b.dtype in (torch.uint8, FP8_DTYPE)
        and vectorizable_rows(a, alignment=32) and vectorizable_rows(b, alignment=32)
        and scales.dtype == torch.uint8 and vectorizable_rows(scales)
        and args["SCALE_GROUP_K"] == MX_SCALE_GROUP_K and args["K"] % bk == 0 and args["N"] % bn == 0
        and all(args.get(name) is None for name in ("AsGlobal", "BsGlobal", "PreAct"))
        and all(args.get(name) is None or args[name].dtype == torch.int32 for name in ("GatherIdx", "ScatterIdx"))
        and (not args.get("GATE") or args.get("ACT_FN") is not None)
        and m["COMPUTE_MODE"] == "dot" and not m.get("WARP_SPEC") and not m.get("SWAP_AB")
    ):
        return None

    rows = weight_rows(args, bn)
    sets = c.num_stages - 1
    tma_a, tma_b = tma_operands(c)
    packed = rows * k_bytes(b, bk)
    weights = sets * packed if tma_b or packed >= 128 * c.num_warps else 0
    # WGMMA keeps one extra A tile live. Both TMA queues use the values
    # in flight, and the scales are read into the weight decode registers.
    activation = c.num_stages * bm * bk * a.element_size()
    decoded = rows * bk * a.element_size()
    return shared_memory_end(activation + weights + decoded, (8 * sets,) * (tma_a + tma_b))


def mx_weight_only_grouped_smem(c, args) -> int | None:
    """``mx_weight_only_matmul_grouped_kernel``: bf16/fp16 A tiles and raw MX weight tiles (FP4 packed), each
    ``num_stages`` deep under warp specialization with a TMA load, else ``num_stages - 1``, plus the arm's restaged
    tile: the ``dot_scaled`` upcast MMA reads a bf16 copy of A (a TMA-fed warp-specialized loop also stages its
    fp32 accumulator); a tcgen05 ``dot`` stages the decoded weight tile (its A copy goes to tensor memory), an
    ``mma.sync`` ``dot`` restages A in its operand layout, and either ``dot`` may restage the UE8M0 scale tile outside
    warp specialization. The CUDA-core arm exchanges the FP32 token and partial sums in a shared slot."""
    k = c.kwargs
    if k["COMPUTE_MODE"] == "scalar":
        if not (is_nvidia() and is_triton_greater_or_equal("3.8")):
            return None
        if any(not t.is_contiguous() or t.data_ptr() % 16 for t in (args["A"], args["B"], args["Bs"])):
            return None
        major, _ = torch.cuda.get_device_capability()
        if major not in (8, 9, 10, 12):
            return None
        bk = k["BLOCK_SIZE_K"]
        panel = 4 * 32 * c.num_warps
        # The contiguous input converts a warp panel on Hopper and newer.
        # Wider inputs retain a longer register repetition in the exchange.
        if args["A"].element_size() == 4:
            token = 4 * bk if major == 8 else max(panel, bk)
        elif bk > panel:
            token = 2 * bk
        else:
            token = 4 * bk if major == 8 else panel
        group = args["SCALE_GROUP_K"]
        # The 32-element reduction returns FP32 sums in tiles of four values per lane.
        sums = 4 * min(weight_rows(args, k["BLOCK_SIZE_N"]) * bk // group, panel) if group == MX_SCALE_GROUP_K else 0
        return max(token, sums)

    if is_sm90():
        return _hopper_mx_weight_only_grouped_smem(c, args)
    if not is_sm10x():
        return None

    rows = weight_rows(args, k["BLOCK_SIZE_N"])
    bm, bk, stages = k["BLOCK_SIZE_M"], k["BLOCK_SIZE_K"], c.num_stages
    a = args["A"]
    ws = k.get("WARP_SPEC")
    tma_a, tma_b = tma_operands(c)
    a_tile = bm * bk * a.element_size()
    scaled = k.get("COMPUTE_MODE") == "dot_scaled"
    tc = tcgen05_dot(rows if scaled else bm, c.num_warps)
    b_tile = rows * k_bytes(args["B"], bk)
    if not ws and c.num_warps in (2, 4, 8) and args["Bs"].dtype == torch.uint8:
        sets = stages - 1
        size = sets * (a_tile + b_tile)
        transfer = (8 * sets,) * (tma_a + tma_b)
        older_lowering = not is_triton_greater_or_equal("3.9")
        fp4 = args["B"].dtype in FP4_STORAGE
        scale_tile = rows * (bk // 32)
        if scaled:
            size += a_tile
            if not tma_b or older_lowering:
                scratch = scale_tile * (2 if tc and (older_lowering or rows == 64) else 1)
            else:
                scratch = 8 if tc else 0  # the conversion itself reuses the staged A tile
            if tma_b and tc:
                # A shorter weight ring follows the conversion slot. Its
                # swizzle determines the alignment of the ring.
                alignment = min(1024, 8 * k_bytes(args["B"], bk)) if sets * b_tile < a_tile else 16
                scratch = triton.cdiv(scratch, alignment) * alignment
            return shared_memory_end(size + scratch, transfer)

        size += 2 * rows * bk if tc else a_tile
        threads = 32 * c.num_warps
        scale_copy = scale_tile >= threads and (not tma_b or (not fp4 if tc else older_lowering))
        if scale_copy:
            if tc:
                size += min(2 * scale_tile, 512 * c.num_warps)
            else:
                size += min(rows, threads) * (bk // 32)
        barriers = ((16,) if tc else ()) + transfer
        return shared_memory_end(size, sorted(barriers, reverse=True))

    if scaled:
        extra = a_tile + (4 * rows * bm if ws and (tma_a or tma_b) else 0)
    else:
        extra = rows * bk * a.element_size() if tc else a_tile
        # the UE8M0 scale tile is restaged for the decode, except beside a TMA-loaded FP4 weight (measured)
        if not ws and not (tma_b and args["B"].dtype in FP4_STORAGE):
            # twice and at most 16 B a thread for tcgen05; one copy of at most a weight row a thread for mma.sync
            sb = bk // 32
            extra += min(2 * rows * sb, 512 * c.num_warps) if tc else min(rows, 32 * c.num_warps) * sb
    a_sets = stages if ws and tma_a else stages - 1
    b_sets = stages if ws and tma_b else stages - 1
    return a_sets * a_tile + b_sets * b_tile + extra


def mx_weight_only_grouped_tmem(c, args) -> int:
    """``weight_only_grouped_tmem`` for the MX weight-only kernel, whose tcgen05 ``dot`` also keeps its bf16 A tile
    in tensor memory and whose ``dot_scaled`` arm puts the weight rows on the MMA M side with the upcast weights as
    the tensor-memory operand. GPT-OSS gate|up (BN=256, BK=128): 512 + 64 = 576."""
    k = c.kwargs
    rows = weight_rows(args, k["BLOCK_SIZE_N"])
    bm, bk = k["BLOCK_SIZE_M"], k["BLOCK_SIZE_K"]
    if k.get("COMPUTE_MODE") == "dot_scaled":
        if not tcgen05_dot(rows, c.num_warps):
            return 0
        return (accumulator_buffers(c) * bm + bk // 2) * triton.cdiv(rows, 128)
    if k.get("COMPUTE_MODE") == "scalar" or not tcgen05_dot(bm, c.num_warps):
        return 0
    return accumulator_buffers(c) * rows + bk // 2


def block_fp8_weight_only_grouped_configs():
    configs = grouped_dot_configs()
    for config in configs:
        config.kwargs.update(SWAP_AB=False, PIPELINE="k_loop")
    # Decode tiles with the weight rows on the MMA's M side: an expert holding a row or two leaves most of a
    # 16-row token tile empty (B200, E128 H=I=6144 top-4 gate|up T=64: 1477 -> 1360 us; Qwen3-30B-A3B T=8
    # 37.1 -> 34.9 us). The INT grouped kernel measured slower swapped (its rows-major decode costs more).
    configs.extend(
        clone_config(c, SWAP_AB=True)
        for c in list(configs)
        if c.kwargs["BLOCK_SIZE_M"] <= 32
        and c.kwargs["BLOCK_SIZE_N"] in (64, 128)
        and c.kwargs["BLOCK_SIZE_K"] in (128, 256)
    )
    # Stage decoded weights on the MMA lhs and overlap consecutive output tiles.
    if is_sm10x():
        for packed in (False, True):
            seed = triton.Config(
                dict(
                    BLOCK_SIZE_M=128,
                    BLOCK_SIZE_N=64,
                    BLOCK_SIZE_K=256,
                    WARP_SPEC=True,
                    PACKED_SCHEDULE=packed,
                    SWAP_AB=True,
                    A_MEMORY_MODE="host_descriptor",
                    B_MEMORY_MODE="host_descriptor",
                ),
                num_warps=8,
                num_stages=2,
                pre_hook=grouped_pre_hook,
            )
            configs.extend(pipeline_autotuning_configs([seed], ("tile_loop", "flattened")))
    return block_fp8_scale_mode_configs(configs)


def int_grouped_configs():
    configs = grouped_dot_configs()

    for config in configs:
        # the small-tile oversubscription was measured on SM10x only; elsewhere one program per SM
        config.kwargs["PROGRAMS_PER_SM"] = (
            persistent_programs_per_sm(config.kwargs["BLOCK_SIZE_M"]) if is_sm10x() else 1
        )
        config.kwargs["SWAP_AB"] = False

    # These narrower tiles fit twice per SM when the initial WS register reservation is capped.
    # Without the cap the vector partition reserves the whole register file, even with no spills.
    if is_sm10x():
        for bn in (64, 128):
            for packed in (False, True):
                for stages in (2, 3):
                    configs.append(
                        triton.Config(
                            dict(
                                BLOCK_SIZE_M=128,
                                BLOCK_SIZE_N=bn,
                                BLOCK_SIZE_K=128,
                                WARP_SPEC=True,
                                A_MEMORY_MODE="host_descriptor",
                                B_MEMORY_MODE="host_descriptor",
                                PACKED_SCHEDULE=packed,
                                PROGRAMS_PER_SM=2,
                                SWAP_AB=False,
                            ),
                            num_warps=4,
                            num_stages=stages,
                            maxnreg=128,
                            pre_hook=grouped_pre_hook,
                        )
                    )
        # A computed MMA lhs can stay in tensor memory instead of staging decoded weights through shared memory.
        for bn in (64, 128):
            for packed in (False, True):
                for stages in (2, 3):
                    configs.append(
                        triton.Config(
                            dict(
                                BLOCK_SIZE_M=128,
                                BLOCK_SIZE_N=bn,
                                BLOCK_SIZE_K=256,
                                WARP_SPEC=True,
                                A_MEMORY_MODE="host_descriptor",
                                B_MEMORY_MODE="host_descriptor",
                                PACKED_SCHEDULE=packed,
                                PROGRAMS_PER_SM=1,
                                SWAP_AB=True,
                            ),
                            num_warps=4,
                            num_stages=stages,
                            pre_hook=grouped_pre_hook,
                        )
                    )
        # Swapped small-token tiles put the weight rows on the MMA M side: Qwen3 AWQ INT4 zp T=64
        # (E128 H2048 I768 top8) 122 -> 104 us at BM16 BN128 3 stages, bit-identical to the unswapped crown.
        # A host-TMA activation also warp-specializes (4 or 8 warps), as in the INT 2D grid.
        for bm in (16, 32):
            for bn in (64, 128):
                for stages in (3, 4):
                    for a_mode, ws, warps in (
                        ("pointer", False, 4),
                        ("host_descriptor", False, 4),
                        ("host_descriptor", True, 4),
                        ("host_descriptor", True, 8),
                    ):
                        configs.extend(
                            triton.Config(
                                dict(
                                    BLOCK_SIZE_M=bm,
                                    BLOCK_SIZE_N=bn,
                                    BLOCK_SIZE_K=128,
                                    WARP_SPEC=ws,
                                    GROUP_SIZE_M=group,
                                    A_MEMORY_MODE=a_mode,
                                    B_MEMORY_MODE="host_descriptor",
                                    PACKED_SCHEDULE=False,
                                    PROGRAMS_PER_SM=persistent_programs_per_sm(bm),
                                    SWAP_AB=True,
                                ),
                                num_warps=warps,
                                num_stages=stages,
                                pre_hook=grouped_pre_hook,
                            )
                            for group in (1, 8)
                        )

    for config in configs:
        config.kwargs["PIPELINE"] = "k_loop"

    # Tile overlap and flattening are separate choices: GLU register pressure can favor preserving the K loop.
    for config in list(configs):
        if config.kwargs["SWAP_AB"] and config.num_stages == 2:
            configs.extend(pipeline_autotuning_configs([config], ("flattened",)))
            if config.kwargs["BLOCK_SIZE_N"] == 64:
                pipelines = ("tile_loop", "flattened") if config.kwargs["PACKED_SCHEDULE"] else ("tile_loop",)
                configs.extend(pipeline_autotuning_configs([config], pipelines, num_warps=8))
            elif config.kwargs["PACKED_SCHEDULE"]:
                # More epilogue warps relieve FP32 register pressure when the down projection adds bias.
                configs.extend(pipeline_autotuning_configs([config], ("flattened",), num_warps=8))

    for config in configs:
        config.kwargs["COMPUTE_MODE"] = "dot"

    scalar = narrow_scalar_autotuning_configs(
        block_ms=(1, 2, 4),
        block_ns=(8, 16, 32),
        WARP_SPEC=False,
        PACKED_SCHEDULE=False,
        SWAP_AB=False,
        PIPELINE="k_loop",
        GROUP_SIZE_M=1,
        A_MEMORY_MODE="pointer",
        B_MEMORY_MODE="pointer",
        PROGRAMS_PER_SM=8,
    )

    for config in scalar:
        config.pre_hook = grouped_pre_hook

    return int_scale_mode_configs(configs) + scalar
