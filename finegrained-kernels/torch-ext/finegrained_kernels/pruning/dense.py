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

"""Tuning grids and config pruners of the 2D GEMMs (``matmul``)."""

from functools import cache

import torch
import triton

from ..compat import (
    clone_config,
    get_accelerator_autotuning_configs,
    get_active_device_type,
    is_nvidia,
    is_sm10x,
    is_sm90,
    is_triton_greater_or_equal,
    NVFP4_SCALE_GROUP_K,
    pipeline_autotuning_configs,
    sm_count,
    split_k_autotuning_configs,
)
from ..descriptors import rebind_bd_descriptors, rebind_mx_descriptors, rebind_tiled_descriptors
from ..mma import MMA_N_ATOM_WIDTH
from .layout import mma_v2_fp8_weight_scratch, mma_v2_output_scratch
from .shared import (
    accumulator_buffers,
    affine_scales_stream,
    config_dim,
    config_filter,
    emulated_mma_v2_weight_smem,
    epilogue_store_scratch,
    FP4_STORAGE,
    fp8_dot_smem,
    k_bytes,
    mbarrier_bytes,
    mma_v2_store_smem,
    mx_affine_smem,
    shared_memory_end,
    sliced_mma_reduction_smem,
    SM10X_SCALED_MMA_MAX_N,
    swizzled_scale_tma,
    tcgen05_accumulator_columns,
    tcgen05_dot,
    tma_operands,
    TMEM_COLUMNS,
    token_row_stages,
    warp_mma_descriptor_smem,
    vectorizable_rows,
    weight_only_grouped_smem,
    weight_rows,
)


def int_2d_warp_spec_pruner():
    """``early_config_prune`` for the integer 2D kernel: ``warp_specialize`` with a host-TMA activation and a pointer
    weight (A descriptor, B pointer) fails ``TritonGPUOptimizePartitionWarps`` (``PassManager::run failed``).
    Charted on B200 / Triton 3.8 over the kernel's own WS neighbourhood (4- and 8-bit, warps {4, 8, 16}, BM {64, 128},
    BK {128, 256, 512}, BN {32, 64, 128}, stages {2, 4}, all four operand-mode pairs): every lowering failure is in
    that pair, at warps 4 and 8 (68 of the 100 cells there that fit shared memory; warps 16 lowers), and none in the
    other pairs. The pair is fenced whole: its cells that do lower never came within 1.6x of a crown in any recorded
    tune (decode 5-10x off), so the exact boundary (tile bytes, width, warps) buys nothing. CUDA-only."""

    def ok(c, args):
        mixed = (
            c.kwargs.get("A_MEMORY_MODE", "pointer") != "pointer"
            and c.kwargs.get("B_MEMORY_MODE", "pointer") == "pointer"
        )
        return not (c.kwargs.get("WARP_SPEC") and mixed)

    return config_filter(ok, when=lambda args: get_active_device_type() == "cuda")


# ``GROUP_SIZE_M`` depths the dense tiles are tuned over: ``None`` is ``swizzle_offsets``'s 512KB rule. A fixed rule
# cannot follow the shape (fresh 100-trial tunes, B200, bf16 M=8192: N=8192 K=29568 crowns 16 at 1.07x the rule,
# N=16384 K=16384 crowns 16/32 at 1.04-1.08x), and depths below 16 never won a dense prefill shape.
DENSE_GROUP_SIZES_M = (None, 16, 32, 64)

SPLIT_K_VALUES = (2, 4, 8)

BLOCK_FP8_SPLIT_K_MAX_BLOCK_M = 64

# the widest split-K N tile: the split-K partials buffers are sized for the tile grid at this width
SPLIT_K_MAX_BLOCK_N = 64


def pipeline_seeds(configs):
    """The unswapped warp-specialized host-TMA prefill tiles (BM >= 64) the output-tile pipelines expand."""
    return [
        c
        for c in configs
        if c.kwargs.get("WARP_SPEC")
        and c.kwargs.get("BLOCK_SIZE_M", 0) >= 64
        and not c.kwargs.get("SWAP_AB")
        and c.kwargs.get("A_MEMORY_MODE") == c.kwargs.get("B_MEMORY_MODE") == "host_descriptor"
    ]


def block_dynamic_2d_configs():
    """The k_loop grid, plus its warp-specialized host-TMA prefill tiles over the output-tile
    pipelines (persistent, WS across tiles: one tile's epilogue overlaps the next tile's MMA)."""
    configs = get_accelerator_autotuning_configs(
        group_sizes_m=DENSE_GROUP_SIZES_M,
        warp_spec=True,
        tune_block_m=True,
        tune_block_n=True,
        a_memory_modes=("descriptor", "pointer"),
        b_memory_modes=("descriptor", "pointer"),
        pre_hook=rebind_bd_descriptors,
    )
    for c in configs:
        c.kwargs["SPLIT_K"] = 1
    # decode and small-batch tiles split along K: a narrow N leaves most SMs idle on a deep K (DeepSeek-V3 kv_a,
    # N=576, runs 9 programs), and under one program per SM a single program streams too little of the weight to
    # saturate HBM (the partials buffer is sized for the widest split tile)
    decode = [
        c
        for c in configs
        if c.kwargs["BLOCK_SIZE_M"] <= BLOCK_FP8_SPLIT_K_MAX_BLOCK_M
        and not c.kwargs["WARP_SPEC"]
        and c.kwargs["BLOCK_SIZE_N"] <= SPLIT_K_MAX_BLOCK_N
    ]
    return (
        configs
        + pipeline_autotuning_configs(pipeline_seeds(configs), ("tile_loop", "flattened"))
        + split_k_autotuning_configs(SPLIT_K_VALUES, decode)
    )


def tensor_2d_configs():
    """The k_loop grid, plus its warp-specialized host-TMA prefill tiles over the output-tile pipelines (persistent,
    WS across tiles: one tile's epilogue overlaps the next tile's MMA), as in the block-dynamic 2D grid."""
    configs = get_accelerator_autotuning_configs(
        group_sizes_m=DENSE_GROUP_SIZES_M,
        tune_block_nk=True,
        warp_spec=True,
        tune_block_m=True,
        swap_ab=True,
        a_memory_modes=("descriptor", "pointer"),
        b_memory_modes=("descriptor", "pointer"),
        pre_hook=rebind_tiled_descriptors,
    )
    for c in configs:
        c.kwargs["PIPELINE"] = "k_loop"
    return configs + pipeline_autotuning_configs(pipeline_seeds(configs), ("tile_loop", "flattened"))


def mx_matmul_configs():
    """The MX 2D tuning grid, plus split-K decode tiles and persistent native scaled-MMA prefill tiles."""
    configs = get_accelerator_autotuning_configs(
        group_sizes_m=DENSE_GROUP_SIZES_M,
        mx=True,
        tune_block_nk=True,
        compute_modes=("dot_scaled", "dot", "scalar"),
        tune_block_m=True,
        swap_ab=True,
        # host-TMA on both operands, tuner-picked vs pointers (measured +14-17pp: mxfp8
        # 54->71%, W4A8 50->67% via mixed A=ptr/B=desc, W4A4 +14%). Mixed A/B modes KEPT
        # (unlike dense bd): A=pointer + B=descriptor wins the mid-M band.
        a_memory_modes=("descriptor", "pointer"),
        b_memory_modes=("descriptor", "pointer"),
        pre_hook=rebind_mx_descriptors,
        # WS tuner axis: dot_scaled + WS + TMA compiles + wins at prefill (1918 -> ~1995 @M=4k);
        # warp_spec_compile_guard_pruner keeps it to num_warps%4==0, BM>=64.
        warp_spec=True,
    )
    for c in configs:
        c.kwargs["SPLIT_K"] = 1
        c.kwargs["PERSISTENT"] = False
    native = [
        c
        for c in configs
        if c.kwargs["COMPUTE_MODE"] == "dot_scaled"
        and c.kwargs["BLOCK_SIZE_M"] == 128
        and c.kwargs["BLOCK_SIZE_N"] >= 128
        and c.kwargs["A_MEMORY_MODE"] == c.kwargs["B_MEMORY_MODE"] == "host_descriptor"
        and not c.kwargs["SWAP_AB"]
        and c.kwargs["WARP_SPEC"]
        and c.num_warps in (4, 8)
    ]
    persistent = [clone_config(c, PERSISTENT=True) for c in native]
    # the persistent tiles also warp-specialize the tile loop (one tile's epilogue overlaps the next tile's MMA)
    persistent += pipeline_autotuning_configs(persistent, ("tile_loop", "flattened"))
    # the single-token scalar reduce, split along K: its BM=1 GEVM leaves most SMs idle on a deep K
    scalar = [
        c
        for c in configs
        if c.kwargs["COMPUTE_MODE"] == "scalar"
        and c.kwargs["BLOCK_SIZE_M"] == 1
        and c.kwargs["A_MEMORY_MODE"] == c.kwargs["B_MEMORY_MODE"] == "pointer"
        and not c.kwargs["SWAP_AB"]
        and not c.kwargs["WARP_SPEC"]
        and c.kwargs["BLOCK_SIZE_N"] in (32, 64)
        and c.kwargs["BLOCK_SIZE_K"] in (256, 512)
        and c.num_warps in (2, 4, 8)
        and c.num_stages in (2, 3, 5)
    ]
    return configs + split_k_autotuning_configs(SPLIT_K_VALUES, native + scalar) + persistent


def nvfp4_requant_warps_pruner():
    """``early_config_prune`` for a Triton 3.6 miscompile in the 2D MX kernel's fused NVFP4 requant of the gate|up GLU:
    every 4-warp config returns WRONG values (B200, N=256 K=512, BM=BN=128 ``dot_scaled``: 32/32 wrong, mean error
    0.68-0.97), every 8-warp one is correct, and all are correct on 3.7.1 and 3.9. MXFP4 / MXFP8 requant are not
    affected. Applies below Triton 3.7 only."""

    def ok(c, args):
        return c.num_warps != 4

    return config_filter(
        ok,
        when=lambda args: args.get("GATE")
        and args.get("OUTPUT_FORMAT") == "nvfp4"
        and not is_triton_greater_or_equal("3.7"),
    )


def fp4_act_gate_warp_spec_pruner():
    """Filter dense W4A4 configurations whose decode partitions cannot lower."""

    def ok(c, args):
        if not c.kwargs.get("WARP_SPEC") or c.kwargs.get("COMPUTE_MODE") != "dot_scaled":
            return True
        bm = config_dim(c, args, "BLOCK_SIZE_M")
        warps = c.num_warps
        tma_a, tma_b = tma_operands(c)
        if args.get("GATE"):
            # B200, Triton 3.8/3.9: 25 gate|up relayout failures and no drops among 75 compiling configs.
            return bm >= 128 or warps >= 16 or not (tma_a or tma_b and warps == 8)
        inline_fp4 = args["ACTIVATION_FORMAT"] == "mxfp4" and args["A"].element_size() == 2
        if not (is_sm10x() and inline_fp4 and tma_a and tma_b and bm == 64 and warps in (4, 8)):
            return True
        # B200 inline W4A4 on Triton 3.8/3.9: all 32/33 relayout failures fell below this bound.
        return c.kwargs["BLOCK_SIZE_N"] * c.kwargs["BLOCK_SIZE_K"] >= 4096 * warps

    return config_filter(ok, when=_fp4_activations)


def _fp4_activations(args) -> bool:
    """Whether the MX kernel's A reaches the K loop as packed FP4: pre-quantized (int8/uint8 storage) or a raw bf16
    tile the loop quantizes to MXFP4/NVFP4. CUDA only."""
    fp4 = args["A"].dtype in FP4_STORAGE or args.get("ACTIVATION_FORMAT") in ("mxfp4", "nvfp4")
    return fp4 and get_active_device_type() == "cuda"


def fp4_activation_unpack_pruner():
    """``early_config_prune`` dropping the 2D MX kernel's ``dot_scaled`` configs whose packed-FP4 A tile leaves a
    thread under 2 bytes: ``Fp4ToFpOp``'s lowering unpacks 4 values (2 bytes) at a time and asserts
    ``xVals.size() % 4 == 0`` (``RuntimeError: PassManager::run failed``), which a ``BM x BK/2``-byte tile over
    ``32 x num_warps`` threads at one byte each cannot meet (TTGIR: ``ttg.fp4_to_fp`` on ``tensor<16x32xi8>`` with
    ``sizePerThread [1, 1]`` over 16 warps). MXFP4 W4A4 gate|up (N=K=320, B200, Triton 3.9): its 20 failures are
    exactly BM16 BK64 at 16 warps, and none of the 355 compiling configs is dropped."""

    def ok(c, args):
        if c.kwargs.get("COMPUTE_MODE") != "dot_scaled":
            return True
        return config_dim(c, args, "BLOCK_SIZE_M") * c.kwargs["BLOCK_SIZE_K"] // 2 >= 2 * 32 * c.num_warps

    return config_filter(ok, when=_fp4_activations)


def block_dynamic_2d_warp_spec_pruner():
    """``early_config_prune`` for the block-dynamic 2D kernel's two WARP_SPEC compile-fail
    laws (Triton 3.7.1 PassManager, TritonGPUPipeline; charted 2026-08-13 at the
    DeepSeek-V4-Flash ue8m0 checkpoint shapes, forced-config matrices):
      - WS + num_warps=16 fails at EVERY tile/scale-dtype (w8 compiles everywhere). The mx
        2D kernel WS-compiles w16 fine; the bd GROUPED kernel does NOT on its pointer arm
        (same law, see block_dynamic_grouped_matmul_pruner) — so this tracks the loop's
        structure and memory mode, not a global WS law.
      - the implicit ``dot_scaled`` arm (``USE_DOT_SCALED``: UE8M0/uint8 ``As`` on a
        native-M tile — (BN if SWAP_AB else BM) >= 128) + WS fails at every warps/stages/
        memory-mode cell; BM=64 and non-WS all compile. fp32-scale launches never emit the
        scaled MMA and keep the (w<=8) WS grid. On Triton 3.8 these compile (124/180, bitwise) but
        never win: best 555 us vs the 518 us non-WS crown (DeepSeek-V4 attn, M=8192, B200), so the
        fence stays as TPE hygiene.
    The output-tile pipeline (``PIPELINE`` != k_loop) is fp32-scale only: with UE8M0 scales it never wins (DeepSeek-V4
    attn M=8192, B200: best forced pipeline 637 us vs the 510 us k_loop crown; tuned A/B 1.00-1.02x), while fp32
    scales gain 0.82-0.95x (DeepSeek-V3 attn, M=512-8192, bitwise).
    Mostly 2D-only: the grouped bd loop WS-compiles from its descriptor arm and its own
    race guard REQUIRES WS at BM >= 64, but it shares the dot_scaled+WS failure on the
    POINTER arm (see block_dynamic_grouped_matmul_pruner). Compile soundness is
    per-loop-structure AND per-memory-mode — chart both before reusing a law."""

    def ok(c, args):
        if not c.kwargs.get("WARP_SPEC"):
            return True
        if c.num_warps > 8:
            return False
        if getattr(args.get("As"), "dtype", None) == torch.uint8:
            if c.kwargs.get("PIPELINE", "k_loop") != "k_loop":
                return False
            native_m = "BLOCK_SIZE_N" if c.kwargs.get("SWAP_AB") else "BLOCK_SIZE_M"
            return config_dim(c, args, native_m) < 128
        return True

    return config_filter(ok, when=lambda args: is_sm10x())


def block_dynamic_mma_width_pruner():
    """``early_config_prune`` for the block-dynamic kernels' implicit ``dot_scaled`` arm
    (UE8M0 scales on a native-M tile — ``USE_DOT_SCALED`` in the kernel): the sm_10x
    width cap ``mx_config_pruner``'s trap gate applies to the MX kernels, which the bd
    family never got. Under GATE the stacked gate|up dot is ``2 * BLOCK_SIZE_N`` wide, so
    a BN=256 GATE config emits a width-512 scaled MMA — Triton miscompiles those into a
    sticky illegal-address device trap the tuner trips mid-tune. Scoped to launches whose
    ``As`` is UE8M0 (uint8) on sm_10x; fp32-scale launches never emit the scaled MMA.
    Configs below the native-M tile keep the plain ``tl.dot`` + software rescale and pass
    untouched; the swapped N side is the token tile (within the cap on every grid)."""

    def ok(c, args):
        native_m = "BLOCK_SIZE_N" if c.kwargs.get("SWAP_AB") else "BLOCK_SIZE_M"
        if config_dim(c, args, native_m) < 128 or c.kwargs.get("SWAP_AB"):
            return True
        width = weight_rows(args, config_dim(c, args, "BLOCK_SIZE_N"))
        return width <= SM10X_SCALED_MMA_MAX_N

    def raise_all_too_wide(configs, args):
        raise ValueError(
            "every autotune config emits a scaled MMA wider than "
            f"{SM10X_SCALED_MMA_MAX_N} (GATE={bool(args.get('GATE'))}) — sm_10x "
            "miscompiles those into a sticky device trap; extend the grid below the cap."
        )

    return config_filter(
        ok,
        when=lambda args: is_sm10x() and getattr(args.get("As"), "dtype", None) == torch.uint8,
        on_empty=raise_all_too_wide,
    )


def native_mma_m_pruner():
    """Keep native tcgen05 M tiles for plain FP8 on sm_10x. Narrow unswapped
    tiles lower to warp MMA and lose warm-cache performance; swapped decode tiles
    use the weight-row dimension as MMA M and remain eligible."""

    def ok(c, args):
        return bool(c.kwargs.get("SWAP_AB")) or config_dim(c, args, "BLOCK_SIZE_M") >= 64

    return config_filter(ok, when=lambda args: is_sm10x())


def swap_decode_scope_pruner(max_m: int = 16):
    """``early_config_prune`` scoping a 2D plain-dot kernel's ``SWAP_AB`` rows (the weight's output
    rows in the MMA M dim, the token tile padded to the N=16 atom) to decode M, where they run
    one program row per token, and to a pointer-mode activation (an A-side descriptor under
    ``SWAP_AB`` traps on Triton 3.8, see ``mx_2d_swap_scope_pruner``). Unswapped rows pass."""

    def ok(c, args):
        if not c.kwargs.get("SWAP_AB"):
            return True
        return args["M"] <= max_m and c.kwargs.get("A_MEMORY_MODE", "pointer") == "pointer"

    return config_filter(ok)


def mx_2d_swap_scope_pruner(max_m: int = 16):
    """``early_config_prune`` scoping the 2D mx kernel's ``SWAP_AB`` rows to the ONE regime
    they exist for: E4M3-scale (NVFP4) single-token decode. NVFP4 has no other native M=1
    arm — ``dot_scaled`` has no sub-M=128 form for E4M3 scales (PassManager) and scalar is
    E2M1-unpack-bound (measured 60-142µs vs swap's 22-50µs on the GLM attn shape,
    2026-08-05). Everywhere else swap is a proven loser (an 18-cell forced-swap sweep:
    UE8M0 formats' scalar/dot arms win, M3 attn swap −38%), so its rows are dropped:
    UE8M0-scale launches, M above the decode band, and any non-BM=1 row (the mx swap
    compute flattens the token tile — BM=1 is structural, enforced by a static_assert).

    Also drops UNSWAPPED ``scalar``: the arm exists only in its swapped form here, so those
    configs cannot build an accumulator and fail to compile."""

    def ok(c, args):
        swap = bool(c.kwargs.get("SWAP_AB"))
        # Under GATE, scalar exists only as the swapped arm: unswapped it has no accumulator
        # shape (``acc_init`` is handed "dot" when not swapped) and every such config dies in
        # CompilationError (3 dead compiles per gated mxfp4 tune). NOT true ungated — unswapped
        # scalar is a legitimate (and sometimes winning) W4A4 arm there, and fencing it globally
        # crowned a wrong config at N=320.
        if c.kwargs.get("COMPUTE_MODE") == "scalar" and not swap and args.get("GATE"):
            return False
        if not swap:
            return True
        return (
            config_dim(c, args, "BLOCK_SIZE_M") == 1
            and getattr(args.get("Bs"), "dtype", None) == torch.float8_e4m3fn
            and args["M"] <= max_m
            # An A-side TMA descriptor under SWAP_AB traps the device on Triton 3.8 — a sticky
            # misaligned address, after which every later launch reports it wherever it came
            # from. Observed on B200 in a GLM-5.2-NVFP4 forward (16 tokens; clean at 4) at
            # dot_scaled, BM=1, BN ∈ {128, 256}, BK ∈ {64, 128}: the tile WIDTH is not the
            # variable (BN=128 traps too), the A descriptor is. Narrowed by probe — fencing the
            # B side as well was NOT needed, so the weight descriptor stays available to the
            # crown, and pointer-mode A keeps the decode arm this pruner exists for.
            and c.kwargs.get("A_MEMORY_MODE", "pointer") == "pointer"
            # Triton 3.9's ptxas-blackwell aborts (C7907 internal compiler error) on the 2-warp swapped dot_scaled tile
            # at BK >= 256 up to BN x BK = 128 x 512: 42 of 46 such configs at M=1, B200, NVFP4 5120x5120 and
            # SVDQuant 5376x21504; every 4-warp config and 2-warp BN=256 x BK=512 compile.
            and not (
                is_triton_greater_or_equal("3.9")
                and c.kwargs.get("COMPUTE_MODE") == "dot_scaled"
                and c.num_warps == 2
                and c.kwargs["BLOCK_SIZE_K"] >= 256
                and c.kwargs["BLOCK_SIZE_N"] * c.kwargs["BLOCK_SIZE_K"] <= 128 * 512
            )
        )

    return config_filter(ok)


def mx_2d_dot_scope_pruner():
    """``early_config_prune`` scoping the MX 2D kernel's unswapped ``dot_scaled`` tiles on sm_10x to the arms that win,
    so the trial budget reaches the crown (the dropped arms were over half the grid, and the up batch crowned an
    18.3 us tile where the exhaustive best is 16.4 us). B200 exhaustive tunes of SVDQuant up N=21504 K=5376 at M=64 /
    1024 / 8192, down N=5376 K=21504 at M=64 and NVFP4 N=18432 K=6144 at M=64 / 1024, best of each arm against the
    overall best:

    - 4 or 8 warps: 2 warps run 6.0-93.8x off, 16 warps 2.1-31.1x;
    - TMA descriptors for A and B where the launch built them: a pointer operand runs 6.5-49% off on every shape. A
      launch without a descriptor (off-grid inline-quant rows, a transposed weight) keeps the pointer arm."""

    def ok(c, args):
        if c.kwargs.get("COMPUTE_MODE") != "dot_scaled" or c.kwargs.get("SWAP_AB"):
            return True
        pointer_a = c.kwargs.get("A_MEMORY_MODE") == "pointer" and args.get("ADescriptor") is not None
        pointer_b = c.kwargs.get("B_MEMORY_MODE") == "pointer" and args.get("BDescriptor") is not None
        return c.num_warps in (4, 8) and not pointer_a and not pointer_b

    return config_filter(ok, when=lambda args: is_sm10x())


def scalar_max_m_pruner(m_arg: str, max_m: int = 64):
    """``early_config_prune`` dropping ``scalar`` configs when the launch's row count
    (``m_arg``) exceeds ``max_m``: scalar is a BM=1 GEVM — sensible for decode-sized M,
    hopeless at prefill, and hopeless-but-benched configs poison the TPE's per-dimension
    densities (measured: with scalar in the M=8192 grid the 2D MX attn prefill tune
    landed 0.48x vs hub; without it, 2.06x)."""

    def ok(c, args):
        return c.kwargs.get("COMPUTE_MODE") != "scalar"

    return config_filter(ok, when=lambda args: args[m_arg] > max_m)


def block_m_cap_pruner(m_arg: str, min_bm: int = 16):
    """``early_config_prune`` dropping configs whose ``BLOCK_SIZE_M`` exceeds the launch's row count rounded up to a
    power of two (floor ``min_bm``, the MMA atom): a dense GEMM with M below the tile has one M tile either way, so
    the extra rows only pad the MMA and shrink the grid, and benching them dilutes a decode tune (int4 2D, B200:
    the 4096x12288 M=16 tune crowned 28.2us against the 25.2us its BM=16 basin holds). Non-empty: ``min_bm`` stays."""

    def ok(c, args):
        bm = c.kwargs.get("BLOCK_SIZE_M")
        return bm is None or bm <= max(min_bm, triton.next_power_of_2(args[m_arg]))

    return config_filter(ok)


def scalar_block_m_pruner(m_arg: str):
    """``early_config_prune`` keeping only the ``scalar`` configs whose ``BLOCK_SIZE_M`` is the launch's row count
    rounded up to a power of two: the reduce dequantizes each weight word once for its BM rows, so a smaller BM
    re-dequantizes per program and a larger one reduces padding rows (int4 2D, B200, 4096x4096: M=2 BM 1/2/4 =
    9.0/7.7/10.2us, M=4 14.2/11.2/9.9us), and the TPE missed the matched tile at the default budget. Non-empty:
    the dot configs stay."""

    def ok(c, args):
        return c.kwargs.get("COMPUTE_MODE") != "scalar" or c.kwargs["BLOCK_SIZE_M"] == triton.next_power_of_2(
            args[m_arg]
        )

    return config_filter(ok)


def mx_auxiliary_pruner():
    """``early_config_prune`` for the MX 2D kernel's auxiliary schedules (sm_10x, no GATE):

    - split (``SPLIT_K``; the launch allocates the partials for M=1): M=1 with >= 2 K tiles a split. Plain launches
      split only the scalar BM=1 reduce, and only while its unsplit grid leaves SMs idle; the native split tile pads
      the token to 128 MMA rows and never crowns (B200 graph, NVFP4 5120x5120: scalar 11.3us, scalar split 10.2us,
      native split 26.2us), and at wide N the split crowds the swapped arm out (GLM-5.2 attn N18432 K6144: swap
      14.5us, scalar split 23.5us). SVDQuant (``LORA_RANK > 0``) keeps the native split (down: 27.4us vs FlashInfer
      33.1us).
    - persistent (``PERSISTENT``): SVDQuant prefill (M >= 128) only. Warp specialization stays on the K loop
      (``PIPELINE="k_loop"``): Triton 3.9's partition verifier rejects a warp-specialized persistent tile loop
      (``flattened``: PassManager::run failed). SVDQuant up r32 N=21504 K=5376 M=8192, B200: 500 -> 455us."""

    def ok(c, args):
        split = c.kwargs.get("SPLIT_K", 1)
        persistent = c.kwargs.get("PERSISTENT", False)
        if split == 1 and not persistent:
            return True
        if not is_sm10x() or args["GATE"]:
            return False
        lora = args.get("LORA_RANK", 0) > 0
        if persistent:
            # a warp-specialized persistent tile loop (flattened or tile_loop) fails Triton 3.9's partition verifier:
            # "'scf.if' op partition ids in attr ttg.partition does not contain partition ids of all child ops"
            ws_tile_loop = c.kwargs.get("WARP_SPEC") and c.kwargs.get("PIPELINE", "k_loop") != "k_loop"
            return lora and args["M"] >= 128 and not ws_tile_loop
        if c.kwargs["COMPUTE_MODE"] != "scalar" and not lora:
            return False
        return (
            args["M"] == 1
            and args["K"] // c.kwargs["BLOCK_SIZE_K"] >= 2 * split
            and (lora or triton.cdiv(args["N"], c.kwargs["BLOCK_SIZE_N"]) < sm_count(args["A"].device.index))
        )

    return config_filter(ok)


def matched_memory_modes_pruner():
    """Drop configs that mix pointer and descriptor operand loads — for a DENSE 2D GEMM
    only (contiguous A, whole M in one tile). Measured across M=1..8192 on the block-scale
    2D matmul: mixed only ever TIES the matched combos (<1us at small M) and loses at large
    M, so pruning it costs no win and halves the descriptor search. Do NOT use this on the
    GROUPED kernels: there M is distributed across experts (S/E small), A is token-GATHERED,
    and A=pointer + B=descriptor (mixed) is the dominant winner — those keep both axes free.
    Non-empty (the matched configs remain)."""

    def ok(c, args):
        a_ptr = c.kwargs.get("A_MEMORY_MODE", "pointer") == "pointer"
        b_ptr = c.kwargs.get("B_MEMORY_MODE", "pointer") == "pointer"
        return a_ptr == b_ptr

    return config_filter(ok)


def descriptor_needs_prequant_pruner():
    """Keep only pointer-mode configs when ``A`` is raw (bf16/fp16 — the ``maybe_act_quant``
    M<threshold inline-quant arm). A descriptor operand load needs a pre-quantized fp8 ``A``: the
    inline arm reads ``a_ptrs``, which ``operand_tile_ptrs`` leaves a dead placeholder under a
    descriptor mode, so a descriptor config there would compute garbage yet bench fast (a broken
    config the tuner would crown). Gated on ``A``'s dtype so the offline (fp8) path keeps both
    memory axes; a no-op for callers that always pre-quantize (``A`` already fp8)."""

    def ok(c, args):
        return (
            c.kwargs.get("A_MEMORY_MODE", "pointer") == "pointer"
            and c.kwargs.get("B_MEMORY_MODE", "pointer") == "pointer"
        )

    return config_filter(ok, when=lambda args: args["A"].dtype not in (torch.float8_e4m3fn, torch.int8, torch.uint8))


def persistent_tmem_pruner():
    """``early_config_prune`` for the persistent output-tile pipelines (``PIPELINE`` ``"tile_loop"`` / ``"flattened"``)
    on sm_10x: they double-buffer the accumulator in tensor memory so the epilogue overlaps the next tile, two sets of
    ``BLOCK_SIZE_N`` fp32 columns (``2 * BLOCK_SIZE_N`` under GATE) against ``TMEM_COLUMNS``. Above that the compile
    fails cleanly
    (``OutOfResources: tensor memory, Required: 1024``, the dense block-dynamic GATE BM128 BN256 warp-specialized
    tile loop) in every tune that samples it; this drops them before the compile."""

    def ok(c, args):
        if c.kwargs.get("PIPELINE", "k_loop") == "k_loop":
            return True
        return 2 * weight_rows(args, config_dim(c, args, "BLOCK_SIZE_N")) <= TMEM_COLUMNS

    return config_filter(ok, when=lambda args: is_sm10x())


def _tensor_2d_streams_weight(args):
    # Triton specializes pointer alignment at 16 B. A single unaligned row in
    # either contiguous orientation prevents the asynchronous weight ring.
    b = args["B"]
    return b.data_ptr() % 16 == 0 and max(b.stride()) % 16 == 0


def _tensor_2d_streams_activation(args):
    return args["A"].data_ptr() % 16 == 0 and args["stride_a_m"] % 16 == 0


def full_precision_2d_smem(c, args) -> int | None:
    """Shared operand staging, MMA barriers, and layout exchanges of the plain dense dot."""
    if not (is_nvidia() and is_triton_greater_or_equal("3.8")):
        return None
    major, minor = torch.cuda.get_device_capability()
    if major not in (8, 9, 10, 12):
        return None

    k = c.kwargs
    bm, bn, bk = (k[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    rows = weight_rows(args, bn)
    swap, ws = k["SWAP_AB"], k["WARP_SPEC"]
    stages, warps = c.num_stages, c.num_warps
    slices = k.get("K_SLICES", 1)
    tma, _ = tma_operands(c)
    a_tile, b_tile = bm * bk * args["A"].element_size(), rows * bk * args["B"].element_size()
    tc = slices == 1 and (not swap or bm >= 8) and tcgen05_dot(rows if swap else bm, warps)
    sets = stages if tc else stages - 1

    a_aligned = _tensor_2d_streams_activation(args) or (args["M"] == 1 and args["A"].data_ptr() % 16 == 0)
    b_aligned = _tensor_2d_streams_weight(args)
    transposed = args["B"].stride(-1) != 1

    if major != 10:
        if slices > 1:
            if not (a_aligned and b_aligned) or tma and major == 8:
                return None
            # Both inputs stay live during the dot. The reduction can reuse the
            # buffers once the loop completes.
            # A transposed weight uses one full tile split into the K slices.
            loop = sets * a_tile + (b_tile if transposed else sets * b_tile)
            if tma:
                loop = shared_memory_end(loop, (8 * sets,) * 2)
            reduction = sliced_mma_reduction_smem(bm, rows, slices, warps)
            return max(loop, reduction)
        if tma and ws and major == 12:
            return warp_mma_descriptor_smem(stages, a_tile + b_tile)
        if ws and not (tma or swap) and major in (8, 12):
            # These pointer loops lower to a single warp-MMA loop. A
            # synchronous schedule can replace the prefetch rings.
            gated = args.get("GATE")
            synchronous = (
                a_aligned and b_aligned if major == 12 else warps == 4 and not gated
            )
            depth = 1 if synchronous else sets
            loop = (depth if a_aligned else 1) * a_tile + (depth if b_aligned else 1) * b_tile
            cols = rows if gated and args.get("ACT_FN") is None else bn
            store = mma_v2_store_smem(bm, rows, cols, warps, args["C"].element_size())
            if args.get("PreAct") is not None:
                store = max(store, mma_v2_store_smem(bm, rows, rows, warps, args["PreAct"].element_size()))
            return max(loop, store)
        # H100, Triton 3.8/3.9: these warp counts matched the ordinary ring allocation in 164 probes.
        hopper_wide = major == 9 and warps >= 8
        if ws and not (hopper_wide or major == 8 and tma and not swap):
            return None
        wgmma = major == 9 and (rows if swap else bm) >= 64 and warps >= 4 and (not swap or bm >= 8)
        sets = stages if wgmma else stages - 1
        if tma:
            if major == 8:
                if swap:
                    return b_tile
                return a_tile + emulated_mma_v2_weight_smem(
                    bm, rows, bk, warps, b_tile, ampere=minor < 9,
                    contiguous_order=not k.get("GROUP_SIZE_M"),
                )
            return shared_memory_end(sets * (a_tile + b_tile), (8 * sets,) * (2 if swap and not wgmma else 1))

        b_live = (sets if b_aligned else 1) * b_tile
        if not swap or wgmma:
            return b_live + (sets if a_aligned else 1) * a_tile
        if a_aligned and not (ws and hopper_wide and a_tile < 128 * warps):
            return b_live + sets * a_tile
        if major == 9:
            # A synchronous activation in the swapped MMA v2 dot converts one warp-distributed panel.
            return b_live + min(a_tile, max(512 * warps, 64 * bm))
        return None

    if tma:
        if ws and (tc or swap or bm >= 16):
            # The specialized loop captures both rings and their descriptors.
            if not tc:
                return warp_mma_descriptor_smem(stages, a_tile + b_tile)
            captures = 140 if swap else 124
            barriers = (8 * stages,) * 2 + (8, 8)
            return shared_memory_end(stages * (a_tile + b_tile) + captures, barriers) + 4
        # Synchronous MMAs can share readiness unless the operand layout or loop
        # partition schedules the transfers independently.
        ready = (8 * sets,) * (2 if not tc and (swap or slices > 1 or ws) else 1)
        return shared_memory_end(sets * (a_tile + b_tile), ready + ((16,) if tc else ()))

    stream_a = a_aligned and (bm >= 16 or token_row_stages(a_tile, warps, stages) > 0)
    stream_b = b_aligned
    sets = stages - 1
    gated = args.get("GATE")
    if slices > 1:
        # A transposed weight can stream one tile that contains both K slices.
        # The narrower slice layout can reuse half of that staging area.
        if transposed and stream_b:
            b_ring = b_tile * (min(2, slices) if bk // slices >= 128 else slices) // slices
        else:
            b_ring = sets * b_tile if stream_b else 0
        a_ring = sets * a_tile if stream_a else 0
        exchange = 16 * min(bk, 128)
        raw_store = 4 * bm * rows if gated and args.get("ACT_FN") is None else 0
        return max(
            a_ring + b_ring,
            a_ring + exchange if not stream_b else 0,
            b_ring + exchange if not stream_a and not transposed else 0,
            exchange if not stream_a else 0,
            raw_store,
        )

    if tc:
        if not swap:
            return a_tile * (stages if stream_a else 2) + b_tile * (stages if stream_b else 2) + 16
        both_live = stream_a and stream_b and not ws
        depth = stages if both_live else sets
        # The transposed gate load matches the tensor-memory layout when each
        # warp holds 32 weight rows. PromoteLHSToTMem removes its shared tile.
        promote_weight = gated and transposed and rows == 32 * warps
        weight_sets = depth if stream_b else int(not promote_weight)
        return a_tile * (depth if stream_a else 1) + b_tile * weight_sets + (16 if both_live else 8)
    if not swap:
        if ws and stream_a and stream_b and bm >= 16 and warps >= 4:
            return a_tile + b_tile
        return a_tile * (sets if stream_a else 1) + b_tile * (sets if stream_b else 1)

    # The swapped warp MMA can reuse the operand stage in its output exchange.
    store_cols = 32 if warps < 16 else 128 if gated else 64
    scratch = (4 if gated else args["C"].element_size()) * min(bm, 64) * min(rows, store_cols)
    if warps == 16 and gated and args.get("ACT_FN") is None and args["stride_c_m"] % 16:
        scratch = bm * min(rows, store_cols) * args["C"].element_size()
    if ws and stream_a and stream_b:
        return max(b_tile, scratch)
    exchange_warps = min(warps, 4) if bm == 1 else warps
    a_bytes = 0
    if stream_a:
        a_bytes = sets * a_tile
    elif ws and not stream_b:
        return max(a_tile, b_tile, scratch)
    elif stream_b and a_tile >= 2 * 32 * exchange_warps:
        if a_aligned:
            a_bytes = a_tile
        elif ws and warps == 16:
            # B200 uses the same 128-by-256 exchange for the wider K tile.
            a_bytes = min(a_tile, 128 * 256 * args["A"].element_size())
        elif ws:
            full_exchange = bm >= 128 and (bk == 64 or not is_triton_greater_or_equal("3.9"))
            a_bytes = a_tile if full_exchange else min(a_tile, 2048 * warps)
        else:
            exchange_rows = 16 if rows <= 64 or bm >= 128 else 8
            a_bytes = 2 * min(bm, exchange_rows) * min(bk, 64)
    return max(a_bytes + b_tile * (sets if stream_b else 1), scratch)


def tensor_2d_warp_spec_pruner():
    """Triton 3.7.1 rejects pointer WS with an aligned swapped or unaligned unswapped weight load."""

    def ok(c, args):
        k = c.kwargs
        if _tensor_2d_cuda_arch() == 120:
            return (
                not k.get("WARP_SPEC") or k["B_MEMORY_MODE"] != "pointer"
                or bool(k["SWAP_AB"]) != _tensor_2d_streams_weight(args)
            )
        return (
            not k.get("WARP_SPEC") or c.num_warps != 16
            or k["B_MEMORY_MODE"] != "pointer" or bool(k["SWAP_AB"]) != _tensor_2d_streams_weight(args)
        )

    # Triton 3.7.1: all eight sampled SM120 pointer cases in this regime failed during lowering.
    return config_filter(
        ok, when=lambda args: (is_sm10x() or _tensor_2d_cuda_arch() == 120) and not is_triton_greater_or_equal("3.8")
    )


def _tensor_2d_pointer_handoff(c, tile_rows, bk):
    """Before Triton 3.8, the specialized pointer loop partitions the MMA and staging work."""
    if c.kwargs.get("WARP_SPEC") and not is_triton_greater_or_equal("3.8"):
        worker_warps = 8 if c.num_warps == 8 and tile_rows * bk >= 8192 else 4
        return (16, 8, 8), worker_warps
    return (16,), 0


def _tensor_2d_swap_allocation(c, args, rows, bk):
    """The swapped dot stages a padded token and pipelines the weight tile."""
    warps, stages = c.num_warps, c.num_stages
    tcgen = tcgen05_dot(rows, warps)
    token_stages = token_row_stages(bk, warps, stages) if _tensor_2d_streams_activation(args) else 0
    wide_k = bk > warps * MMA_N_ATOM_WIDTH
    # Triton 3.9's warp MMA promotes the wide-K padded operand to FP16.
    has_new_layout = is_triton_greater_or_equal("3.9")
    padded_token = MMA_N_ATOM_WIDTH * bk * (2 if has_new_layout and wide_k and not tcgen else 1)
    weight_tile = rows * bk
    stream_weight = _tensor_2d_streams_weight(args)
    if has_new_layout and not tcgen and c.kwargs["WARP_SPEC"] and token_stages and stream_weight:
        # The loop with the FP16 conversion is left unpipelined. Its two tiles reuse the same allocation.
        rings = (padded_token, weight_tile)
        return rings, (), max(rings)
    if stream_weight:
        weight_stages = stages if tcgen else stages - 1
        weights = (weight_stages * weight_tile,)
    else:
        # An SSA weight tile is staged once per live MMA operand, overlapping
        # the padded token allocation for the synchronous warp MMA.
        weights = (weight_tile, weight_tile) if tcgen else (weight_tile,)
    barriers, worker_bytes = _tensor_2d_pointer_handoff(c, rows, bk) if tcgen else ((), 0)
    tokens = (padded_token, padded_token) if worker_bytes else (padded_token,)
    rings = (*tokens, *weights)
    if token_stages:
        rings += (token_stages * bk,)
    # Before 3.9 the lane exchange before padding uses a separate row when K spans
    # multiple atoms and there is no streamed token allocation to reuse.
    narrow_handoff = worker_bytes and bk == warps * MMA_N_ATOM_WIDTH and rows == 64
    scratch = bk if not has_new_layout and tcgen and (wide_k or narrow_handoff) and not token_stages else 0
    size = sum(rings) if stream_weight or tcgen else max(padded_token, weight_tile) + token_stages * bk
    return rings, barriers, shared_memory_end(size + scratch, barriers) + worker_bytes


def tensor_2d_buffers(c, args):
    """Byte sizes of the operand tiles and the individual mbarrier arrays."""
    k = c.kwargs
    stages = c.num_stages
    bm, bn, bk = (k[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    rows = weight_rows(args, bn)
    if k.get("SWAP_AB"):
        rings, barriers, _ = _tensor_2d_swap_allocation(c, args, rows, bk)
        return rings, barriers
    tcgen = tcgen05_dot(bm, c.num_warps)
    ws = k.get("WARP_SPEC")
    tma = k["A_MEMORY_MODE"] == "host_descriptor"
    stream_act = tma or _tensor_2d_streams_activation(args)
    stream_weight = tma or _tensor_2d_streams_weight(args)
    if ws and not tma and c.num_warps == 16 and stream_act and stream_weight:
        return (bm * bk, rows * bk), ()
    # Below the tcgen05 M atom, mma.sync overlaps only the next stages' transfers.
    sets = stages if tcgen or (ws and stream_act and stream_weight) else stages - 1
    a_tile, b_tile = bm * bk, rows * bk
    # Unaligned pointer loads feed individual shared tiles instead of cp.async rings.
    single_tiles = 2 if tcgen else 1
    a_buffers = (sets * a_tile,) if stream_act else (a_tile,) * single_tiles
    b_buffers = (sets * b_tile,) if stream_weight else (b_tile,) * single_tiles
    ring = a_buffers + b_buffers
    if k["PIPELINE"] != "k_loop":
        # Two operand-ring barrier arrays and two barriers for each of the two accumulator slots.
        return ring, (8 * sets, 8 * sets, 16, 16)
    if not tma:
        barriers, _ = _tensor_2d_pointer_handoff(c, max(bm, rows), bk) if tcgen else ((), 0)
        return ring, barriers
    if not tcgen:
        return ring, (8 * sets,) * (4 if ws else 2)
    return ring, (8 * sets, 8 * sets, 8, 8) if ws else (8 * sets, 16)


def _tensor_2d_scalar_store_scratch(c, args, bm, cols):
    """A strided output loses vectorized conversion and shares fewer register bits."""
    warps = c.num_warps
    width = args["C"].element_size()
    rows = bm
    if warps == 2:
        # Each warp's accumulator carries its own K-complete tile. Wide N tiles
        # reuse the conversion storage for each group of output columns.
        if bm > 64 or cols > 32:
            rows //= 2
        cols = min(cols, 64)
    elif warps == 4 and bm == 128 and cols == 256:
        rows //= 2
    elif warps == 16 and width == 4:
        if args.get("GATE") and cols >= 128:
            rows //= 2
        elif cols == 256:
            rows = min(rows, 64)
    return rows * cols * width


@cache
def _tensor_2d_cuda_arch():
    if not is_nvidia():
        return 0
    major, minor = torch.cuda.get_device_capability()
    return 10 * major + minor


def _tensor_2d_mma_sync_smem(c, args):
    """Allocation of the Hopper and consumer Blackwell warp-MMA paths."""
    arch = _tensor_2d_cuda_arch()
    k = c.kwargs
    bm, bn, bk = k["BLOCK_SIZE_M"], k["BLOCK_SIZE_N"], k["BLOCK_SIZE_K"]
    a_tile, b_tile = bm * bk, weight_rows(args, bn) * bk
    stages, warps = c.num_stages, c.num_warps
    sets = stages - 1
    gated, ws = args.get("GATE"), k.get("WARP_SPEC")
    tma, _ = tma_operands(c)
    stream_a = _tensor_2d_streams_activation(args)
    stream_b = _tensor_2d_streams_weight(args)
    if k.get("SWAP_AB"):
        token_sets = token_row_stages(bk, warps, stages) if stream_a else 0
        promoted_token = arch == 90 and is_triton_greater_or_equal("3.9")
        padded = MMA_N_ATOM_WIDTH * bk * (2 if promoted_token else 1)
        if arch >= 120 and ws and token_sets and stream_b:
            # When both loads can stream, warp specialization uses one
            # synchronous weight tile and one padded token tile.
            return padded + b_tile
        if stream_b:
            return sets * b_tile + token_sets * bk + padded
        return token_sets * bk + max(b_tile, padded)

    width = args["C"].element_size()
    if arch >= 120:
        if tma and ws:
            # SM120 uses four ready/empty arrays and a four-byte worker state.
            captures = 132
            if k["PIPELINE"] != "k_loop":
                mma_cols = weight_rows(args, bn)
                fused_gate = gated and args["ACT_FN"] is not None
                store_cols = bn if fused_gate else mma_cols
                exchange = mma_v2_store_smem(bm, mma_cols, store_cols, warps, width)
                if args.get("PreAct") is not None:
                    full_gate = mma_v2_store_smem(bm, mma_cols, mma_cols, warps, args["PreAct"].element_size())
                    exchange = max(exchange, full_gate)
                captures = max(144 if gated else 140, exchange)
            return shared_memory_end(stages * (a_tile + b_tile) + captures, (8 * stages,) * 4) + 4
        if tma:
            return shared_memory_end(sets * (a_tile + b_tile), (8 * sets,))
        a_sets = sets if stream_a and (not ws or not stream_b) else 1
        b_sets = sets if stream_b and (not ws or not stream_a) else 1
        store = bm * min(bn, 32) * width if not gated else 0
        return max(a_sets * a_tile + b_sets * b_tile, store)

    transposed = args["B"].stride(-1) != 1
    if ws and not gated and not transposed:
        return max(a_tile, b_tile) + (8 if tma else 0)

    a_bytes = a_tile * (sets if stream_a or tma else 1)
    b_bytes = b_tile * (sets if stream_b or tma else 1)
    if not tma and not (stream_a or stream_b):
        store = min(bm, 64) * min(bn, 64) * width if bm >= 64 else 0
        return max(a_tile, b_tile, store)
    return shared_memory_end(a_bytes + b_bytes, (8 * sets,) * 2 if tma else ())


def tensor_2d_smem(c, args) -> int | None:
    if not is_sm10x():
        arch = _tensor_2d_cuda_arch()
        if arch == 89 and is_triton_greater_or_equal("3.8"):
            return _fp8_2d_ada_smem(c, args, c.kwargs["BLOCK_SIZE_K"])
        if arch in (90, 120) and is_triton_greater_or_equal("3.7"):
            return _tensor_2d_mma_sync_smem(c, args)
        if arch == 121 and is_triton_greater_or_equal("3.9"):
            return _tensor_2d_mma_sync_smem(c, args)
        return None

    k = c.kwargs
    if k.get("SWAP_AB"):
        _, _, size = _tensor_2d_swap_allocation(c, args, weight_rows(args, k["BLOCK_SIZE_N"]), k["BLOCK_SIZE_K"])
        return size

    rings, barriers = tensor_2d_buffers(c, args)
    size = sum(rings)
    bm, bn = k["BLOCK_SIZE_M"], k["BLOCK_SIZE_N"]
    gated = args.get("GATE")
    full_width_store = gated and (args.get("ACT_FN") is None or args.get("PreAct") is not None)
    store_cols = 2 * bn if full_width_store else bn
    scalar_store = args["stride_c_m"] % 16 != 0
    store_scratch = _tensor_2d_scalar_store_scratch(c, args, bm, store_cols) if scalar_store else 0
    if k["PIPELINE"] != "k_loop":
        # The output tile loop overlaps the next dot with the store layout conversion. For the
        # narrow BF16 tile with eight warps the conversion stages the full tile. Other store
        # layouts reuse a quarter-tile buffer between conversion iterations.
        out = args["C"]
        tile = bm * store_cols * out.element_size()
        scratch = store_scratch if scalar_store else tile // 4
        half_store = out.element_size() == 2 and args.get("ACT_FN") is not None
        if not scalar_store and bn == 32 and c.num_warps == 8 and half_store:
            scratch = max(scratch, bm * bn * out.element_size())
        # The warp-specialize captures reuse scratch. Four worker warps leave a state byte each.
        return shared_memory_end(size + scratch, barriers) + 4

    stream_act = _tensor_2d_streams_activation(args)
    stream_weight = _tensor_2d_streams_weight(args)
    neither_streams = not (stream_act or stream_weight)
    ws = k.get("WARP_SPEC")
    tma = k["A_MEMORY_MODE"] == "host_descriptor"
    worker_bytes = 0
    if tma and ws:
        # Two rank-3 rings, two TMA descriptors and three i32 loop values.
        size += 2 * (8 + 3 * 4) + 2 * 8 + 3 * 4
        if tcgen05_dot(bm, c.num_warps):
            size += 3 * (8 + 2 * 4) + 8  # two ring barriers, the MMA barrier, and the TMEM handle
        else:
            size += 4 * (8 + 2 * 4)  # ready and empty barrier arrays for both rings
        worker_bytes = 4
        if is_triton_greater_or_equal("3.9"):
            # The allocator places the live WS barriers after both conversion scratch and captures.
            size = max(size, store_scratch)
    elif not tma and tcgen05_dot(bm, c.num_warps):
        _, worker_bytes = _tensor_2d_pointer_handoff(c, max(bm, weight_rows(args, bn)), k["BLOCK_SIZE_K"])
    staged = shared_memory_end(size, barriers)

    if c.num_warps == 16:
        # The store reuses the operand allocations. Under WS the two unpipelined
        # operand tiles share a slot as well.
        if scalar_store:
            scratch = store_scratch
        elif args["C"].dtype == torch.float32:
            # The gate split makes the source and store agree on more row registers.
            if gated and not full_width_store:
                scratch = min(64, bm * 32 // bn) * bn * 4
            else:
                # Wide stores serialize the transfer over the common row register bits.
                scratch_rows = bm
                if store_cols == 256:
                    scratch_rows = 32
                elif store_cols > 256:
                    scratch_rows = bm // 4
                scratch = scratch_rows * store_cols * 4
        else:
            # At K=64, equal operand heights can leave the 16-bit store needing both tiles' bytes.
            scratch = size if k["BLOCK_SIZE_K"] == 64 and store_cols >= 64 and rings[0] == rings[1] else 0
        slots_reused = not tma and (neither_streams or (ws and stream_act and stream_weight))
        return max(max(rings) if slots_reused else staged, scratch) + worker_bytes

    if not tma and c.num_warps == 2 and neither_streams:
        staged = max(rings)
    return max(staged, store_scratch) + worker_bytes


def _block_static_2d_mma_sync_smem(c, args, arch) -> int:
    """Static block FP8 on the Hopper and consumer Blackwell warp MMA paths."""
    meta = c.kwargs
    bm, bn, bk = meta["BLOCK_SIZE_M"], meta["BLOCK_SIZE_N"], args["block_k"]
    rows = weight_rows(args, bn)
    a_tile, b_tile = bm * bk * args["A"].element_size(), rows * bk
    raw = args["A"].element_size() > 1
    ws = meta.get("WARP_SPEC")
    tma_a, tma_b = tma_operands(c)
    streams_a = tma_a or _tensor_2d_streams_activation(args)
    streams_b = tma_b or _tensor_2d_streams_weight(args)
    warps, stages = c.num_warps, c.num_stages
    sets = stages - 1

    if arch == 90 and ws and warps == 4 and not args.get("GATE"):
        # This Hopper loop uses a single synchronous staging slot.
        return max(a_tile, b_tile) + 8 * tma_a
    if not (streams_a and streams_b):
        if arch >= 120:
            # SM12x keeps the staged operands live together. The inline cast
            # uses one FP8 tile and reuses A's range when A cannot stream.
            a_stage = a_tile // 2 if raw and not streams_a else a_tile
            a_bytes = (sets if streams_a else 1) * a_stage
            cast = a_tile // 2 if raw and streams_a else 0
            return a_bytes + (sets if streams_b else 1) * b_tile + cast
        if streams_a:
            return sets * a_tile + (max(a_tile, b_tile) if raw else b_tile)
        return a_tile + sets * b_tile if streams_b else max(a_tile, b_tile)

    threads = 32 * warps
    scale_scratch = 4 * min(rows, 128 * warps) if rows >= threads else 0
    if raw:
        # The Hopper warp MMA promotes the cast tile to 16 bits.
        cast = a_tile // (2 if arch >= 120 else 1)
        return sets * (a_tile + b_tile) + max(cast, scale_scratch)

    if not (tma_a or tma_b) and a_tile < 4 * threads:
        # A single activation tile shares its slot with the scale conversion.
        return sets * b_tile + max(a_tile, scale_scratch)
    if arch >= 120 and ws and tma_a and tma_b:
        return shared_memory_end(stages * (a_tile + b_tile) + max(132, scale_scratch), (8 * stages,) * 4) + 4

    ready = (8 * sets,) * (int(tma_a or tma_b) if arch >= 120 else tma_a + tma_b)
    return shared_memory_end(sets * (a_tile + b_tile) + scale_scratch, ready)


def _mma_v2_dense_epilogue_smem(c, args, bm, bn, rows, *, matrix_store):
    """Output layout exchange, including an independently stored gated pre-activation."""
    warps = c.num_warps
    width = args["C"].element_size()
    split_gate = args.get("GATE") and args["ACT_FN"] is not None
    cols = bn if split_gate else rows
    vector = min(16 // width, bm * cols // (32 * warps))
    if args["stride_c_m"] % 16:
        vector = 1
    store = mma_v2_output_scratch(
        bm, cols, warps, width, vector=vector, matrix_store=matrix_store, split_gate=split_gate,
    )
    if args.get("PreAct") is not None:
        pre_width = args["PreAct"].element_size()
        pre_vector = min(16 // pre_width, bm * rows // (32 * warps))
        if args["stride_pa_m"] % 16:
            pre_vector = 1
        pre_store = mma_v2_output_scratch(bm, rows, warps, pre_width, vector=pre_vector, matrix_store=matrix_store)
        store = max(store, pre_store)
    return store, cols, vector


def _fp8_2d_ada_smem(c, args, bk, *, scale_in_loop=False):
    """Ada lowers descriptors to synchronous loads and FP8 register exchanges."""
    meta = c.kwargs
    bm, bn = meta["BLOCK_SIZE_M"], meta["BLOCK_SIZE_N"]
    rows = weight_rows(args, bn)
    warps, sets = c.num_warps, c.num_stages - 1
    a_tile, b_tile = bm * bk, rows * bk
    synchronous = meta.get("WARP_SPEC") and warps == 4 and not args.get("GATE")
    if meta.get("SWAP_AB"):
        # The padded token tile stays live beside the weight, even on synchronous loads.
        streams_a = not synchronous and _tensor_2d_streams_activation(args)
        a_sets = token_row_stages(bk, warps, c.num_stages) if streams_a else 0
        b_sets = sets if not synchronous and _tensor_2d_streams_weight(args) else 1
        return (MMA_N_ATOM_WIDTH + a_sets) * bk + b_sets * b_tile

    store, cols, vector = _mma_v2_dense_epilogue_smem(c, args, bm, bn, rows, matrix_store=False)

    if any(tma_operands(c)):
        # Identical activation, weight, and output tile shapes share the coalesced layout.
        descriptor_vector = vector if bm == rows and bk == cols else 1
        loop = a_tile + mma_v2_fp8_weight_scratch(bm, rows, bk, warps, descriptor_vector)
    elif synchronous:
        loop = a_tile + b_tile
    else:
        a, b = _tensor_2d_streams_activation(args), _tensor_2d_streams_weight(args)
        a_width = args["A"].element_size()
        raw = a_width > 1
        scales = 0
        if scale_in_loop and b and (a or raw) and rows >= 32 * warps:
            scales = args["Bs"].element_size() * min(rows, 128 * warps)
        a_sets = sets if a else 1
        b_sets = sets if b else 1
        if raw:
            loop = a_sets * a_tile * a_width * a + b_sets * b_tile + max(a_tile, scales)
        elif a_tile < 128 * warps:
            loop = b_sets * b_tile + max(a_tile, scales)
        else:
            loop = a_sets * a_tile + b_sets * b_tile + scales
    return max(loop, store)


def block_static_2d_smem(c, args) -> int | None:
    """Operand rings, column-scale exchange, and pipeline barriers for the static FP8 dot."""
    if not is_triton_greater_or_equal("3.8"):
        return None
    if not is_sm10x():
        arch = _tensor_2d_cuda_arch()
        if arch == 89:
            return _fp8_2d_ada_smem(c, args, args["block_k"], scale_in_loop=True)
        if arch in (90, 120) or arch == 121 and is_triton_greater_or_equal("3.9"):
            return _block_static_2d_mma_sync_smem(c, args, arch)
        return None

    meta = c.kwargs
    bm, bn, bk = meta["BLOCK_SIZE_M"], meta["BLOCK_SIZE_N"], args["block_k"]
    rows = weight_rows(args, bn)
    warps, stages = c.num_warps, c.num_stages
    ws = meta.get("WARP_SPEC")
    tcgen = tcgen05_dot(bm, warps)
    tma_a, tma_b = tma_operands(c)
    a_tile, b_tile = bm * bk * args["A"].element_size(), rows * bk
    raw = args["A"].element_size() > 1
    streams_a = tma_a or _tensor_2d_streams_activation(args)
    streams_b = tma_b or _tensor_2d_streams_weight(args)

    sets = stages - 1
    if not (streams_a and streams_b):
        # A synchronous transfer uses one slot. Warp MMA can reuse it for
        # the activation conversion, while tcgen05 keeps its operand live.
        done = 8 if tcgen else 0
        if streams_a:
            return sets * a_tile + (max(a_tile, b_tile) if raw and not tcgen else b_tile + done)
        if streams_b:
            return a_tile + sets * b_tile + (done if not raw else 0)
        if tcgen and not raw:
            return a_tile + b_tile + done
        return max(a_tile, b_tile + done)

    threads = 32 * warps
    if tcgen:
        # The TMEM load distributes columns over warpgroups and, for a 64-row
        # accumulator, over two half warps. The remaining column bits stay in registers.
        scale_span = threads * (warps // 4) * (2 if bm == 64 else 1)
    else:
        scale_span = 128 * warps
    scale_scratch = 4 * min(rows, scale_span) if rows >= threads else 0

    if raw:
        # The scale exchange shares the decoded A slot or the synchronous MMA's done slot.
        return sets * (a_tile + b_tile) + max(8 if tcgen else a_tile, scale_scratch)

    if ws and tma_a and tma_b:
        # Two operand ready/empty arrays, or a double-buffered MMA in place of the empty arrays.
        ready = (8 * stages, 8 * stages, 16, 16) if tcgen else (8 * stages,) * 4
        captures = 140 if tcgen else 132
        return shared_memory_end(stages * (a_tile + b_tile) + max(scale_scratch, captures), ready) + 4

    if tcgen:
        sets = stages + int(bool(ws))
        done = 24 if ws else 16
        ready = (8 * sets,) if tma_a and tma_b else ()
        return shared_memory_end(sets * (a_tile + b_tile) + scale_scratch, (*ready, done))

    ready = (8 * sets,) * (tma_a + tma_b)
    if not tma_a and a_tile < 4 * threads:
        return sets * b_tile + max(a_tile, scale_scratch)
    return shared_memory_end(sets * (a_tile + b_tile) + scale_scratch, ready)


def block_static_2d_tmem(c, args) -> int:
    """Tensor-memory columns reserved for the static FP8 dot."""
    bm = c.kwargs["BLOCK_SIZE_M"]
    if not tcgen05_dot(bm, c.num_warps):
        return 0
    rows = weight_rows(args, c.kwargs["BLOCK_SIZE_N"])
    tma_a, tma_b = tma_operands(c)
    pipelined = (tma_a or _tensor_2d_streams_activation(args)) and (tma_b or _tensor_2d_streams_weight(args))
    columns = min(rows, 256) if bm == 64 or not pipelined else rows
    if args["A"].element_size() > 1:
        # The register cast supplies a TMEM activation operand. At the
        # 512-column accumulator it needs an additional 64 columns on B200,
        # measured on stock Triton 3.8 and 3.9.
        return 576 if columns == 512 else 2 * columns
    return columns * (2 if pipelined and c.kwargs.get("WARP_SPEC") else 1)


def _block_dynamic_2d_warp_mma_smem(c, args, bm, bn, rows, arch):
    """Rings and scale exchanges for the software-rescaled block FP8 dot."""
    k = c.kwargs
    bk, block_n = args["block_k"], args["block_n"]
    stages, warps = c.num_stages, c.num_warps
    sets = stages - 1
    a, b = bm * bk, rows * bk
    tma, _ = tma_operands(c)
    gate = args.get("GATE")
    ws = k.get("WARP_SPEC")
    split = k.get("SPLIT_K", 1) > 1
    persistent = k.get("PIPELINE", "k_loop") != "k_loop"
    ada, hopper = arch == 89, arch == 90
    b_stream = tma or _tensor_2d_streams_weight(args)
    width = args["C"].element_size()
    store = width * bm * bn if ada and not gate and warps == 16 and bn > block_n else 0

    if ada and tma:
        # The synchronous B descriptor feeds a register-layout exchange.
        weight = min(b, 8192 * warps)
        if persistent:
            return a + weight
        if not gate and bm >= 128 and bn == block_n and warps <= 4:
            weight //= 2
        elif gate and rows >= 4 * block_n and warps == 4:
            weight = b
        store = min(4 * bm * rows, 2048 * warps) if split else store
        return max(a + weight, store)
    if persistent:
        scratch = mma_v2_store_smem(bm, rows, bn, warps, width)
        return shared_memory_end(stages * (a + b) + max(scratch, 132), (8 * stages,) * 4) + 4

    if hopper and ws and warps == 4 and not gate:
        # The two synchronous operands have disjoint lifetimes.
        return max(a, b) + 8 * tma

    # A weight scale group reduces across its contributing warps. A gate/up
    # dot exchanges column scales instead of reducing them to scalars.
    groups = triton.cdiv(bn, block_n)
    reduction = 0 if gate else 4 * groups * min(warps, triton.cdiv(min(bn, block_n), 32))
    b_scales = 4 * rows if gate and rows >= 32 * warps else 0
    if warps == 2 and rows >= 4 * block_n:
        b_scales //= 2
    a_scales = 4 * bm if not gate and bm >= 32 * warps else 0
    if tma and ws and not hopper:
        scratch = max(132, a_scales, b_scales)
        return shared_memory_end(stages * (a + b) + scratch, (8 * stages,) * 4) + 4

    synchronous = ada and ws and warps == 4 and not gate
    a_sets, b_sets = (1 if synchronous else sets), (sets if b_stream and not synchronous else 1)
    ring = a_sets * a + b_sets * b
    if synchronous or not b_stream:
        # Synchronous operands can reuse the scale scratch at one group.
        exchange = 0
        if not hopper and groups > 1:
            exchange = max(reduction, a_scales if is_triton_greater_or_equal("3.9") else 0)
        return max(ring + exchange, store)
    if not tma:
        return max(ring + max(reduction, a_scales, b_scales), store)
    ready = (8 * sets,) * (2 if hopper else 1)
    # The reduction is 128-byte-aligned. A larger exchange starts at the
    # end of the rings and the readiness arrays follow it.
    scratch = max(a_scales, b_scales)
    if gate or scratch or not hopper and reduction > ready[0]:
        return shared_memory_end(ring + max(scratch, reduction), ready)
    return shared_memory_end(shared_memory_end(ring, ready), (reduction,), alignment=128)


def block_dynamic_2d_smem(c, args) -> int | None:
    """Shared allocations for the block-scaled FP8 dot."""
    k = c.kwargs
    bm, bn, stages = k["BLOCK_SIZE_M"], k["BLOCK_SIZE_N"], c.num_stages
    rows = weight_rows(args, bn)
    persistent = k.get("PIPELINE", "k_loop") != "k_loop"
    if not is_sm10x():
        arch = _tensor_2d_cuda_arch()
        if arch not in (89, 90, 120, 121) or not is_triton_greater_or_equal("3.8"):
            return None
        return _block_dynamic_2d_warp_mma_smem(c, args, bm, bn, rows, arch)

    if is_triton_greater_or_equal("3.8") and persistent:
        rings = stages * (bm + rows) * args["block_k"]
        store_scratch = epilogue_store_scratch(c, args)
        # The previous tile's store conversion overlaps the next tile's operands.
        # The two TMA ready arrays and the MMA ready and empty pairs follow that slot.
        barriers = (8 * stages, 8 * stages, 16, 16)
        return shared_memory_end(rings + store_scratch, barriers) + 4
    if (
        is_triton_greater_or_equal("3.8")
        and k.get("WARP_SPEC")
        and k.get("PIPELINE", "k_loop") == "k_loop"
        and all(tma_operands(c))
        and args["As"].dtype == torch.float32
        and args["block_n"] == 128
    ):
        rings = stages * (bm + rows) * args["block_k"]
        barrier_tile = 8 * stages
        tcgen = tcgen05_dot(bm, c.num_warps)
        # The warp MMA needs both ready and empty barriers for each load. With tcgen05,
        # two barriers protect the accumulator while the transfers use their own rings.
        barriers = (barrier_tile, barrier_tile, 16, 16) if tcgen else (barrier_tile,) * 4
        captures = 2 * (8 + 3 * 4) + 4 * (8 + 2 * 4) + 2 * 8 + 3 * 4
        # Gate/up column scales are converted to the accumulator layout inside the
        # loop. Common column bits stay in registers and need no exchange.
        scale_scratch = 0
        if args.get("GATE") and (rows > 128 or c.num_warps == 4):
            scale_rows = rows // 2 if bm == 128 and c.num_warps == 4 and rows > 128 else rows
            scale_scratch = scale_rows * args["Bs"].element_size()
        return shared_memory_end(rings + max(captures, scale_scratch), barriers) + 4
    return fp8_dot_smem(c, args, pointer_ws_extra_set=True)


def fp8_dot_tmem(c, args) -> int:
    """Tensor-memory columns of the FP8 2D tcgen05 dot (tensor/row-wise and block-dynamic): the fp32 accumulator,
    double-buffered in the persistent pipelines and under a warp-specialized block-scaled K loop (``block_k``
    launches; the GATE BM128 BN256 tile needs 1024), single under a per-tensor/row-wise one (512)."""
    if not tcgen05_dot(config_dim(c, args, "BLOCK_SIZE_M"), c.num_warps):
        return 0
    rows = weight_rows(args, config_dim(c, args, "BLOCK_SIZE_N"))
    block_scaled_ws = c.kwargs.get("WARP_SPEC") and "block_k" in args
    return (2 if block_scaled_ws else accumulator_buffers(c)) * rows


def _int_group_tiles(c, args, rows: int, stream_zero_points: bool = True) -> int:
    """Bytes of the INT group-scale and zero-point tiles one weight set streams: row-major ``rows x groups`` tiles,
    pipelined under ``affine_scales_stream`` when a row's groups span >= 4 bytes (one asynchronous copy)."""
    groups = config_dim(c, args, "BLOCK_SIZE_K") // args["SCALE_GROUP_K"]
    tiles = (t for t in (args["Bs"], args.get("Bz") if stream_zero_points else None) if t is not None)
    return sum(
        rows * groups * t.element_size()
        for t in tiles
        if groups * t.element_size() >= 4 and affine_scales_stream(t, rows, groups * t.element_size(), c.num_warps)
    )


def int_2d_descriptor_smem(c, args):
    """Weight-only INT K loops with the warp-specialized descriptor allocation layouts."""
    k = c.kwargs
    if (
        not is_triton_greater_or_equal("3.8")
        or c.num_ctas != 1
        or not k.get("WARP_SPEC")
        or k.get("B_MEMORY_MODE") != "host_descriptor"
        or k.get("SCALE_MODE", "tile") != "tile"
        or args["B"].dtype != torch.uint32
        or args["A"].dtype not in (torch.bfloat16, torch.float16)
        or args.get("Bz") is None
        or args["Bs"].element_size() != 2
    ):
        return None
    bm, bk, stages = k["BLOCK_SIZE_M"], k["BLOCK_SIZE_K"], c.num_stages
    rows = weight_rows(args, k["BLOCK_SIZE_N"])
    bits = args["INT_BITS"]
    a_tile = bm * bk * args["A"].element_size()
    b_ring = stages * rows * (bk * 4 * args["B"].shape[-1] // args["K"])
    barrier = 8 * stages
    if (
        k.get("SWAP_AB") and tcgen05_dot(rows, c.num_warps)
        and k.get("A_MEMORY_MODE") == "host_descriptor"
        and bits in (4, 8) and bk >= 2 * args["SCALE_GROUP_K"]
        and (bm < 64 or (bm == 64 and bits == 4 and args.get("GATE") and bk == 256))
    ):
        decoded = bm >= 64
        size = stages * a_tile + b_ring + (2 * rows * bk if decoded else 0)
        scales = (stages - 1) * _int_group_tiles(c, args, rows, stream_zero_points=bits < 8)
        # The partitions capture two rank-3 rings, seven rank-2 barriers, two
        # TMEM handles, two TMA descriptors, and two i32 indices. A shared decoded
        # weight replaces one TMEM handle with a rank-5 shared memdesc.
        captures = 2 * (8 + 3 * 4) + 7 * (8 + 2 * 4) + 4 * 8 + 2 * 4
        captures += 4 * bool(args.get("GATE") or not scales) + 5 * 4 * decoded
        size += max(scales, captures)
        # Each descriptor has ready/empty slots; the two TMEM operands each have a barrier pair.
        return shared_memory_end(size, (barrier,) * 4 + (8,) * 4) + 4
    if (
        not k.get("SWAP_AB") and k.get("A_MEMORY_MODE") == "pointer"
        and bm == 16 and rows >= 128 and bits in (2, 8)
        and bk == 512 and args["SCALE_GROUP_K"] == 128 and k.get("K_SLICES", 1) == 1
    ):
        # One BF16 scale per group streams if each thread can issue an asynchronous copy.
        # The zero-point convert_layout stages one tile in chunks of up to 16 bytes per thread.
        scale_width = (bk // args["SCALE_GROUP_K"]) * 2
        scale_tile = rows * scale_width
        scale_sets = stages - 1 if affine_scales_stream(args["Bs"], rows, scale_width, c.num_warps) else 0
        scratch = min(scale_tile, 16 * 32 * c.num_warps)
        size = (stages - 1) * a_tile + b_ring + scale_sets * scale_tile + scratch
        return shared_memory_end(size, (barrier, barrier)) + 4
    return None


def weight_only_2d_smem(c, args) -> int | None:
    """The dense 2D weight-only K loops (``block_fp8_weight_only_matmul_2d_kernel``,
    ``int_weight_only_matmul_2d_kernel``): ``weight_only_grouped_smem`` with ``two_d``, plus

    - block-FP8 under warp specialization on tcgen05: a swapped loop restages its fp32 accumulator (``BM x rows``)
      beside a TMA-loaded weight (or A with ``SCALE_MODE="act"``), and a TMA-A / pointer-weight loop keeps the
      weight rows' offsets (8 B a row);
    - INT swapped (weight rows on the MMA M side): A ``num_stages`` deep on tcgen05, the packed weights and their
      ``_int_group_tiles`` ``num_stages - 1``, and the decoded tile staged from BM=64, symmetric outside a tcgen05
      BK >= 256 dot (which reads it from tensor memory), or INT8 up to 128 values a thread (with a 1 KB-a-warp
      conversion scratch below BM=64).

    Measured fit verdicts: 53960 block-FP8 and 52600 INT compiled configs over 9 launches, none mispredicted."""
    if is_sm90():
        return weight_only_grouped_smem(c, args, two_d=True)
    if not is_sm10x():
        return None
    if (modeled := int_2d_descriptor_smem(c, args)) is not None:
        return modeled

    k = c.kwargs
    rows = weight_rows(args, config_dim(c, args, "BLOCK_SIZE_N"))
    bm, bk, stages, warps = config_dim(c, args, "BLOCK_SIZE_M"), k["BLOCK_SIZE_K"], c.num_stages, c.num_warps
    a, b = args["A"], args["B"]
    swap, ws = k.get("SWAP_AB"), k.get("WARP_SPEC")
    tma_a, tma_b = tma_operands(c)
    tc = tcgen05_dot(rows if swap else bm, warps)
    if k.get("COMPUTE_MODE") == "scalar" or not (swap and b.dtype == torch.uint32):
        need = weight_only_grouped_smem(c, args, two_d=True)
        if b.dtype == torch.uint32 or k.get("COMPUTE_MODE") == "scalar" or not (ws and tc):
            return need
        if swap and (tma_b or (tma_a and k.get("SCALE_MODE", "tile") == "act")):
            need += bm * rows * 4
        if tma_a and not tma_b:
            need += 8 * rows + 64
        return need
    int8 = args.get("INT_BITS") == 8
    a_sets = stages if tc else stages - 1
    staged = bm >= 64 or (args.get("Bz") is None and not (tc and bk >= 256)) or (int8 and rows * bk <= 128 * 32 * warps)
    decoded = rows * bk * a.element_size() + (1024 * warps if int8 and bm < 64 else 0) if staged else 0
    weight_set = rows * (bk * 4 * b.shape[-1] // args["K"]) + _int_group_tiles(c, args, rows)
    barriers = mbarrier_bytes(a_sets, tma_a, stages - 1, tma_b, tc)
    return a_sets * bm * bk * a.element_size() + (stages - 1) * weight_set + decoded + barriers


def hopper_mx_dynamic_2d_smem(c, args):
    """Raw activation and packed weight rings for Hopper's BF16 warp-group dot."""
    m = c.kwargs
    bm, bn, bk = (m[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    a, b = args["A"], args["B"]
    fp4 = b.dtype in FP4_STORAGE
    if not (
        a.dtype == torch.bfloat16 and (fp4 or b.dtype == torch.float8_e4m3fn)
        and vectorizable_rows(a, alignment=32) and vectorizable_rows(b, alignment=32)
        and args["Bs"].dtype == torch.uint8 and vectorizable_rows(args["Bs"]) and args["SCALE_GROUP_K"] == 32
        and not args.get("LORA_RANK") and args.get("PreAct") is None
        and args.get("OUTPUT_FORMAT") is None and not args.get("SWIZZLED_SCALES")
        and args.get("ACTIVATION_FORMAT") == ("mxfp4" if fp4 else "mxfp8")
        and args["C"].dtype == torch.bfloat16
        and m.get("COMPUTE_MODE") == "dot_scaled" and not m.get("WARP_SPEC") and not m.get("SWAP_AB")
        and not m.get("PERSISTENT") and m.get("SPLIT_K", 1) == 1 and bm in (64, 128) and c.num_warps >= 4
    ):
        return None

    sets, warps = c.num_stages - 1, c.num_warps
    tma_a, tma_b = tma_operands(c)
    rows = weight_rows(args, bn)
    packed = rows * k_bytes(b, bk)
    activation = 2 * bm * bk
    weights = sets * packed if tma_b or packed >= 128 * warps else 0
    groups = bk // args["SCALE_GROUP_K"]
    scale_tile = rows * groups
    newer = is_triton_greater_or_equal("3.9")
    # Narrow scale panels use a broadcast layout with four contiguous
    # scale bytes per active lane. Two-column panels cannot issue cp.async.
    replicated_scales = (fp4 or newer) and scale_tile <= 16 * warps
    streams_scales = groups >= 4 and (
        replicated_scales or affine_scales_stream(args["Bs"], rows, groups, warps)
    )
    scale = sets * scale_tile if streams_scales else 0
    if newer and not fp4 and not tma_b and warps == 16 and bm == 64 and rows == 32 and groups == 16:
        # The scale conversion overlaps the encoded activation tile in this
        # layout. With BM=128 it reuses the decoded weight's slot.
        scale += scale_tile
    # Triton 3.8 keeps a decoded activation beside the BF16 weight. The
    # Triton 3.9 activation conversion reuses the decoded weight's slot.
    loop = sets * activation + weights + scale + 2 * rows * bk + (0 if newer else activation)
    return shared_memory_end(loop, (8 * sets,) * (tma_a + tma_b))


def mx_dynamic_2d_smem(c, args) -> int | None:
    """``mx_dynamic_matmul_kernel``'s K loop, on pre-quantized activations or a raw bf16 tile it quantizes inline.
    One buffered set is A (packed FP4 / FP8, or the raw bf16 tile) and the weight tile (byte-padded for a mixed
    FP8 x FP4 native MMA), ``num_stages`` deep when TMA-loaded under warp specialization or as swizzled-scale
    pre-quantized operands of the native MMA (tcgen05, BM >= 128), else ``num_stages - 1``; the scale tiles stream
    as in ``mx_grouped_smem`` (a raw A's scales are computed). Restaged once: an inline-quantized A for an
    ``mma.sync`` dot (except at 2 warps for FP8, and with every warp on its own 8 rows of a 32-wide tile), with its
    scale tile for the native MMA; BM=64's bf16 upcast weight tile (+256 B a warp of scale scratch, absent from a
    warp-specialized pointer loop); an ``mma.sync`` accumulator's fp32 conversion scratch, which reuses the loop
    buffers. A 16-warp specialized pointer loop is left unpipelined (one quantized A and weight tile) at
    ``rows x BK >= 64K`` (a pre-quantized A also needs ``BM x BK >= 64K``) or a raw-A ``rows x BK < 16K`` (measured).
    Measured fit verdicts: 28695 compiled configs over 13 launches (MXFP8/MXFP4/NVFP4, swizzled and affine scales,
    raw and pre-quantized activations), none mispredicted."""
    if is_sm90() and is_triton_greater_or_equal("3.8"):
        return hopper_mx_dynamic_2d_smem(c, args)
    if not is_sm10x():
        return None

    k = c.kwargs
    rows = weight_rows(args, config_dim(c, args, "BLOCK_SIZE_N"))
    bm, bk, stages, warps = config_dim(c, args, "BLOCK_SIZE_M"), k["BLOCK_SIZE_K"], c.num_stages, c.num_warps
    a, b = args["A"], args["B"]
    tma_a, tma_b = tma_operands(c)

    if k.get("COMPUTE_MODE") != "dot_scaled":
        return rows * k_bytes(b, bk) if tma_b else 0

    fp4_acts = args.get("ACTIVATION_FORMAT") in ("mxfp4", "nvfp4")
    raw = a.dtype in (torch.bfloat16, torch.float16)
    a_k = bk // 2 if fp4_acts else bk  # the quantized A's bytes a row
    ws, swizzled = k.get("WARP_SPEC"), args.get("SWIZZLED_SCALES")
    tc = tcgen05_dot(bm, warps)
    native = tc and bm >= 128
    sb = bk // (16 if args["Bs"].dtype == torch.float8_e4m3fn else 32)
    a_set = bm * (bk * a.element_size() if raw else a_k)
    b_set = rows * k_bytes(b, bk)

    if native and b.dtype in FP4_STORAGE and not fp4_acts:
        b_set += rows * bk // 2  # a mixed FP8 x FP4 tcgen05 MMA (kind::f8f6f4) reads FP4 padded to a byte per value

    matched_mx_operands = fp4_acts == (b.dtype in FP4_STORAGE)
    raw_warp_mma_ws = raw and bm < 64 and is_triton_greater_or_equal("3.9")
    if ((not ws or raw_warp_mma_ws) and tma_a and tma_b and warps in (4, 8) and 16 <= bm <= 128
            and (args["Bs"].dtype == torch.uint8 or native) and bk >= 128 and matched_mx_operands):
        if raw:
            return _mx_raw_descriptor_smem(c, args, bm, rows, bk, sb, a_set + b_set, fp4_acts)
        if not swizzled:
            return mx_affine_smem(c, args, bm, rows, bk, sb, a_set + b_set)

    if swizzled:
        scales = (bm + rows) * sb
    else:
        affine = ((None if raw else args.get("As"), bm), (args["Bs"], rows))
        scales = sum(n * sb for t, n in affine if affine_scales_stream(t, n, sb, warps))

    if ws and warps == 16 and not (tma_a or tma_b):
        if rows * bk >= 65536 and (raw or bm * bk >= 65536) or (raw and rows * bk < 16384):
            return max(bm * a_k + b_set + scales, bm * rows * 4)

    full = native and swizzled and not raw
    a_sets = stages if (ws and tma_a) or full else stages - 1
    b_sets = stages if (ws and tma_b) or full else stages - 1
    restaged = 0

    if raw and not tc and (fp4_acts or warps > 2) and not (rows == 32 and bm == 8 * warps):
        restaged += bm * a_k

    if raw and native:
        restaged += bm * sb

    if tc and bm == 64:
        restaged += 2 * bk * rows + (256 * warps if not ws or tma_a or tma_b else 0)

    barriers = mbarrier_bytes(a_sets, tma_a, b_sets, tma_b, tc)

    if ws and tc and (tma_a or tma_b):  # the partitions' hand-off barriers, and a pointer weight's row offsets
        barriers += 128 + (512 if tma_a and not tma_b else 0)

    loop = a_sets * a_set + b_sets * b_set + (stages - 1) * scales + restaged + barriers
    return loop if tc else max(loop, bm * rows * 4)


def _mx_raw_descriptor_smem(c, args, bm, rows, bk, sb, operands, fp4):
    """Raw-A MX with two TMA rings and synchronous conversion of the activation."""
    sets, warps = c.num_stages - 1, c.num_warps
    older_lowering = not is_triton_greater_or_equal("3.9")
    narrow_scales = rows == 32 and bk == 128 and sb == 4 and warps == 8
    b_scale = rows * sb
    scale_tma = args.get("SWIZZLED_SCALES") and swizzled_scale_tma(rows, sb)
    scales_stream = scale_tma or affine_scales_stream(args["Bs"], rows, sb, warps) or (
        narrow_scales and (fp4 or not older_lowering or bm >= 128) and args["Bs"].stride(-2) % 16 == 0
    )
    if c.kwargs["WARP_SPEC"]:
        # Narrow warp MMA stages raw inputs with independent ready and empty
        # queues. The quantized activation reuses the descriptor captures.
        stages = c.num_stages
        scale_sets = stages if scale_tma else sets * scales_stream
        captures = 208 if scale_tma else 132
        a_copy = max(256, bm * sb) if not fp4 and rows == 32 and bm == 8 * warps else bm * (bk // 2 if fp4 else bk)
        rings = stages * operands + scale_sets * b_scale
        queues = (8 * stages,) * (6 if scale_tma else 4)
        return shared_memory_end(rings + max(captures, a_copy), queues) + 4

    size = sets * (operands + scales_stream * b_scale)
    transfer = (8 * sets,) * (3 if scale_tma else 2)

    if bm >= 128:
        # The native MMA's completion barrier uses the activation scale slot.
        return shared_memory_end(size + bm * sb, transfer)
    if bm == 64:
        b_copy = 0 if scales_stream else 2 * b_scale
        if older_lowering:
            scratch = 0 if narrow_scales and not fp4 else b_copy
        else:
            a_copy = 4 * bk if fp4 else min(4 * bk, 256 * warps)
            scratch = max(a_copy, b_copy)
        barriers = sorted((16, *transfer), reverse=True)
        return shared_memory_end(size + 2 * rows * bk + scratch, barriers)
    if older_lowering:
        staged_a = 2 * bm * bk
    elif not fp4 and rows == 32 and bm == 8 * warps:
        # Each warp retains its activation rows in registers. Only scales cross warps.
        staged_a = max(256, bm * sb)
    else:
        staged_a = bm * (bk // 2 if fp4 else bk)
    return shared_memory_end(size + staged_a, transfer)


def _mx_weight_only_scaled_smem(c, args, bm, rows, bk):
    """Value and scale refills for the dense MX weight-only scaled dot."""
    stages, warps = c.num_stages - 1, c.num_warps
    tma_a, tma_b = tma_operands(c)
    tc = tcgen05_dot(rows, warps)
    fp4 = args["B"].dtype in FP4_STORAGE
    newer = is_triton_greater_or_equal("3.9")
    scale_cols = bk // args["SCALE_GROUP_K"]
    scale_tile = rows * scale_cols
    scale_ring = affine_scales_stream(args["Bs"], rows, scale_cols, warps)
    rings = stages * (bm * bk * args["A"].element_size() + rows * k_bytes(args["B"], bk))

    if tc:
        if scale_ring:
            rings += stages * scale_tile
        conversion = 2 * scale_tile if not scale_ring or newer and rows == 64 else 0
        if not newer and rows == 64:
            if bk == 128 and warps == 4:
                conversion = 0  # The narrow exponent layout stays in registers.
            elif not fp4 and bm >= 128 and warps == 8 and bk == 256:
                conversion = scale_tile  # The wider activation retains one scale-layout repetition.
        ready = 8 * stages * (tma_a or tma_b)
        size = shared_memory_end(rings + conversion, (ready,))
        if not conversion:
            if not newer or rows >= 128:
                size = shared_memory_end(size, (8,))
            else:
                size += 8  # The two completion barriers share one aligned slot.
    else:
        if not newer and not fp4 and warps >= 8 and bk == 128 and rows <= 64:
            scale_tile = 0
        size = shared_memory_end(
            rings + scale_tile * (stages if scale_ring else 1), (8 * stages,) * (tma_a + tma_b),
        )
    if not newer and fp4 and args.get("GATE") and warps >= 8:
        # A gated FP4 store on 3.8 can exchange both FP32 output halves.
        size = max(size, 4 * bm * min(rows, 128))
    return size


def mx_weight_only_2d_smem(c, args):
    """Operand rings and scale exchange for dense register-decoded MX weights."""
    if not (is_sm10x() and is_triton_greater_or_equal("3.8")):
        return None
    meta = c.kwargs
    if meta.get("WARP_SPEC") or meta.get("SWAP_AB"):
        return None
    a, b, scales = args["A"], args["B"], args["Bs"]
    offset_a, offset_b = (operand.data_ptr() % 16 != 0 for operand in (a, b))
    if not all(operand.is_contiguous() for operand in (a, b, scales)) or scales.data_ptr() % 16:
        return None
    if offset_a and a.element_size() != 2:
        return None

    bm, bn, bk = (meta[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
    rows = weight_rows(args, bn)
    if meta["COMPUTE_MODE"] == "dot_scaled":
        if offset_a or offset_b:
            return None
        return _mx_weight_only_scaled_smem(c, args, bm, rows, bk)
    if meta["COMPUTE_MODE"] != "dot":
        return None
    sets, warps = c.num_stages - 1, c.num_warps
    tcgen = tcgen05_dot(bm, warps)
    if offset_b and not (
        tcgen and b.dtype in FP4_STORAGE and args["SCALE_GROUP_K"] == NVFP4_SCALE_GROUP_K and a.element_size() == 2
    ):
        return None
    tma_a, tma_b = tma_operands(c)
    a_sets = (2 if tcgen else 1) if offset_a else c.num_stages if tcgen else sets
    tile_a = a.element_size() * bm * bk
    tile_b = k_bytes(b, bk) * rows
    decoded = a.element_size() * rows * bk if tcgen else 0
    if offset_b:
        # The synchronous load stages only the decoded operand for CTA MMA.
        b_sets = 0
    else:
        b_sets = 1 if offset_a and not tma_b and tile_b < 128 * warps else sets
    rings = a_sets * tile_a + b_sets * tile_b + decoded

    scale_cols = bk // args["SCALE_GROUP_K"]
    scale_tile = rows * scale_cols
    newer = is_triton_greater_or_equal("3.9")
    if tcgen and b.dtype in FP4_STORAGE and scales.dtype == torch.uint8 and scale_cols == 2:
        # The narrow exponent tile stays in registers below 32 rows per warp.
        # Triton 3.9 exchanges the decoded BF16 scales, while 3.8 exchanges their bytes.
        scale_bytes = (2 if newer else 1) * scale_tile if scale_tile >= 64 * warps else 0
    elif tcgen and newer and (tma_a or tma_b) and scale_cols == 2 and rows >= 512:
        # The narrow descriptor tile exchanges scales in two layout halves.
        scale_bytes = 2 * scale_tile
    elif offset_a and not tcgen and scales.dtype == torch.uint8 and bk == 64:
        # The affine exponent tile stays synchronous alongside an offset activation.
        scale_bytes = 0 if newer and tma_b or scale_tile < 32 * warps else scale_tile
    elif affine_scales_stream(scales, rows, scale_cols, warps):
        # A single refill can keep both halves of the narrow FP8 scale exchange live.
        paired_scales = tcgen and b.dtype == torch.float8_e4m3fn and scale_cols == 2
        scale_sets = 2 if paired_scales and (sets == 1 or offset_a) else sets
        scale_bytes = scale_sets * scale_tile
    elif scale_tile < 32 * warps:
        scale_bytes = 0
    elif offset_b:
        # The synchronous NVFP4 decode exchanges the BF16 scales with the weight tile.
        scale_bytes = min(2 * scale_tile, 512 * warps)
    elif not tcgen:
        # With a descriptor weight, the scale exchange precedes the synchronous A tile.
        scale_bytes = 0 if newer and offset_a and tma_b else scale_tile
    else:
        fp4 = b.dtype in FP4_STORAGE
        e4m3_scales = scales.dtype == torch.uint8
        scale_bytes = min(2 * scale_tile, 512 * warps)
        if fp4 and (tma_b or offset_a):
            scale_bytes = (
                min((2 if newer else 1) * scale_tile, 512 * warps)
                if e4m3_scales and scale_tile >= 64 * warps else 0
            )
        elif fp4 and a.element_size() == 4 and bk == 64:
            # The narrow TF32 dot reuses its decoded-operand layout for the scale exchange.
            scale_bytes = 0
        elif fp4 and (rows == 32 or args.get("GATE") and rows == 64):
            if not e4m3_scales or (rows == 32 and bk <= 128):
                scale_bytes = 0
            elif not newer:
                scale_bytes = scale_tile

    ready = (8 * a_sets * tma_a, 8 * sets * tma_b, 16) if tcgen else (8 * sets * (tma_a or tma_b),)
    loop = shared_memory_end(rings + scale_bytes, sorted(filter(None, ready), reverse=True))
    if offset_a and not tcgen:
        store, _, _ = _mma_v2_dense_epilogue_smem(c, args, bm, bn, rows, matrix_store=True)
        return max(loop, store)
    return loop


def mx_weight_only_2d_tmem(c, args):
    """Tensor-memory columns for the unswapped dense MX dot."""
    meta = c.kwargs
    bm = meta["BLOCK_SIZE_M"]
    rows = weight_rows(args, meta["BLOCK_SIZE_N"])
    if meta.get("SWAP_AB"):
        return 0
    if meta["COMPUTE_MODE"] == "dot_scaled" and not meta.get("WARP_SPEC") and tcgen05_dot(rows, c.num_warps):
        # The transposed accumulator and decoded BF16 weight overlap in time.
        # The weight holds two BF16 values per column beside the FP32 accumulator.
        columns = triton.cdiv(rows, 128) * (bm + meta["BLOCK_SIZE_K"] // 2)
        # The allocator reports the next supported allocation size, up to Rubin's 576-column limit.
        return max(32, triton.next_power_of_2(columns)) if columns <= 512 else max(columns, 576)
    if meta["COMPUTE_MODE"] == "dot" and tcgen05_dot(bm, c.num_warps):
        return tcgen05_accumulator_columns(bm, rows)
    return 0
