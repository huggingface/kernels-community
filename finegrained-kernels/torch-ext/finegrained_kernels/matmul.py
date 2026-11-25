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


import os
import contextlib
import functools
from typing import List

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait
from triton.tools.tensor_descriptor import TensorDescriptor

from .autotune import bayesian_autotune, path_autotune
from ._ops import add_op_namespace_prefix
from .compat import (
    FP8_DTYPE,
    is_sm10x,
    is_sm90,
    launches_skipped,
    NIBBLES_PER_BYTE,
    compile_time_only_triton_op,
    compile_time_only_triton_wrap,
    device_context,
    get_accelerator_autotuning_configs,
    pdl_launch_kwargs,
    tl_dtype,
    MX_SCALE_GROUP_K,
    NVFP4_SCALE_GROUP_K,
    narrow_dot_autotuning_configs,
    narrow_scalar_autotuning_configs,
    split_k_autotuning_configs,
    persistent_program_count,
    clone_config,
    pipeline_autotuning_configs,
    block_fp8_scale_mode_configs,
    int_scale_mode_configs,
    FP8_MAX,
    is_triton_greater_or_equal,
)
from .descriptors import (
    can_back_descriptor,
    maybe_descriptor,
    rebind_bd_descriptors,
    rebind_mx_descriptors,
    rebind_tiled_descriptors,
    weight_descriptor,
)
from .formats import (
    block_fp8_weight_scale_grid,
    validate_quantization_args,
    global_scale_stride,
    gate_out_cols,
    normalize_global_scale,
    e2m1_as_uint8,
    is_mx,
    is_rowwise,
    mx_scale_family,
    resolve_activation_format,
    resolve_output_dtype,
    row_scale_stride,
    ue8m0_as_uint8,
    validate_dense_2d_operands,
    weight_format,
    validate_int_operands,
    validate_svdquant_operands,
    INT_WEIGHT_DTYPES,
)
from .autotune.timing import gemm_cold_banks
from .swizzle import swizzle_mx_scales, swizzled_scale_descriptor
from .quant import (
    MX_ACT_QUANT,
    fp8_act_quant_block_dynamic,
    maybe_act_quant,
    mxfp8_act_quant,
    nvfp4_act_quant,
    quantize_calibrated_act,
    quantize_rows_static,
    tensor_wide_act_operands,
    prepare_fp8_mx_inputs,
    permute_act_cols,
    svdquant_act_quant,
)
from .gluon import nvfp4_svdquant_matmul_gluon, svdquant_rank_fits
from .loading.scales import (
    apply_row_scale,
    dequant_block_fp8_weight,
    mx_2d_scale_ptrs,
    weight_scale_rows,
    csf_weight_scales,
)
from .mma import (
    SM10X,
    block_dynamic_dot,
    block_fp8_weight_only_dot,
    dequantize_int_weight,
    fp8_dot,
    k_slices_sum,
    mx_compute,
    mx_weight_only_compute,
    plain_dot,
    static_dot,
    int_weight_only_compute,
)
from .loading.tiles import (
    advance_ptrs,
    output_tile_range,
    load_act_block_dynamic,
    load_act_mx,
    load_act_plain,
    load_act_static,
    load_weight_block_dynamic,
    load_weight_int,
    load_weight_int_group,
    int_group_ptrs,
    load_weight_mx,
    load_weight_plain,
    load_weight_static,
    matmul_weight_ptrs,
    operand_tile_descriptor,
    operand_tile_ptrs,
    swizzle_offsets,
)
from .epilogue import (
    acc_finalize,
    acc_init,
    add_bias,
    bias_strides,
    gemm_epilogue,
    store_masked,
    store_masked_oriented,
    pre_activation_buffer,
    pre_activation_strides,
    with_pre_activation,
    dispatcher_outputs,
    needs_pre_activation,
)
from .pruners import (
    PATH_ANCHOR_AXES,
    block_fp8_scale_mode_pruner,
    group_size_m_pruner,
    persistent_tmem_pruner,
    fp8_dot_warp_pruner,
    fp4_act_gate_warp_spec_pruner,
    fp4_activation_unpack_pruner,
    gate_stacked_tmem_trap_pruner,
    block_dynamic_2d_warp_spec_pruner,
    block_dynamic_mma_width_pruner,
    block_within_dim_pruner,
    compose_pruners,
    descriptor_support_pruner,
    descriptor_needs_prequant_pruner,
    matched_memory_modes_pruner,
    mx_2d_swap_scope_pruner,
    mx_2d_dot_scope_pruner,
    native_mma_m_pruner,
    mx_config_pruner,
    scalar_max_m_pruner,
    smem_pruner,
    swap_decode_scope_pruner,
    swap_max_m_pruner,
    k_slices_pruner,
    swizzled_out_bm_pruner,
    swizzled_scale_config_pruner,
    warp_spec_compile_guard_pruner,
    warp_spec_memory_mode_pruner,
    mx_auxiliary_pruner,
    block_m_cap_pruner,
    int_2d_warp_spec_pruner,
    int_split_k_pruner,
    scalar_block_m_pruner,
    int_scale_group_tile_pruner,
    nvfp4_requant_warps_pruner,
    exact_memory_pruner,
    block_dynamic_2d_smem,
    fp8_dot_smem,
    fp8_dot_tmem,
    mx_dynamic_2d_smem,
    weight_only_2d_smem,
    weight_only_grouped_tmem,
)

# The 2D-grid kernels' L2-locality swizzle depth is derived per-tile inside
# ``swizzle_offsets`` (see SWIZZLE_GROUP_A_BYTES there) — no per-kernel constant here.

# the largest M tile of the quantized 2D kernels; the activations they derive are padded to it
MATMUL_A_ROW_MULTIPLE = 128

# ``GROUP_SIZE_M`` depths the dense tiles are tuned over: ``None`` is ``swizzle_offsets``'s 512KB rule. A fixed rule
# cannot follow the shape (fresh 100-trial tunes, B200, bf16 M=8192: N=8192 K=29568 crowns 16 at 1.07x the rule,
# N=16384 K=16384 crowns 16/32 at 1.04-1.08x), and depths below 16 never won a dense prefill shape.
DENSE_GROUP_SIZES_M = (None, 16, 32, 64)


def _padded_rows(M: int) -> int:
    """``M`` rounded up to ``MATMUL_A_ROW_MULTIPLE``: the rows an activation descriptor box spans."""
    return triton.cdiv(M, MATMUL_A_ROW_MULTIPLE) * MATMUL_A_ROW_MULTIPLE


def _holds_rows(t: torch.Tensor, rows: int) -> bool:
    """Whether ``t``'s storage backs ``rows`` rows of its row stride from its offset."""
    return t.untyped_storage().nbytes() >= (t.storage_offset() + rows * t.stride(0)) * t.element_size()


def _cublas_linear(A: torch.Tensor, W: torch.Tensor, bias: torch.Tensor | None = None) -> List[torch.Tensor]:
    """``F.linear`` outside autocast, so a caller's autocast region cannot make the output dtype depend on the path."""
    native_bias = bias[0] if bias is not None and bias.ndim == 2 else bias
    with torch.autocast(A.device.type, enabled=False):
        return [torch.nn.functional.linear(A, W, native_bias)]


def _dense_2d_grid(M: int, N: int, device_index: int):
    """Launch grid of the FP8 2D kernels: one program per output tile (times ``SPLIT_K``) on the ``k_loop``
    pipeline, else a persistent grid capped at the tile count."""

    def grid(META):
        if META.get("PIPELINE", "k_loop") != "k_loop":
            tiles = triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"])
            return (
                min(tiles, persistent_program_count(device_index, META["BLOCK_SIZE_M"], META.get("WARP_SPEC", False))),
            )
        return (triton.cdiv(M, META["BLOCK_SIZE_M"]), triton.cdiv(N, META["BLOCK_SIZE_N"]), META.get("SPLIT_K", 1))

    return grid


# Block-dynamic quantizes activations offline at every M: offline wins even at M=1 (24.7 vs 31.0us, graph-timed,
# H=6144 b128), as the inline arm pays a per-tile fp32 amax+div.


SPLIT_K_VALUES = (2, 4, 8)
# block FP8 splits K up to batch-sized M: a narrow layer (N=2048) gives 16-32 output tiles at M=64-256, a fraction of
# the SMs (2048x6144 at M=64, B200, CUDA graph: 14.3 -> 11.5 us at split 8). Its split tiles reach BM=64.
BLOCK_FP8_SPLIT_K_MAX_M = 256
BLOCK_FP8_SPLIT_K_MAX_BLOCK_M = 64
# the narrowest block FP8 split-K tile (BM and BN): the arrival counters are sized for its tile grid
BLOCK_FP8_SPLIT_K_MIN_BLOCK = 16
# the widest split-K N tile: the split-K partials buffers are sized for the tile grid at this width
SPLIT_K_MAX_BLOCK_N = 64
# the narrowest MX split-K N tile: mx_dynamic_matmul sizes its arrival counters for the tile grid at this width
MX_SPLIT_K_MIN_BLOCK_N = 32
# the widest MX split-K N tile: the partials are sized for the tile grid at this width
MX_SPLIT_K_MAX_BLOCK_N = 256


def _pipeline_seeds(configs):
    """The unswapped warp-specialized host-TMA prefill tiles (BM >= 64) the output-tile pipelines expand."""
    return [
        c
        for c in configs
        if c.kwargs.get("WARP_SPEC")
        and c.kwargs.get("BLOCK_SIZE_M", 0) >= 64
        and not c.kwargs.get("SWAP_AB")
        and c.kwargs.get("A_MEMORY_MODE") == c.kwargs.get("B_MEMORY_MODE") == "host_descriptor"
    ]


def _block_dynamic_2d_configs():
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
        + pipeline_autotuning_configs(_pipeline_seeds(configs), ("tile_loop", "flattened"))
        + split_k_autotuning_configs(SPLIT_K_VALUES, decode)
    )


@bayesian_autotune(
    # tune_block_m: BLOCK_SIZE_M is a config axis. tune_block_n: the N tile is DECOUPLED
    # from the caller's scale granularity (block_n) — a BN=256 tile over 128-wide scale
    # columns halves activation re-reads; any BN is numerically fine (the offs_bn //
    # block_n gather spans or splits scale columns), while BK stays pinned to block_k
    # (activation scale groups are per block_k).
    #
    # Two memory regimes, tuner-routed per (N, K, M) key:
    #  - pointer: wins decode / short-K (big tiles starve here — the loop is load-bound).
    #  - host-TMA on BOTH operands (A_MEMORY_MODE / B_MEMORY_MODE = descriptor) in the NATURAL
    #    orientation (no SWAP_AB — the descriptor box transposes once, in load_weight_tile, to the
    #    pointer arm's K-major rhs): wins wide-N compute prefill, feeding the big tiles the pointer
    #    arm cannot. WS is load-bearing here: the per-iteration transpose races without it.
    # Emitting both axes lets the tuner route per regime. Verdicts B200 (sm_100) — re-chart on H100.
    _block_dynamic_2d_configs(),
    # m_bit_length (log2 M bucket) keys the M tile, mirroring mx_dynamic_matmul_kernel; GATE keys the
    # gate|up arm separately (its stacked dot is 2*BN wide, a distinct config space). block_n/block_k
    # (the launch-pinned quant block) gate descriptor-box legality and the K tile — two checkpoints
    # at one shape with different blocks must not share a winner.
    ["N", "K", "m_bit_length", "GATE", "block_n", "block_k"],
    n_trials=100,
    cold_banks=gemm_cold_banks,
    path_anchor_axes=(*PATH_ANCHOR_AXES, "SPLIT_K"),
    # 2D outputs are fully written (no sentinel/padding contract), so the numerics veto is safe
    finite_check_args=("C", "Cs"),
    # WS compile guard + descriptor TMA-box limits (256/dim) + shared-memory fit (the big
    # TMA prefill tiles reach the smem ceiling; BM256 BN256 OOMs). The gate|up stack reads via the
    # pointer arm (a contiguous descriptor box can't span the N-apart gate/up rows), so prune the
    # B-descriptor configs under GATE. The implicit dot_scaled arm (UE8M0 As, native-M tile)
    # carries the sm_10x scaled-MMA width cap — GATE at BN=256 would emit a width-512 trap.
    prune_configs_by={
        "early_config_prune": compose_pruners(
            group_size_m_pruner(),
            fp8_dot_warp_pruner(),
            warp_spec_compile_guard_pruner(),
            matched_memory_modes_pruner(),
            descriptor_support_pruner(),
            exact_memory_pruner(
                block_dynamic_2d_smem,
                fp8_dot_tmem,
                fallback=smem_pruner("block_k", pointer_ws_extra_stage=True),
            ),
            persistent_tmem_pruner(),
            block_dynamic_mma_width_pruner(),
            block_dynamic_2d_warp_spec_pruner(),
            int_split_k_pruner("M", BLOCK_FP8_SPLIT_K_MAX_M, block_k_arg="block_k"),
        )
    },
)
@triton.jit
def w8a8_block_dynamic_fp8_matmul_kernel(
    A,  # (M, K) E4M3 activations (pre-quantized once by the wrapper)
    ADescriptor,  # host TMA descriptor over A (M, K), box (BLOCK_SIZE_M, block_k); read iff A_MEMORY_MODE != "pointer"
    As,  # (M, K // block_k) per-row, per-K-block activation scales (fp32 or uint8/UE8M0)
    B,  # (N, K) FP8 weights
    BDescriptor,  # host TMA descriptor over B (N, K), box (BLOCK_SIZE_N, block_k); read iff B_MEMORY_MODE != "pointer"
    Bs,  # (N // block_n, K // block_k) weight scales (fp32 or uint8/UE8M0)
    C,  # (M, N) output
    Bias,  # (E, N_out) per-expert output bias, N_out = 2N under GATE; read iff not None
    PreAct,  # (rows, 2N) gated pre-activation, written iff not None (the GLU backward's Z)
    Partials,  # (SPLIT_K_MAX, tiles, BM, n_width) fp32 split-K partial sums; read iff SPLIT_K > 1
    TileCounters,  # (tiles,) int32 split-K arrival counters, zero between launches; read iff SPLIT_K > 1
    # Shape
    M,
    N,
    K,
    m_bit_length,  # autotune key only (log2 M bucket); unused in body
    # Strides
    stride_a_m,
    stride_a_k,
    stride_as_m,
    stride_as_k,  # activation-scale group-axis stride: 1 for a row-major (M, K//block_k) grid,
    # but a real stride when the caller hands in a transposed view (the weight side has carried
    # both strides all along; this is the activation side catching up)
    stride_b_k,
    stride_b_n,
    stride_bs_k,
    stride_bs_n,
    stride_c_m,
    stride_c_n,
    stride_bias_e,
    stride_bias_n,
    stride_pa_m,
    stride_pa_n,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    # Weight-quantization blocks (the caller's block_size); block_k is also the K tile
    # (the activation scale groups are per block_k)
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    A_MEMORY_MODE: tl.constexpr = "pointer",
    B_MEMORY_MODE: tl.constexpr = "pointer",
    SWAP_AB: tl.constexpr = False,
    WARP_SPEC: tl.constexpr = False,
    # output-tile pipeline: "k_loop" = one tile per program, WS on the K loop; "tile_loop" /
    # "flattened" = a persistent loop over output tiles, warp-specialized across tiles so one
    # tile's epilogue overlaps the next tile's MMA (the grouped kernels' PIPELINE axis)
    PIPELINE: tl.constexpr = "k_loop",
    GROUP_SIZE_M: tl.constexpr = None,
    # decode split-K: K split across SPLIT_K programs per output tile (grid axis 2), reduced in-kernel
    SPLIT_K: tl.constexpr = 1,
    # Dense gate|up fusion: B is the (2N, K) gate|up stack, C the [M, N] GLU output (bf16 — the
    # requant output formats live on the MX kernel). Every arm folds out at compile time when
    # GATE=False (the plain dense GEMM, unchanged).
    GATE: tl.constexpr = False,
    ACT_FN: tl.constexpr = "silu",
    SWIGLU_ALPHA: tl.constexpr = None,
    SWIGLU_LIMIT: tl.constexpr = None,
    SIMULATE_UNFUSED: tl.constexpr = False,
    INTERMEDIATE_DTYPE: tl.constexpr = tl.bfloat16,
    PDL: tl.constexpr = False,
):
    """Block-scale FP8 GEMM kernel.

    Computes ``C = A @ B.T``. Activations arrive pre-quantized (one pass in the
    wrapper — the inline per-N-tile quant would repeat N//BN times per element; see the
    grouped kernels). 2D grid with swizzle for L2 cache locality on B.

    Two operand-feed regimes, tuner-routed (see the decorator): explicit pointers, or
    host-TMA descriptors on both operands. Under the descriptor modes the natural
    orientation loads the ``(BN, BK)`` weight box and transposes it once (in
    ``load_weight_tile``) to the same K-major rhs the pointer arm builds — no ``SWAP_AB``
    (that trans is race-free only under ``WARP_SPEC``). ``SWAP_AB`` remains an
    independent pointer-arm orientation knob (weight tile in the MMA M dim, activation
    loaded transposed via strides); it is implemented but not currently emitted.

    UE8M0 scales (activations quantized to power-of-two, weights UE8M0) on a native-M tile
    (the MMA M operand is 128-wide: BLOCK_SIZE_M no-swap, BLOCK_SIZE_N swapped) fold the
    128-group scales into a tcgen05 ``dot_scaled`` MMA — see ``block_dynamic_dot``. fp32
    scales, or a narrow M tile (decode), keep the plain ``tl.dot`` + software rescale.
    """
    if PDL:
        gdc_wait()
    USE_DOT_SCALED: tl.constexpr = (As.dtype.element_ty == tl.uint8) and (
        (BLOCK_SIZE_N if SWAP_AB else BLOCK_SIZE_M) >= 128
    )
    tile_start, tile_end, tile_step = output_tile_range(M, N, BLOCK_SIZE_M, BLOCK_SIZE_N, PIPELINE != "k_loop")
    for tile_id in tl.range(
        tile_start,
        tile_end,
        tile_step,
        flatten=PIPELINE == "flattened",
        warp_specialize=WARP_SPEC and PIPELINE != "k_loop",
    ):
        pid_m, pid_n, offs_am, offs_bn, offs_k = swizzle_offsets(
            M, N, BLOCK_SIZE_M, BLOCK_SIZE_N, block_k, GATE=GATE, tile_id=tile_id, GROUP_SIZE_M=GROUP_SIZE_M
        )
        # Scale pointers index off AFFINE row/col offsets + a bounds mask; the %-wrapped forms
        # (offs_am/offs_bn from swizzle_offsets) drive ONLY the pointer arm's operand tiles
        # (token replication at decode). Keeping scales affine avoids the non-affine gather
        # the wrap induces (~460us / 18pp at prefill).
        n_width: tl.constexpr = 2 * BLOCK_SIZE_N if GATE else BLOCK_SIZE_N
        n_rows = 2 * N if GATE else N
        offs_am_lin = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_bn_lin = pid_n * n_width + tl.arange(0, n_width)
        as_ptrs = As + offs_am_lin * stride_as_m
        as_mask = offs_am_lin < M
        bs_mask = offs_bn_lin < n_rows
        a_descriptor = operand_tile_descriptor(
            ADescriptor, A, M, K, stride_a_m, stride_a_k, BLOCK_SIZE_M, block_k, A_MEMORY_MODE
        )
        b_descriptor = operand_tile_descriptor(
            BDescriptor,
            B,
            N,
            K,
            stride_b_n,
            stride_b_k,
            BLOCK_SIZE_N,
            block_k,
            B_MEMORY_MODE,
            GATE,
        )
        # Explicit operand-tile pointers on the pointer arm; a scalar placeholder on a descriptor
        # arm (which reads its box via the descriptor — the [BM,BK]/[BK,BN] index tensor would stay
        # live across the K-loop for nothing and spill registers, ~460us / 20pp MFU at wide-N prefill).
        # Under GATE the weight is the interleaved (2N, K) gate|up tile (matmul_weight_ptrs), and its
        # per-weight-row block scale is a 2*BN gather (``weight_scale_rows``) — the block_dynamic_dot
        # broadcast then folds it per row exactly as in the dense case.
        a_ptrs = operand_tile_ptrs(A, offs_am, offs_k, stride_a_m, stride_a_k, A_MEMORY_MODE, not SWAP_AB)
        b_ptrs = matmul_weight_ptrs(B, offs_bn, offs_k, stride_b_n, stride_b_k, B_MEMORY_MODE, SWAP_AB)
        # the scale-index gather decouples the tile from the scale grid: a wide tile spans several
        # scale columns, a narrow one shares a column
        bs_ptrs = Bs + weight_scale_rows(offs_bn_lin, block_n, GATE) * stride_bs_n
        accumulator = acc_init("dot", BLOCK_SIZE_M, n_width, SWAP_AB)
        split = tl.program_id(2) if SPLIT_K > 1 else 0
        a_ptrs += split * block_k * stride_a_k
        b_ptrs += split * block_k * stride_b_k
        as_ptrs += split * stride_as_k
        bs_ptrs += split * stride_bs_k

        for k in tl.range(split, tl.cdiv(K, block_k), SPLIT_K, warp_specialize=WARP_SPEC and PIPELINE == "k_loop"):
            a, a_s = load_act_block_dynamic(
                a_ptrs,
                as_ptrs,
                None,
                as_mask,
                a_descriptor,
                pid_m * BLOCK_SIZE_M,
                k * block_k,
                0,
                0,
                A_MEMORY_MODE,
                False,
                False,
                SWAP_AB,
            )
            b, b_s = load_weight_block_dynamic(
                b_ptrs,
                b_descriptor,
                bs_ptrs,
                bs_mask,
                0,
                0,
                pid_n * n_width,
                k * block_k,
                0,
                0,
                GATE,
                False,
                B_MEMORY_MODE,
                SWAP_AB,
                BLOCK_SIZE_N,
                block_k,
            )
            accumulator = block_dynamic_dot(
                accumulator,
                a,
                a_s,
                b,
                b_s,
                block_k,
                SWAP_AB,
                USE_DOT_SCALED,
                False,
                B_SCALE_UNIFORM=not GATE and block_n % BLOCK_SIZE_N == 0,
                B_SCALE_GROUPS=BLOCK_SIZE_N // block_n if not GATE and BLOCK_SIZE_N % block_n == 0 else 1,
            )
            a_ptrs, as_ptrs, b_ptrs, bs_ptrs, _, _ = advance_ptrs(
                a_ptrs,
                as_ptrs,
                b_ptrs,
                bs_ptrs,
                b_ptrs,
                bs_ptrs,
                SPLIT_K * block_k * stride_a_k,
                SPLIT_K * stride_as_k,
                SPLIT_K * block_k * stride_b_k,
                SPLIT_K * stride_bs_k,
                A_MEMORY_MODE,
                B_MEMORY_MODE,
                True,
                True,
                False,
            )

        if PDL and PIPELINE == "k_loop":
            gdc_launch_dependents()
        if SPLIT_K > 1:
            accumulator, last = split_k_reduce(
                accumulator,
                Partials,
                TileCounters,
                tile_id,
                tl.num_programs(0) * tl.num_programs(1),
                BLOCK_SIZE_M,
                n_width,
                SPLIT_K,
            )
        else:
            last = True
        if last:
            if GATE:
                gemm_epilogue(
                    C,
                    None,
                    accumulator,
                    offs_am_lin,
                    pid_n,
                    pid_m,
                    as_mask,
                    stride_c_m,
                    stride_c_n,
                    0,
                    0,
                    BLOCK_SIZE_M,
                    BLOCK_SIZE_N,
                    GATE,
                    None,
                    block_k,
                    ACT_FN,
                    SWIGLU_ALPHA,
                    SWIGLU_LIMIT,
                    SIMULATE_UNFUSED,
                    INTERMEDIATE_DTYPE,
                    COMPUTE_MODE="dot",
                    SWAP_AB=SWAP_AB,
                    N_COLS=N,
                    Bias=Bias,
                    stride_bias_e=stride_bias_e,
                    stride_bias_n=stride_bias_n,
                    PreAct=PreAct,
                    stride_pa_m=stride_pa_m,
                    stride_pa_n=stride_pa_n,
                )
            else:
                accumulator = add_bias(
                    accumulator,
                    Bias,
                    stride_bias_e,
                    stride_bias_n,
                    0,
                    pid_n,
                    BLOCK_SIZE_N,
                    N,
                    SWAP_AB,
                )
                store_masked_oriented(
                    C,
                    accumulator,
                    pid_m,
                    pid_n,
                    M,
                    N,
                    stride_c_m,
                    stride_c_n,
                    BLOCK_SIZE_M,
                    BLOCK_SIZE_N,
                    SWAP_AB,
                )
    if PDL and PIPELINE != "k_loop":
        gdc_launch_dependents()


def _tensor_2d_configs():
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
    return configs + pipeline_autotuning_configs(_pipeline_seeds(configs), ("tile_loop", "flattened"))


@bayesian_autotune(
    # tune_block_m mirrors the block-dynamic kernel (adaptive BM=128 cost it 17% at prefill), and
    # so do the two memory regimes: pointer loads for decode / short K, host-TMA on both operands
    # to feed the big prefill tiles. The K tile is free here (no scale block pins it).
    _tensor_2d_configs(),
    # GATE keys the gate|up arm separately (its stacked dot is 2*BN wide, a distinct config space).
    ["N", "K", "m_bit_length", "GATE"],
    n_trials=100,
    cold_banks=gemm_cold_banks,
    path_anchor_axes=PATH_ANCHOR_AXES,
    # 2D outputs are fully written (no sentinel/padding contract), so the numerics veto is safe
    finite_check_args=("C", "Cs"),
    # block_k is a tuned axis and the loop below is maskless — veto non-dividing BKs;
    # WS is a pure perf axis here (non-WS is the validated state), compile-guarded.
    prune_configs_by={
        "early_config_prune": compose_pruners(
            group_size_m_pruner(),
            fp8_dot_warp_pruner(),
            block_within_dim_pruner("K"),
            warp_spec_compile_guard_pruner(),
            warp_spec_memory_mode_pruner(),
            matched_memory_modes_pruner(),
            swap_decode_scope_pruner(),
            native_mma_m_pruner(),
            descriptor_support_pruner(),
            exact_memory_pruner(fp8_dot_smem, fp8_dot_tmem, fallback=smem_pruner(raw_a_staged=True)),
        )
    },
)
@triton.jit
def w8a8_tensor_dynamic_fp8_matmul_kernel(
    A,  # (M, K) pre-quantized FP8 activations
    ADescriptor,  # host TMA descriptor over A (M, K), box (BM, BK); read iff A_MEMORY_MODE != "pointer"
    As,  # (M,) per-token activation scales, or one calibrated (static) scale (stride_as_m 0)
    B,  # (N, K) FP8 weights
    BDescriptor,  # host TMA descriptor over B (N, K), box ((2|1)*BN, BK); read iff B_MEMORY_MODE != "pointer"
    Bs,  # (N, 1) row-wise weight scales, or one per-tensor scale (stride_bs_n 0)
    C,  # (M, N) output
    Bias,  # (E, N_out) per-expert output bias, N_out = 2N under GATE; read iff not None
    PreAct,  # (rows, 2N) gated pre-activation, written iff not None (the GLU backward's Z)
    # Shape
    M,
    N,
    K,
    m_bit_length,  # autotune key only (log2 M bucket); unused in body
    # Strides
    stride_a_m,
    stride_a_k,
    stride_as_m,
    stride_b_k,
    stride_b_n,
    stride_bs_n,
    stride_c_m,
    stride_c_n,
    stride_bias_e,
    stride_bias_n,
    stride_pa_m,
    stride_pa_n,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    A_MEMORY_MODE: tl.constexpr = "pointer",
    B_MEMORY_MODE: tl.constexpr = "pointer",
    SWAP_AB: tl.constexpr = False,
    WARP_SPEC: tl.constexpr = False,
    PIPELINE: tl.constexpr = "k_loop",
    GROUP_SIZE_M: tl.constexpr = None,
    # Dense gate|up fusion: B is the (2N, K) gate|up stack, C the [M, N] GLU output. Every arm
    # folds out at compile time when GATE=False (the plain dense GEMM, unchanged).
    GATE: tl.constexpr = False,
    ACT_FN: tl.constexpr = "silu",
    SWIGLU_ALPHA: tl.constexpr = None,
    SWIGLU_LIMIT: tl.constexpr = None,
    SIMULATE_UNFUSED: tl.constexpr = False,
    INTERMEDIATE_DTYPE: tl.constexpr = tl.bfloat16,
    PDL: tl.constexpr = False,
):
    """Tensor-scale / row-wise FP8 GEMM kernel.

    Computes ``C = A @ B.T`` with one activation scale per row and a weight scale constant
    along K — one for the full matrix, or one per output row — both folded after the loop.
    Uses a 2D grid with swizzle for L2 cache locality on B tiles.

    ``SWAP_AB`` (decode, BM=1): the weight's output rows fill the MMA M dim and the single token
    is padded to the N=16 atom; the accumulator collapses back to ``[1, (2|1)*BN]`` before the
    scales, so everything after the loop is the unswapped path.
    """
    if PDL:
        gdc_wait()
    n_width: tl.constexpr = 2 * BLOCK_SIZE_N if GATE else BLOCK_SIZE_N
    # persistent under an output-tile PIPELINE: one tile's epilogue overlaps the next tile's MMA
    tile_start, tile_end, tile_step = output_tile_range(M, N, BLOCK_SIZE_M, BLOCK_SIZE_N, PIPELINE != "k_loop")
    for tile_id in tl.range(
        tile_start,
        tile_end,
        tile_step,
        flatten=PIPELINE == "flattened",
        warp_specialize=WARP_SPEC and PIPELINE != "k_loop",
    ):
        pid_m, pid_n, offs_am, offs_bn, offs_k = swizzle_offsets(
            M, N, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, GATE=GATE, tile_id=tile_id, GROUP_SIZE_M=GROUP_SIZE_M
        )
        a_descriptor = operand_tile_descriptor(
            ADescriptor, A, M, K, stride_a_m, stride_a_k, BLOCK_SIZE_M, BLOCK_SIZE_K, A_MEMORY_MODE
        )
        b_descriptor = operand_tile_descriptor(
            BDescriptor,
            B,
            N,
            K,
            stride_b_n,
            stride_b_k,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            B_MEMORY_MODE,
            GATE,
        )
        a_ptrs = operand_tile_ptrs(A, offs_am, offs_k, stride_a_m, stride_a_k, A_MEMORY_MODE, not SWAP_AB)
        # Under GATE the weight is the stacked (2N, K) gate|up tile; its scales (per tensor, or per
        # stacked row) are applied with the per-row act scale before the GLU split.
        b_ptrs = matmul_weight_ptrs(B, offs_bn, offs_k, stride_b_n, stride_b_k, B_MEMORY_MODE, SWAP_AB)

        a_s = tl.load(As + offs_am * stride_as_m, mask=offs_am < M, other=0.0)

        # Accumulate raw dot products, apply scales once after the loop.
        accumulator = acc_init("dot", BLOCK_SIZE_M, n_width, SWAP_AB)
        for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K), warp_specialize=WARP_SPEC and PIPELINE == "k_loop"):
            a, _as = load_act_plain(
                a_ptrs, a_descriptor, pid_m * BLOCK_SIZE_M, k * BLOCK_SIZE_K, None, 0, A_MEMORY_MODE, False
            )
            b, _bs = load_weight_plain(
                b_ptrs,
                b_descriptor,
                0,
                pid_n * n_width,
                k * BLOCK_SIZE_K,
                GATE,
                False,
                B_MEMORY_MODE,
                SWAP_AB,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
            )
            accumulator = accumulator + fp8_dot(a, b, SWAP_AB, BLOCK_SIZE_K)
            a_ptrs, _asp, b_ptrs, _bsp, _, _ = advance_ptrs(
                a_ptrs,
                a_ptrs,
                b_ptrs,
                b_ptrs,
                b_ptrs,
                b_ptrs,
                BLOCK_SIZE_K * stride_a_k,
                0,
                BLOCK_SIZE_K * stride_b_k,
                0,
                A_MEMORY_MODE,
                B_MEMORY_MODE,
                False,
                False,
                False,
            )

        accumulator = acc_finalize(accumulator, "dot", n_width, SWAP_AB)
        accumulator = apply_row_scale(accumulator * a_s[:, None], Bs, offs_bn, stride_bs_n)
        if PDL and PIPELINE == "k_loop":
            gdc_launch_dependents()

        if GATE:
            out_row = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            gemm_epilogue(
                C,
                None,
                accumulator,
                out_row,
                pid_n,
                pid_m,
                out_row < M,
                stride_c_m,
                stride_c_n,
                0,
                0,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
                GATE,
                None,
                BLOCK_SIZE_K,
                ACT_FN,
                SWIGLU_ALPHA,
                SWIGLU_LIMIT,
                SIMULATE_UNFUSED,
                INTERMEDIATE_DTYPE,
                COMPUTE_MODE="dot",
                N_COLS=N,
                Bias=Bias,
                stride_bias_e=stride_bias_e,
                stride_bias_n=stride_bias_n,
                PreAct=PreAct,
                stride_pa_m=stride_pa_m,
                stride_pa_n=stride_pa_n,
            )
        else:
            accumulator = add_bias(
                accumulator,
                Bias,
                stride_bias_e,
                stride_bias_n,
                0,
                pid_n,
                BLOCK_SIZE_N,
                N,
                False,
            )
            store_masked(
                C,
                accumulator,
                pid_m,
                pid_n,
                M,
                N,
                stride_c_m,
                stride_c_n,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
            )
    if PDL and PIPELINE != "k_loop":
        gdc_launch_dependents()


@bayesian_autotune(
    # tune_block_m + tune_block_n + WARP_SPEC + host-TMA memory modes mirror the block-dynamic
    # kernel above (same 2D swizzle loop physics). Both A/B memory axes are emitted and the tuner
    # routes descriptor vs pointer per (N, K, M) key; the A descriptor is read only on the offline
    # (pre-quantized fp8 A) arm — descriptor_needs_prequant_pruner keeps the M<threshold inline arm
    # pointer-only. The N tile is decoupled from the scale granularity.
    get_accelerator_autotuning_configs(
        group_sizes_m=DENSE_GROUP_SIZES_M,
        warp_spec=True,
        tune_block_m=True,
        tune_block_n=True,
        a_memory_modes=("descriptor", "pointer"),
        b_memory_modes=("descriptor", "pointer"),
        pre_hook=rebind_bd_descriptors,
    ),
    # GATE keys the gate|up arm separately (its stacked dot is 2*BN wide, a distinct config space);
    # block_n/block_k (the launch-pinned quant block) gate descriptor-box legality and the K tile.
    ["N", "K", "m_bit_length", "GATE", "block_n", "block_k"],
    n_trials=100,
    cold_banks=gemm_cold_banks,
    path_anchor_axes=PATH_ANCHOR_AXES,
    # 2D outputs are fully written (no sentinel/padding contract), so the numerics veto is safe
    finite_check_args=("C", "Cs"),
    # The gate|up stack reads via the pointer arm (a contiguous descriptor box can't span the
    # N-apart gate/up rows), so prune the B-descriptor configs under GATE.
    prune_configs_by={
        "early_config_prune": compose_pruners(
            group_size_m_pruner(),
            fp8_dot_warp_pruner(),
            warp_spec_compile_guard_pruner(),
            descriptor_needs_prequant_pruner(),
            matched_memory_modes_pruner(),
            descriptor_support_pruner(),
            smem_pruner("block_k"),
        )
    },
)
@triton.jit
def w8a8_block_static_fp8_matmul_kernel(
    A,  # (M, K) E4M3 activations (pre-quantized against the static scale by the wrapper)
    ADescriptor,  # host TMA descriptor over A (M, K), box (BM, block_k); read iff A_MEMORY_MODE != "pointer"
    As,  # scalar — static per-tensor activation scale (calibration-time)
    B,  # (N, K) FP8 weights
    BDescriptor,  # host TMA descriptor over B (N, K), box (BN, block_k); read iff B_MEMORY_MODE != "pointer"
    Bs,  # (N // block_n, K // block_k) weight scales (fp32 or uint8/UE8M0)
    C,  # (M, N) output
    Bias,  # (E, N_out) per-expert output bias, N_out = 2N under GATE; read iff not None
    PreAct,  # (rows, 2N) gated pre-activation, written iff not None (the GLU backward's Z)
    # Shape
    M,
    N,
    K,
    m_bit_length,  # autotune key only (log2 M bucket); unused in body
    # Strides
    stride_a_m,
    stride_a_k,
    stride_b_k,
    stride_b_n,
    stride_bs_k,
    stride_bs_n,
    stride_c_m,
    stride_c_n,
    stride_bias_e,
    stride_bias_n,
    stride_pa_m,
    stride_pa_n,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    # Weight-quantization blocks (see the block-dynamic kernel)
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    A_MEMORY_MODE: tl.constexpr = "pointer",
    B_MEMORY_MODE: tl.constexpr = "pointer",
    WARP_SPEC: tl.constexpr = False,
    GROUP_SIZE_M: tl.constexpr = None,
    # Dense gate|up fusion: B is the (2N, K) gate|up stack, C the [M, N] GLU output. Every arm
    # folds out at compile time when GATE=False (the plain dense GEMM, unchanged).
    GATE: tl.constexpr = False,
    ACT_FN: tl.constexpr = "silu",
    SWIGLU_ALPHA: tl.constexpr = None,
    SWIGLU_LIMIT: tl.constexpr = None,
    SIMULATE_UNFUSED: tl.constexpr = False,
    INTERMEDIATE_DTYPE: tl.constexpr = tl.bfloat16,
    PDL: tl.constexpr = False,
):
    """Block-scale FP8 GEMM with static (per-tensor) activation scale.

    ``A`` arrives pre-quantized (one elementwise ``(A / As).to(fp8)`` pass in the
    wrapper — an inline division would repeat per N-tile). Per-block weight scales apply
    per-K-tile during accumulation; the scalar activation scale is applied once at
    the end.
    """
    if PDL:
        gdc_wait()
    n_width: tl.constexpr = 2 * BLOCK_SIZE_N if GATE else BLOCK_SIZE_N
    n_rows = 2 * N if GATE else N
    pid_m, pid_n, offs_am, offs_bn, offs_k = swizzle_offsets(
        M, N, BLOCK_SIZE_M, BLOCK_SIZE_N, block_k, GATE=GATE, GROUP_SIZE_M=GROUP_SIZE_M
    )
    a_descriptor = operand_tile_descriptor(
        ADescriptor, A, M, K, stride_a_m, stride_a_k, BLOCK_SIZE_M, block_k, A_MEMORY_MODE
    )
    b_descriptor = operand_tile_descriptor(
        BDescriptor,
        B,
        N,
        K,
        stride_b_n,
        stride_b_k,
        BLOCK_SIZE_N,
        block_k,
        B_MEMORY_MODE,
        GATE,
    )
    a_ptrs = operand_tile_ptrs(A, offs_am, offs_k, stride_a_m, stride_a_k, A_MEMORY_MODE, True)
    # Weight-scale index off the AFFINE column offset + a bounds mask (the %-wrapped offs_bn
    # from swizzle_offsets drives only the pointer operand tile); an affine gather avoids the
    # non-affine scale read the wrap induces, matching the block-dynamic kernel above.
    b_ptrs = matmul_weight_ptrs(B, offs_bn, offs_k, stride_b_n, stride_b_k, B_MEMORY_MODE)
    offs_bn_lin = pid_n * n_width + tl.arange(0, n_width)
    bs_ptrs = Bs + weight_scale_rows(offs_bn_lin, block_n, GATE) * stride_bs_n
    bs_mask = offs_bn_lin < n_rows
    a_s_static = tl.load(As)

    accumulator = acc_init("dot", BLOCK_SIZE_M, n_width, False)
    for k in tl.range(0, tl.cdiv(K, block_k), warp_specialize=WARP_SPEC):
        a, _as = load_act_static(
            a_ptrs,
            a_descriptor,
            pid_m * BLOCK_SIZE_M,
            k * block_k,
            None,
            0,
            a_s_static,
            A_MEMORY_MODE,
            False,
        )
        b, b_s = load_weight_static(
            b_ptrs,
            b_descriptor,
            bs_ptrs,
            bs_mask,
            0,
            0,
            pid_n * n_width,
            k * block_k,
            0,
            0,
            GATE,
            False,
            B_MEMORY_MODE,
            False,
            BLOCK_SIZE_N,
            block_k,
        )
        accumulator = static_dot(accumulator, a, b, b_s, False, block_k, False)
        a_ptrs, _asp, b_ptrs, bs_ptrs, _, _ = advance_ptrs(
            a_ptrs,
            a_ptrs,
            b_ptrs,
            bs_ptrs,
            b_ptrs,
            bs_ptrs,
            block_k * stride_a_k,
            0,
            block_k * stride_b_k,
            stride_bs_k,
            A_MEMORY_MODE,
            B_MEMORY_MODE,
            False,
            True,
            False,
        )
    if PDL:
        gdc_launch_dependents()

    accumulator = accumulator * a_s_static
    if GATE:
        out_row = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        gemm_epilogue(
            C,
            None,
            accumulator,
            out_row,
            pid_n,
            pid_m,
            out_row < M,
            stride_c_m,
            stride_c_n,
            0,
            0,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            GATE,
            None,
            block_k,
            ACT_FN,
            SWIGLU_ALPHA,
            SWIGLU_LIMIT,
            SIMULATE_UNFUSED,
            INTERMEDIATE_DTYPE,
            COMPUTE_MODE="dot",
            N_COLS=N,
            Bias=Bias,
            stride_bias_e=stride_bias_e,
            stride_bias_n=stride_bias_n,
            PreAct=PreAct,
            stride_pa_m=stride_pa_m,
            stride_pa_n=stride_pa_n,
        )
    else:
        accumulator = add_bias(
            accumulator,
            Bias,
            stride_bias_e,
            stride_bias_n,
            0,
            pid_n,
            BLOCK_SIZE_N,
            N,
            False,
        )
        store_masked(
            C,
            accumulator,
            pid_m,
            pid_n,
            M,
            N,
            stride_c_m,
            stride_c_n,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
        )


_SPLIT_K_WORKSPACES: dict = {}


@functools.cache
def _split_k_pool():
    return torch.cuda.MemPool()


def split_k_workspace(device: torch.device, partials_numel: int, counters_numel: int, zero_counters: bool = True):
    """FP32 partials and INT32 arrival counters for ``split_k_reduce``. Each tile's last arrival re-zeroes its
    counter, so
    eager launches reuse one pair per (device, stream), zeroed once at creation and grown when a launch needs more: the
    stream orders the launches sharing it (the caching allocator also reuses a replaced pair in stream order), and a
    concurrent stream has its own pair. Graph capture gets private scratch whose counters are zeroed on every replay, so
    a graph never shares counters with eager launches or other graphs, whatever stream it is replayed on: by the crowned
    split config's ``pre_hook`` (``zero_split_k_counters``: a memset node only when the graph's config splits), or, with
    ``zero_counters=False``, by a kernel the caller launches before the GEMM (a memset node between two PDL launches
    costs its own time and the overlap). The cached pairs come from their own pool, out of a cudagraph-trees warmup's
    graph pool."""
    cuda = device.type == "cuda"
    if launches_skipped() or (cuda and torch.cuda.is_current_stream_capturing()):
        counters = torch.empty(counters_numel, device=device, dtype=torch.int32)
        counters._unzeroed = zero_counters
        return torch.empty(partials_numel, device=device, dtype=torch.float32), counters
    key = torch.accelerator.current_stream(device)
    pair = _SPLIT_K_WORKSPACES.get(key)
    if pair is None or pair[0].numel() < partials_numel or pair[1].numel() < counters_numel:
        if pair is not None:
            partials_numel, counters_numel = max(partials_numel, pair[0].numel()), max(counters_numel, pair[1].numel())
        with torch.cuda.use_mem_pool(_split_k_pool(), device) if cuda else contextlib.nullcontext():
            pair = _SPLIT_K_WORKSPACES[key] = (
                torch.empty(partials_numel, device=device, dtype=torch.float32),
                torch.zeros(counters_numel, device=device, dtype=torch.int32),
            )
    return pair


def _mx_matmul_configs():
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


@bayesian_autotune(
    # tune_block_m: BLOCK_SIZE_M becomes a config axis, so the tuner sizes the M tile
    # per workload — small at decode, large at prefill.
    # scalar is in the mode set for M=1 decode (attn projection): it avoids the MMA M->16 pad
    # that held MXFP8 attn decode 35% over block-dynamic at identical weight bytes; fp4-scalar
    # is dropped by the pruner (ALU-bound unpack). swap_ab emits the BM=1 swap decode rows,
    # scoped by mx_2d_swap_scope_pruner to E4M3-scale (NVFP4) decode — its ONLY native M=1
    # arm (dot_scaled has no sub-M=128 E4M3 form; scalar is unpack-bound: 60-142µs vs swap's
    # 22-50µs on the GLM attn shape, 2026-08-05). UE8M0 formats keep swap OFF: an 18-cell
    # forced-swap sweep (cudagraph, M3+dsv4 decode) showed swap losing there (M3 attn −38%).
    _mx_matmul_configs(),
    # the MXFP4/MXFP8 split keys itself — the tuner appends every tensor arg's dtype to
    # its cache key (memory and disk);
    # m_bit_length (log2 M bucket) keys the M tile — the winner keeps shifting with M well past the
    # BM ceiling and it is NOT noise: cross-applying configs (N=K=4096) costs +62% at M=128 and +245%
    # at M=4096 (the thin M=128 tile can't saturate the wide GEMM), so don't collapse the buckets.
    # ACTIVATION_FORMAT keys the inline act-quant grid: A stays raw bf16 under every
    # format on the inline-quant path, so the dtype-appended key can't
    # split W4A8 from W4A4 itself. OUTPUT_FORMAT/SWIZZLED_OUT key the requant epilogue
    # explicitly (today the C/Cs dtypes split them incidentally; a descriptor Cs has no
    # dtype token, so don't lean on the append).
    [
        "N",
        "K",
        "m_bit_length",
        "ACTIVATION_FORMAT",
        "SWIZZLED_SCALES",
        "GATE",
        "OUTPUT_FORMAT",
        "SWIZZLED_OUT",
        "LORA_RANK",
        "LORA_SPLIT_K",
    ],
    n_trials=100,
    cold_banks=gemm_cold_banks,
    path_anchor_axes=(*PATH_ANCHOR_AXES, "SPLIT_K", "PERSISTENT"),
    # 2D outputs are fully written (no sentinel/padding contract), so the numerics veto is safe
    finite_check_args=("C", "Cs"),
    # BK-within-K veto (the loop loads are unmasked) + the sm_10x dot_scaled shape guards
    # + scalar restricted to decode-sized M (a BM=1 GEVM at prefill is TPE poison) + the
    # gate|up stack reads via the pointer arm (the descriptor's one contiguous box can't span
    # the N-apart gate/up rows — a (2,N,K) box is a follow-up), so prune descriptor under GATE.
    prune_configs_by={
        "early_config_prune": compose_pruners(
            group_size_m_pruner(),
            gate_stacked_tmem_trap_pruner(),
            swizzled_out_bm_pruner(),
            mx_config_pruner("K"),
            mx_auxiliary_pruner(),
            mx_2d_swap_scope_pruner(),
            mx_2d_dot_scope_pruner(),
            # a BM=1 GEVM reads the weight once per row: 26-74x off the best tile at M=64 (SVDQuant, NVFP4 linear)
            scalar_max_m_pruner("M", max_m=16),
            exact_memory_pruner(mx_dynamic_2d_smem, fallback=smem_pruner()),
            descriptor_support_pruner(),
            swizzled_scale_config_pruner(),
            nvfp4_requant_warps_pruner(),
            warp_spec_compile_guard_pruner(),
            fp4_act_gate_warp_spec_pruner(),
            fp4_activation_unpack_pruner(),
        )
    },
)
@triton.jit
def mx_dynamic_matmul_kernel(
    A,  # (M, K) activations: E4M3 (pre-quantized) or raw bf16/fp16 (quantized inline)
    ADescriptor,  # host TMA descriptor over A (M, K_bytes), box (BM, BK_bytes); read iff A_MEMORY_MODE != "pointer"
    # activation scales: SWIZZLE_32_4_4 (swizzled arm — bulk via ASDescriptor at BM=128, or this pointer for the
    # BM<128 gather) or (M, K // 32) UE8M0 affine
    As,
    ASDescriptor,  # host TMA descriptor over the SWIZZLE_32_4_4 A scales (BM=128 bulk load); read iff SWIZZLED_SCALES
    # (M, rank) SVDQuant BF16 down projection, or (LORA_SPLIT_K, M, rank) FP32 partials; None without SVDQuant
    LoraInput,
    B,  # (N, K) E4M3 (MXFP8) or (N, K // 2) packed E2M1 (MXFP4) weights
    BDescriptor,  # host TMA descriptor over B (N, K_bytes), box (BN, BK_bytes); read iff B_MEMORY_MODE != "pointer"
    # weight scales: SWIZZLE_32_4_4 (swizzled arm — bulk via BSDescriptor at BN=128, or this pointer for the
    # BN<128 gather) or (N, K // SCALE_GROUP_K) affine
    Bs,
    BSDescriptor,  # host TMA descriptor over the SWIZZLE_32_4_4 B scales (BN=128 bulk load); read iff SWIZZLED_SCALES
    LoraWeight,  # (N_out, rank) BF16 SVDQuant up projection; read iff LoraInput is not None
    Partials,  # (SPLIT_K_MAX, tiles, 1, n_width) fp32 split-K partial sums; read iff SPLIT_K > 1
    TileCounters,  # (tiles,) int32 split-K arrival counters, zero between launches; read iff SPLIT_K > 1
    C,  # (M, N) output (the GLU intermediate under GATE)
    Cs,  # (M, N // group) row-major requant output scale — written iff OUTPUT_FORMAT and not SWIZZLED_OUT
    Bias,  # (E, N_out) per-expert output bias, N_out = 2N under GATE; read iff not None
    PreAct,  # (rows, 2N) gated pre-activation, written iff not None (the GLU backward's Z)
    CSDescriptor,  # SWIZZLE_32_4_4 requant-scale descriptor — written iff SWIZZLED_OUT (dummy else), like AS/BS
    # (1,) fp32 NVFP4 activation global g_a — SOLELY normalizes the inline raw-A quant (A/g_a); read iff not None
    AsGlobal,
    # (1,) fp32 NVFP4 WEIGHT global g_b — recovers on the accumulator together with AsGlobal (in-register
    # product); read iff not None
    AsBsGlobal,
    # (1,) fp32 NVFP4 output global (next proj's provided input_scale); normalizes the requant; read iff not None
    CsGlobal,
    # Shape
    M,
    N,
    K,
    m_bit_length,  # autotune key only (log2 M bucket); unused in body
    # Strides
    stride_a_m,
    stride_a_k,
    stride_as_m,
    stride_as_k,  # activation-scale group-axis stride, in GROUPS (see the affine advance below):
    # 1 for the row-major (M, K // SCALE_GROUP_K) grid, a real stride under a transposed view.
    # Dead on the swizzled arm, which re-derives its block offsets instead of walking pointers.
    stride_li_m,  # LoraInput strides (dead without SVDQuant)
    stride_li_r,
    stride_b_k,
    stride_b_n,
    stride_bs_k,
    stride_bs_n,
    stride_lw_n,  # LoraWeight strides (dead without SVDQuant)
    stride_lw_r,
    stride_c_m,
    stride_c_n,
    stride_cs_m,  # requant output-scale strides (dead unless OUTPUT_FORMAT)
    stride_cs_n,
    stride_bias_e,
    stride_bias_n,
    stride_pa_m,
    stride_pa_n,
    stride_as_global,  # expert stride of AsGlobal (0 broadcasts a shared scalar)
    stride_bs_global,  # expert stride of AsBsGlobal (``global_scale_stride``)
    stride_cs_global,  # expert stride of CsGlobal (0 broadcasts a shared scalar)
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    A_MEMORY_MODE: tl.constexpr = "pointer",
    B_MEMORY_MODE: tl.constexpr = "pointer",
    COMPUTE_MODE: tl.constexpr = "dot_scaled",
    ACTIVATION_FORMAT: tl.constexpr = "mxfp8",
    SWAP_AB: tl.constexpr = False,  # swapped decode orientation (BM=1); scoped by mx_2d_swap_scope_pruner
    SWIZZLED_SCALES: tl.constexpr = False,  # scales pre-swizzled (5D weight + matching acts); else affine/inline
    WARP_SPEC: tl.constexpr = False,  # tuner axis; +4% at prefill (guard: num_warps%4, BM>=64)
    # tuner axis: warp-specialize the K loop, or the persistent tile loop ("tile_loop"/"flattened")
    PIPELINE: tl.constexpr = "k_loop",
    PERSISTENT: tl.constexpr = False,  # one program per SM looping over output tiles (persistent native tiles)
    GROUP_SIZE_M: tl.constexpr = None,
    SPLIT_K: tl.constexpr = 1,  # single-token decode: K split across SPLIT_K programs (grid axis 2), reduced in-kernel
    # Dense gate|up fusion: B is the (2N, K) gate|up stack, C the [M, N] GLU output. Every arm
    # folds out at compile time when GATE=False (the plain dense GEMM, unchanged).
    GATE: tl.constexpr = False,
    ACT_FN: tl.constexpr = "silu",
    SWIGLU_ALPHA: tl.constexpr = None,
    SWIGLU_LIMIT: tl.constexpr = None,
    OUTPUT_FORMAT: tl.constexpr = None,
    SWIZZLED_OUT: tl.constexpr = False,  # requant emits Cs in SWIZZLE_32_4_4 (CSDescriptor); single source: wrapper
    SIMULATE_UNFUSED: tl.constexpr = False,
    INTERMEDIATE_DTYPE: tl.constexpr = tl.bfloat16,
    LORA_RANK: tl.constexpr = 0,  # SVDQuant low-rank correction rank (0 without SVDQuant)
    LORA_SPLIT_K: tl.constexpr = 1,  # FP32 LoraInput partials the epilogue sums (decode); 1 for a BF16 LoraInput
    PDL: tl.constexpr = False,
):
    """Unified MXFP4/MXFP8 (W4A8/W8A8; a ``uint8`` ``A`` is packed E2M1 — W4A4) GEMM.

    ``C = A @ B.T``. ``A``'s dtype picks the activation form (compile-time folded):
    pre-quantized E4M3 + UE8M0 group-32 scales (one wrapper pass — the inline
    per-N-tile quant re-ran N//BN times per element, ~2x at prefill) vs raw bf16/fp16
    quantized inline (small M: the GEMM is weight-bandwidth-bound with idle ALU, so
    inline is free and a separate quant kernel only adds latency; both forms are
    bit-exact, same group-32 boundaries). Each operand's format is its dtype (``uint8``
    = packed E2M1, two values per byte; else E4M3). ``COMPUTE_MODE`` picks the MMA:
    ``tl.dot_scaled`` (native M=128 scaled MMA) vs fp8 ``tl.dot`` + per-group software
    rescale (wins at decode; FP4 unpacks E2M1->E4M3 first — lossless). 2D grid with
    swizzle for L2 reuse.
    """
    if PDL:
        gdc_wait()
    # uint8 A = packed-E2M1 activations (W4A4 — the dtype IS the activation format)
    ACT_VALUES_PER_BYTE: tl.constexpr = 2 if A.dtype.element_ty == tl.uint8 else 1
    WEIGHT_VALUES_PER_BYTE: tl.constexpr = 2 if B.dtype.element_ty == tl.uint8 else 1
    n_width: tl.constexpr = 2 * BLOCK_SIZE_N if GATE else BLOCK_SIZE_N
    SCALE_COLS: tl.constexpr = BLOCK_SIZE_K // SCALE_GROUP_K
    tile_start, tile_end, tile_step = output_tile_range(M, N, BLOCK_SIZE_M, BLOCK_SIZE_N, PERSISTENT)
    # Two accumulators of a 256-wide tile and the block scales overflow the 512 tensor-memory columns.
    for tile_id in tl.range(
        tile_start,
        tile_end,
        tile_step,
        flatten=PIPELINE == "flattened",
        warp_specialize=WARP_SPEC and PIPELINE != "k_loop",
        disallow_acc_multi_buffer=PIPELINE != "k_loop" and n_width >= 256,
    ):
        offs_ka = tl.arange(0, BLOCK_SIZE_K // ACT_VALUES_PER_BYTE)
        offs_kb = tl.arange(0, BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE)
        # packed-fp4 weights (WEIGHT_VALUES_PER_BYTE==2) route swizzle_offsets to full L2 grouping
        pid_m, pid_n, offs_am, offs_bn, offs_k = swizzle_offsets(
            M,
            N,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            WEIGHT_VALUES_PER_BYTE,
            GATE=GATE,
            tile_id=tile_id,
            GROUP_SIZE_M=GROUP_SIZE_M,
        )
        # Scales read affine off row/col offsets + bounds masks (the %-wrapped operand offsets would
        # make the scale load a non-affine gather); the SWIZZLED arm reads them via the SA/BS
        # descriptors in the loop instead, so its pointer tiles are dead (base scalars + null masks).
        # (chosen here, not in the helper: Triton 3.6 cannot return None from a jit function)
        if SWIZZLED_SCALES:
            as_ptrs, bs_ptrs, as_mask, bs_mask = As, Bs, None, None
        else:
            as_ptrs, bs_ptrs, as_mask, bs_mask = mx_2d_scale_ptrs(
                As,
                Bs,
                pid_m,
                pid_n,
                M,
                N,
                stride_as_m,
                stride_bs_n,
                stride_bs_k,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
                SCALE_COLS,
                GATE,
            )
        # Operand tiles: activation + the (GATE-stacked-aware) weight, both single leaf calls (the
        # descriptor-vs-pointer and gate|up-stack branches fold inside the leaves). The swap arm
        # loads both naturally — mx_compute reorients at the dot under SWAP_AB, flattening the token tile.
        if SWAP_AB:
            tl.static_assert(BLOCK_SIZE_M == 1, "the mx swap arm flattens the single-token tile")
        a_ptrs = operand_tile_ptrs(A, offs_am, offs_ka, stride_a_m, stride_a_k, A_MEMORY_MODE, True)
        b_ptrs = matmul_weight_ptrs(B, offs_bn, offs_kb, stride_b_n, stride_b_k, B_MEMORY_MODE, SWAP_AB)

        split = tl.program_id(2) if SPLIT_K > 1 else 0
        a_ptrs += split * (BLOCK_SIZE_K // ACT_VALUES_PER_BYTE) * stride_a_k
        b_ptrs += split * (BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE) * stride_b_k
        if not SWIZZLED_SCALES:
            as_ptrs += split * (BLOCK_SIZE_K // SCALE_GROUP_K) * stride_as_k
            bs_ptrs += split * (BLOCK_SIZE_K // SCALE_GROUP_K) * stride_bs_k
        accumulator = acc_init(COMPUTE_MODE if SWAP_AB else "dot", BLOCK_SIZE_M, n_width, SWAP_AB)
        for k in tl.range(split, tl.cdiv(K, BLOCK_SIZE_K), SPLIT_K, warp_specialize=WARP_SPEC and PIPELINE == "k_loop"):
            a, a_s = load_act_mx(
                a_ptrs,
                as_ptrs,
                AsGlobal,
                0,
                None,
                as_mask,
                ADescriptor,
                pid_m * BLOCK_SIZE_M,
                k * (BLOCK_SIZE_K // ACT_VALUES_PER_BYTE),
                ASDescriptor,
                As,
                0,
                0,
                pid_m,
                k,
                M,
                K,
                A_MEMORY_MODE,
                False,
                False,
                SWIZZLED_SCALES,
                BLOCK_SIZE_M,
                BLOCK_SIZE_K,
                SCALE_GROUP_K,
                ACTIVATION_FORMAT,
            )
            b, b_s = load_weight_mx(
                b_ptrs,
                BDescriptor,
                bs_ptrs,
                bs_mask,
                BSDescriptor,
                Bs,
                0,
                pid_n * n_width,
                k * (BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE),
                0,
                0,
                pid_n,
                k,
                N,
                K,
                0,
                stride_bs_n,
                stride_bs_k,
                GATE,
                False,
                False,
                B_MEMORY_MODE,
                SWAP_AB,
                SWIZZLED_SCALES,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
                SCALE_GROUP_K,
                WEIGHT_VALUES_PER_BYTE,
            )
            accumulator = mx_compute(
                accumulator,
                a,
                a_s,
                b,
                b_s,
                COMPUTE_MODE,
                n_width,
                BLOCK_SIZE_K,
                SCALE_GROUP_K,
                SWAP_AB,
            )
            a_ptrs, as_ptrs, b_ptrs, bs_ptrs, _, _ = advance_ptrs(
                a_ptrs,
                as_ptrs,
                b_ptrs,
                bs_ptrs,
                b_ptrs,
                bs_ptrs,
                SPLIT_K * (BLOCK_SIZE_K // ACT_VALUES_PER_BYTE) * stride_a_k,
                SPLIT_K * (BLOCK_SIZE_K // SCALE_GROUP_K) * stride_as_k,
                SPLIT_K * (BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE) * stride_b_k,
                SPLIT_K * (BLOCK_SIZE_K // SCALE_GROUP_K) * stride_bs_k,
                A_MEMORY_MODE,
                B_MEMORY_MODE,
                not SWIZZLED_SCALES,
                (not SWIZZLED_SCALES) and not GATE,
                False,
            )

        # a persistent program still has tiles ahead: releasing on its first would co-schedule the
        # dependents against its remaining main loops, so it releases only at exit
        if PDL and not PERSISTENT:
            gdc_launch_dependents()
        if SPLIT_K > 1:
            # Decode's padded MMA rows are identical; reduce only the real row.
            first = tl.gather(accumulator, tl.full((1, n_width), 0, tl.int32), 0)
            accumulator, last = split_k_reduce(
                first, Partials, TileCounters, tl.program_id(1), tl.num_programs(1), 1, n_width, SPLIT_K
            )
        else:
            last = True
        STORE_M: tl.constexpr = 1 if SPLIT_K > 1 else BLOCK_SIZE_M
        if last:
            # NVFP4 two-level: block e4m3 scales rode through dot_scaled; recover the combined per-tensor
            # one epilogue for both arms: GATE splits+SwiGLUs (+ optional requant), plain casts+stores.
            # affine output rows (swizzle's offs_am is %-wrapped — the store scatters to real rows);
            # N_COLS masks the 2D-dense column tail.
            out_row = pid_m * BLOCK_SIZE_M + tl.arange(0, STORE_M)
            gemm_epilogue(
                C,
                Cs,
                accumulator,
                out_row,
                pid_n,
                pid_m,
                out_row < M,
                stride_c_m,
                stride_c_n,
                stride_cs_m,
                stride_cs_n,
                STORE_M,
                BLOCK_SIZE_N,
                GATE,
                OUTPUT_FORMAT,
                SCALE_GROUP_K,
                ACT_FN,
                SWIGLU_ALPHA,
                SWIGLU_LIMIT,
                SIMULATE_UNFUSED,
                INTERMEDIATE_DTYPE,
                COMPUTE_MODE=COMPUTE_MODE,
                SWAP_AB=False if SPLIT_K > 1 else SWAP_AB,
                N_COLS=N,
                SWIZZLED_OUT=SWIZZLED_OUT,
                CSDescriptor=CSDescriptor,
                CsGlobal=CsGlobal,
                stride_cs_global=stride_cs_global,
                GlobalScale=AsBsGlobal,
                stride_global_e=stride_bs_global,
                GlobalScaleA=AsGlobal,
                stride_global_a=stride_as_global,
                global_row=0,
                Bias=Bias,
                stride_bias_e=stride_bias_e,
                stride_bias_n=stride_bias_n,
                PreAct=PreAct,
                stride_pa_m=stride_pa_m,
                stride_pa_n=stride_pa_n,
                LoraInput=LoraInput,
                LoraWeight=LoraWeight,
                stride_li_m=stride_li_m,
                stride_li_r=stride_li_r,
                stride_lw_n=stride_lw_n,
                stride_lw_r=stride_lw_r,
                LORA_RANK=LORA_RANK,
                LORA_SPLIT_K=LORA_SPLIT_K,
            )


assert all(
    MX_SPLIT_K_MIN_BLOCK_N <= c.kwargs["BLOCK_SIZE_N"] <= MX_SPLIT_K_MAX_BLOCK_N
    for c in mx_dynamic_matmul_kernel.configs
    if c.kwargs.get("SPLIT_K", 1) > 1
), "a split-K config outgrows the partials or counters mx_dynamic_matmul allocates"


@bayesian_autotune(
    # weight-only is a plain bf16 dot (the fp4/fp8 weight is upcast per-group in-loop), tuned like the
    # full-precision kernel — tile + WS — PLUS a host-TMA memory-mode axis on both operands
    # (tuner-routed vs pointers, like mx_dynamic): the descriptor box feeds the wide-N prefill tiles
    # the pointer arm starves; pointer wins decode / short-K. Scales stay affine (pointer) — weight-only
    # never swizzles — so the descriptor covers only the operand values. BK spans any number of
    # groups (the dequant is in-tile), so no BK==group constraint.
    get_accelerator_autotuning_configs(
        group_sizes_m=DENSE_GROUP_SIZES_M,
        tune_block_nk=True,
        swap_ab_prefill=True,
        tune_block_m=True,
        warp_spec=True,
        compute_modes=("dot", "dot_scaled"),
        a_memory_modes=("descriptor", "pointer"),
        b_memory_modes=("descriptor", "pointer"),
        pre_hook=rebind_tiled_descriptors,
    ),
    ["N", "K", "m_bit_length", "GATE"],
    n_trials=100,
    cold_banks=gemm_cold_banks,
    path_anchor_axes=PATH_ANCHOR_AXES,
    # 2D outputs are fully written (no sentinel/padding contract), so the numerics veto is safe
    finite_check_args=("C", "Cs"),
    # WS compile guard + descriptor TMA-box limits (256/dim) + smem fit; the gate|up stack reads via
    # the pointer arm (a contiguous box can't span the N-apart gate/up rows), so prune B-descriptor
    # under GATE.
    prune_configs_by={
        "early_config_prune": compose_pruners(
            group_size_m_pruner(),
            block_within_dim_pruner("K"),
            mx_config_pruner("K", "N"),  # dot_scaled shape gates
            gate_stacked_tmem_trap_pruner(),
            warp_spec_compile_guard_pruner(),
            descriptor_support_pruner(),
            smem_pruner("BLOCK_SIZE_K"),
        )
    },
)
@triton.jit
def mx_weight_only_matmul_2d_kernel(
    A,  # (M, K) raw BF16/FP16 activations — NOT quantized
    ADescriptor,  # host TMA descriptor over A (M, K), box (BM, BK); read iff A_MEMORY_MODE != "pointer"
    AsGlobal,
    B,  # (N, K[/2]) MXFP4/NVFP4 (packed E2M1) / MXFP8 (E4M3) weights; under GATE the (2N, ...) gate|up stack
    BDescriptor,  # host TMA descriptor over B (N, K_bytes), box (BN, BK_bytes); read iff B_MEMORY_MODE != "pointer"
    Bs,  # (N, K // SCALE_GROUP_K) group scales — UE8M0 (MX) or E4M3 (NVFP4)
    BsGlobal,  # scalar fp32 NVFP4 per-tensor global — recovers on the accumulator; read iff not None
    C,  # (M, N) output (GLU intermediate under GATE)
    Bias,  # (E, N_out) per-expert output bias, N_out = 2N under GATE; read iff not None
    PreAct,  # (rows, 2N) gated pre-activation, written iff not None (the GLU backward's Z)
    M,
    N,
    K,
    m_bit_length,  # autotune key only (log2 M bucket)
    stride_a_m,
    stride_a_k,
    stride_as_global,  # expert stride of AsGlobal (0 broadcasts a shared scalar)
    stride_b_n,
    stride_b_k,
    stride_bs_n,
    stride_bs_k,
    stride_bs_global,  # expert stride of BsGlobal (``global_scale_stride``)
    stride_c_m,
    stride_c_n,
    stride_bias_e,
    stride_bias_n,
    stride_pa_m,
    stride_pa_n,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    WEIGHT_VALUES_PER_BYTE: tl.constexpr,
    A_MEMORY_MODE: tl.constexpr = "pointer",
    B_MEMORY_MODE: tl.constexpr = "pointer",
    COMPUTE_MODE: tl.constexpr = "dot",
    SWAP_AB: tl.constexpr = False,
    WARP_SPEC: tl.constexpr = False,
    GROUP_SIZE_M: tl.constexpr = None,
    GATE: tl.constexpr = False,
    ACT_FN: tl.constexpr = "silu",
    SWIGLU_ALPHA: tl.constexpr = None,
    SWIGLU_LIMIT: tl.constexpr = None,
    SIMULATE_UNFUSED: tl.constexpr = False,
    INTERMEDIATE_DTYPE: tl.constexpr = tl.bfloat16,
    PDL: tl.constexpr = False,
):
    """weight-only dense matmul: ``C = A @ B.T`` with a RAW bf16 activation and an MXFP4/MXFP8 weight
    upcast to bf16 in-loop (unpack E2M1->E4M3, per-group group-scale multiply), then a plain bf16
    ``tl.dot``. This is the ``matmul_ogs`` format (fp4/fp8 weight bytes kept in memory, bf16 acts,
    weight upcast in-MMA) — no activation quant, no ``dot_scaled``. Pointer/affine scales only.
    ``GATE`` loads the stacked (2N, K) gate|up weight as one ``[BK, 2*BN]`` dot + applies the GLU."""
    if PDL:
        gdc_wait()
    n_width: tl.constexpr = 2 * BLOCK_SIZE_N if GATE else BLOCK_SIZE_N
    n_rows = 2 * N if GATE else N
    SCALE_COLS: tl.constexpr = BLOCK_SIZE_K // SCALE_GROUP_K
    offs_kb = tl.arange(0, BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE)
    pid_m, pid_n, offs_am, offs_bn, offs_k = swizzle_offsets(
        M, N, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WEIGHT_VALUES_PER_BYTE, GATE=GATE, GROUP_SIZE_M=GROUP_SIZE_M
    )
    # Only the weight scale is needed (bf16 acts carry no scale). Build it N-clamped + UNMASKED
    # (bs_mask=None): valid columns (offs_bn_lin < N) read their real scale; the tail reads a clamped
    # in-bounds scale that the epilogue masks off (N_COLS / store_masked). Dropping the other=0.0
    # bounds mask is what lets the K-loop warp-specialization-lower (the masked load's fill constant
    # is the WS partitioner blocker). GATE routes its stacked gate|up scale through the per-expert
    # leaf, not these ptrs, so this only governs the plain dense arm.
    offs_bn_lin = pid_n * n_width + tl.arange(0, n_width)
    bs_ptrs = Bs + (
        tl.minimum(offs_bn_lin, n_rows - 1)[:, None] * stride_bs_n + tl.arange(0, SCALE_COLS)[None, :] * stride_bs_k
    )
    bs_mask = None
    a_ptrs = operand_tile_ptrs(A, offs_am, offs_k, stride_a_m, stride_a_k, A_MEMORY_MODE, True)
    b_ptrs = matmul_weight_ptrs(B, offs_bn, offs_kb, stride_b_n, stride_b_k, B_MEMORY_MODE, SWAP_AB)

    accumulator = acc_init("dot", BLOCK_SIZE_M, n_width, SWAP_AB)
    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K), warp_specialize=WARP_SPEC):
        # raw bf16 [BM, BK]: pointer tile or the host-TMA box (no scale — the second slot is dead;
        # a distinct name, not `_`, which is already bound pre-loop by mx_2d_scale_ptrs)
        a, a_scale_dead = load_act_plain(
            a_ptrs, ADescriptor, pid_m * BLOCK_SIZE_M, k * BLOCK_SIZE_K, None, 0, A_MEMORY_MODE, False
        )
        b, b_s = load_weight_mx(
            b_ptrs,
            BDescriptor,
            bs_ptrs,
            bs_mask,
            None,
            Bs,
            0,
            pid_n * n_width,
            k * (BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE),
            0,
            0,
            pid_n,
            k,
            N,
            K,
            0,
            stride_bs_n,
            stride_bs_k,
            GATE,
            False,
            False,
            B_MEMORY_MODE,
            SWAP_AB,
            False,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            SCALE_GROUP_K,
            WEIGHT_VALUES_PER_BYTE,
        )
        accumulator = mx_weight_only_compute(
            accumulator, a, b, b_s, COMPUTE_MODE, BLOCK_SIZE_K, n_width, SCALE_GROUP_K, SWAP_AB
        )
        # descriptor arms read by absolute box offset (m/k above); the pointer arms advance here
        a_ptrs += BLOCK_SIZE_K * stride_a_k
        b_ptrs += (BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE) * stride_b_k
        bs_ptrs += SCALE_COLS * stride_bs_k
    if PDL:
        gdc_launch_dependents()

    out_row = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    gemm_epilogue(
        C,
        None,
        accumulator,
        out_row,
        pid_n,
        pid_m,
        out_row < M,
        stride_c_m,
        stride_c_n,
        0,
        0,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        GATE,
        None,
        BLOCK_SIZE_K,
        ACT_FN,
        SWIGLU_ALPHA,
        SWIGLU_LIMIT,
        SIMULATE_UNFUSED,
        INTERMEDIATE_DTYPE,
        COMPUTE_MODE="dot",
        SWAP_AB=SWAP_AB,
        N_COLS=N,
        GlobalScale=BsGlobal,
        stride_global_e=stride_bs_global,
        GlobalScaleA=AsGlobal,
        stride_global_a=stride_as_global,
        Bias=Bias,
        stride_bias_e=stride_bias_e,
        stride_bias_n=stride_bias_n,
        PreAct=PreAct,
        stride_pa_m=stride_pa_m,
        stride_pa_n=stride_pa_n,
    )


@triton.jit
def split_k_reduce(
    acc, Partials, TileCounters, tile, num_tiles, BM: tl.constexpr, BN: tl.constexpr, SPLIT_K: tl.constexpr
):
    """In-kernel split-K reduction for one output tile: store this split's fp32 partial, count the arrival
    (``acq_rel`` at GPU scope, after a CTA barrier so the whole partial is written first) on the tile's zeroed counter,
    and in the last program to arrive sum every split's partial in split order (fixed order: the result does not depend
    on arrival order) and re-zero the counter for the next launch (``split_k_workspace``). Returns ``(acc,
    is_last)``."""
    offs = tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :]
    split = tl.program_id(2)
    tl.store(Partials + (split * num_tiles + tile) * (BM * BN) + offs, acc)
    tl.debug_barrier()
    arrived = tl.atomic_add(TileCounters + tile, 1, sem="acq_rel", scope="gpu")
    last = arrived == SPLIT_K - 1
    if last:
        total = tl.zeros((BM, BN), tl.float32)
        for s in tl.static_range(SPLIT_K):
            total += tl.load(Partials + (s * num_tiles + tile) * (BM * BN) + offs, cache_modifier=".cg")
        acc = total
        tl.store(TileCounters + tile, 0)
    return acc, last


@bayesian_autotune(
    # the MX weight-only kernel's tuning space minus dot_scaled (the scaled MMA takes float formats only): tile + WS +
    # host-TMA memory modes on both operands, scales affine; plus the decode-sized scalar reduce's narrow tiles
    int_scale_mode_configs(
        get_accelerator_autotuning_configs(
            group_sizes_m=DENSE_GROUP_SIZES_M,
            tune_block_nk=True,
            tune_block_m=True,
            warp_spec=True,
            k_slices=(1, 2, 4),
            a_memory_modes=("descriptor", "pointer"),
            b_memory_modes=("descriptor", "pointer"),
            pre_hook=rebind_tiled_descriptors,
        )
        # same branch-axis values as the union grid's BM=16 tiles, so coordinate descent steps BN 32 -> 16 within one
        # basin
        + narrow_dot_autotuning_configs(pre_hook=rebind_tiled_descriptors, WARP_SPEC=False)
        + narrow_dot_autotuning_configs(
            block_ms=(1, 2, 4, 8),
            block_ns=(32, 64),
            pre_hook=rebind_tiled_descriptors,
            WARP_SPEC=False,
            SWAP_AB=True,
        )
        # wide swapped tiles for batch-sized M: the weight rows fill the tcgen05 M axis (INT8 4608x3584, B200: M=64
        # 13.1 -> 11.2us)
        + narrow_dot_autotuning_configs(
            block_ms=(16, 32, 64, 128),
            block_ns=(64, 128),
            pre_hook=rebind_tiled_descriptors,
            WARP_SPEC=False,
            SWAP_AB=True,
        )
        # the same tiles warp-specialized, host TMA on both operands: the loads run in their own partition beside the
        # decode and the MMA (Qwen2.5 AWQ INT4 qkv 4608x3584 M=64, B200, cold weights, graph: 12.9 -> 9.5us)
        + narrow_dot_autotuning_configs(
            memory_modes=("descriptor",),
            block_ms=(16, 32, 64, 128),
            block_ns=(64, 128),
            pre_hook=rebind_tiled_descriptors,
            WARP_SPEC=True,
            SWAP_AB=True,
        )
        + narrow_scalar_autotuning_configs(block_ms=(1, 2, 4))
    ),
    # the width and the scale group decide which tiles fit and compile: part of the key
    ["N", "K", "m_bit_length", "GATE", "INT_BITS", "SCALE_GROUP_K", "ACT_QUANT"],
    n_trials=100,
    cold_banks=gemm_cold_banks,
    path_anchor_axes=PATH_ANCHOR_AXES,
    # the swapped decode wants a deeper K tile than the unswapped one: one slow (swap, BK) sample must not write off the
    # swap (Qwen2.5 AWQ qkv 4608x3584 M=64: swap BK=256 benched at 16-24us, so the 9.8us swap BK=512 crown went
    # unbenched
    # in two tunes and a K-sliced BK=256 tile crowned at 13.2us)
    coupled_axes=(("SWAP_AB", "BLOCK_SIZE_K"),),
    finite_check_args=("C", "Cs"),
    prune_configs_by={
        "early_config_prune": compose_pruners(
            group_size_m_pruner(),
            block_within_dim_pruner("K"),
            int_scale_group_tile_pruner(),
            k_slices_pruner(),
            # the CUDA-core reduce (int_words_dot) beats the BM=16 mma.sync tile up to M=4 (INT4, B200, 4096x4096:
            # M=2 7.7 vs 11.2us, M=4 9.9 vs 11.2us)
            scalar_max_m_pruner("M", max_m=4),
            scalar_block_m_pruner("M"),
            # no split-K configs: only the sub-16 row-tile rule applies
            int_split_k_pruner("M", max_m=0),
            block_m_cap_pruner("M"),
            warp_spec_compile_guard_pruner(),
            int_2d_warp_spec_pruner(),
            descriptor_support_pruner(),
            exact_memory_pruner(weight_only_2d_smem, weight_only_grouped_tmem, fallback=smem_pruner("BLOCK_SIZE_K")),
        )
    },
)
@triton.jit
def int_weight_only_matmul_2d_kernel(
    A,  # (M, K) prepared bf16/fp16, FP8 (W4A8), or INT8 (SmoothQuant) activations
    ADescriptor,  # host TMA descriptor over A (M, K), box (BM, BK); read iff A_MEMORY_MODE != "pointer"
    AsGlobal,  # fp32 calibrated input scale; None for weight-only
    B,  # (N, K // VPW) interleaved uint32 words of VPW = 32 // INT_BITS values; under GATE the (2N, ...) gate|up stack
    BDescriptor,  # host TMA descriptor over B, box (BN, BK // VPW); read iff B_MEMORY_MODE != "pointer"
    Bs,  # (N, K // SCALE_GROUP_K) float group scales
    Bz,  # (N, K // SCALE_GROUP_K) integer zero points; None for a symmetric weight
    BsGlobal,  # fp32 W4A8 second-level weight scale; None otherwise
    C,  # (M, N) output (GLU intermediate under GATE)
    Bias,  # (E, N_out) per-expert output bias, N_out = 2N under GATE; read iff not None
    PreAct,  # (rows, 2N) gated pre-activation, written iff not None (the GLU backward's Z)
    M,
    N,
    K,
    m_bit_length: tl.constexpr,  # ceil(log2 M), also proves when a single row tile covers M
    stride_a_m,
    stride_a_k,
    stride_b_n,
    stride_b_k,
    stride_bs_n,
    stride_bs_k,
    stride_bz_n,
    stride_bz_k,
    stride_c_m,
    stride_c_n,
    stride_bias_e,
    stride_bias_n,
    stride_pa_m,
    stride_pa_n,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    A_MEMORY_MODE: tl.constexpr = "pointer",
    B_MEMORY_MODE: tl.constexpr = "pointer",
    COMPUTE_MODE: tl.constexpr = "dot",
    SCALE_MODE: tl.constexpr = "tile",  # where the group scale lands (int_weight_only_compute)
    SWAP_AB: tl.constexpr = False,
    WARP_SPEC: tl.constexpr = False,
    GATE: tl.constexpr = False,
    ACT_FN: tl.constexpr = "silu",
    SWIGLU_ALPHA: tl.constexpr = None,
    SWIGLU_LIMIT: tl.constexpr = None,
    SIMULATE_UNFUSED: tl.constexpr = False,
    INTERMEDIATE_DTYPE: tl.constexpr = tl.bfloat16,
    INT_BITS: tl.constexpr = 4,
    ACT_QUANT: tl.constexpr = None,  # "fp8" / "int8": A is raw and quantized against AsGlobal on load (decode)
    K_SLICES: tl.constexpr = 1,
    PDL: tl.constexpr = False,
    GROUP_SIZE_M: tl.constexpr = None,
):
    """Integer dense matmul: bf16/fp16 weight-only, calibrated INT4/FP8, or INT8 SmoothQuant.
    ``int_weight_only_compute`` runs the MMA or small-token scalar reduce. ``GATE`` loads the stacked (2N, K)
    gate|up weight as one ``2*BN``-wide tile + applies the GLU."""
    if PDL:
        gdc_wait()
    n_width: tl.constexpr = 2 * BLOCK_SIZE_N if GATE else BLOCK_SIZE_N
    n_rows = 2 * N if GATE else N
    # Wider groups keep the pointer base; int_group_ptrs selects the tile's group.
    SCALE_STEP: tl.constexpr = BLOCK_SIZE_K // SCALE_GROUP_K
    VPW: tl.constexpr = 32 // INT_BITS  # values per uint32 word
    offs_kb = tl.arange(0, BLOCK_SIZE_K // VPW)
    pid_m, pid_n, offs_am, offs_bn, offs_k = swizzle_offsets(
        M,
        N,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        8,
        GATE=GATE,
        SINGLE_M_TILE=BLOCK_SIZE_M >= (1 << m_bit_length),
        GROUP_SIZE_M=GROUP_SIZE_M,
    )
    # N-clamped, unmasked scale and zero-point reads (WS-lowerable); the epilogue masks the tail
    offs_bn_lin = tl.minimum(pid_n * n_width + tl.arange(0, n_width), n_rows - 1)
    offs_sk = tl.arange(0, max(1, SCALE_STEP))
    bs_ptrs = Bs + offs_bn_lin[:, None] * stride_bs_n + offs_sk[None, :] * stride_bs_k
    bz_ptrs = None
    if Bz is not None:
        bz_ptrs = Bz + offs_bn_lin[:, None] * stride_bz_n + offs_sk[None, :] * stride_bz_k
    a_ptrs = operand_tile_ptrs(A, offs_am, offs_k, stride_a_m, stride_a_k, A_MEMORY_MODE, True)
    # output-rows-major for the scalar reduce and the mma.sync tiles (BM < 64), whose rhs stays in registers; K-major
    # for the tcgen05 tiles, whose rhs is staged through shared memory (int_dequant_tile)
    ROWS_MAJOR: tl.constexpr = COMPUTE_MODE == "scalar" or BLOCK_SIZE_M < 64
    b_ptrs = matmul_weight_ptrs(B, offs_bn, offs_kb, stride_b_n, stride_b_k, B_MEMORY_MODE, ROWS_MAJOR)

    # the dtype the MMA multiplies: A's, or the quantized form of a raw A (ACT_QUANT)
    if ACT_QUANT is None:
        A_DTYPE: tl.constexpr = A.dtype.element_ty
    else:
        A_DTYPE: tl.constexpr = tl.int8 if ACT_QUANT == "int8" else tl.float8e4nv
        act_scale = tl.load(AsGlobal)
    accumulator = acc_init(
        "dot", BLOCK_SIZE_M, n_width, False, tl.int32 if A_DTYPE == tl.int8 else tl.float32, K_SLICES
    )
    if SWAP_AB and COMPUTE_MODE == "dot":
        accumulator = tl.trans(accumulator)
    if Bz is None:
        BYTE_ZERO: tl.constexpr = False
    else:
        BYTE_ZERO: tl.constexpr = Bz.dtype.element_ty == tl.uint8 or Bz.dtype.element_ty == tl.int8
    WHOLE_WORD: tl.constexpr = SM10X and SWAP_AB and INT_BITS == 4 and ROWS_MAJOR and BYTE_ZERO
    # zero points run one K step ahead: their narrow per-row read is not one the pipeliner stages, so each step issues
    # the next step's and consumes the previous one's instead of stalling on its own
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    b_z_next = None
    if Bz is not None and not WHOLE_WORD:
        b_z_next = load_weight_int_group(
            int_group_ptrs(bz_ptrs, 0, stride_bz_k, BLOCK_SIZE_K, SCALE_GROUP_K),
            Bz,
            0,
            pid_n,
            0,
            N,
            K,
            0,
            stride_bz_n,
            stride_bz_k,
            GATE,
            False,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            SCALE_GROUP_K,
        )
    for k in tl.range(0, k_tiles, warp_specialize=WARP_SPEC):
        if WHOLE_WORD:
            # Expose the byte load inside this iteration to preserve whole-word MMA ownership; issue before TMA waits.
            b_z = load_weight_int_group(
                int_group_ptrs(bz_ptrs, k, stride_bz_k, BLOCK_SIZE_K, SCALE_GROUP_K),
                Bz,
                0,
                pid_n,
                k,
                N,
                K,
                0,
                stride_bz_n,
                stride_bz_k,
                GATE,
                False,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
                SCALE_GROUP_K,
            )
        else:
            b_z = b_z_next
        a, a_scale_dead = load_act_plain(
            a_ptrs, ADescriptor, pid_m * BLOCK_SIZE_M, k * BLOCK_SIZE_K, None, 0, A_MEMORY_MODE, False
        )
        if ACT_QUANT is not None:
            a = quantize_calibrated_act(a, act_scale, A_DTYPE)
        b, b_s = load_weight_int(
            b_ptrs,
            BDescriptor,
            int_group_ptrs(bs_ptrs, k, stride_bs_k, BLOCK_SIZE_K, SCALE_GROUP_K),
            Bs,
            0,
            pid_n * n_width,
            k * (BLOCK_SIZE_K // VPW),
            0,
            pid_n,
            k,
            N,
            K,
            0,
            stride_bs_n,
            stride_bs_k,
            GATE,
            False,
            B_MEMORY_MODE,
            ROWS_MAJOR,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            SCALE_GROUP_K,
            BITS=INT_BITS,
        )
        if Bz is not None and not WHOLE_WORD:
            k_next = tl.minimum(k + 1, k_tiles - 1)
            b_z_next = load_weight_int_group(
                int_group_ptrs(
                    bz_ptrs + (k_next - k) * SCALE_STEP * stride_bz_k, k_next, stride_bz_k, BLOCK_SIZE_K, SCALE_GROUP_K
                ),
                Bz,
                0,
                pid_n,
                k_next,
                N,
                K,
                0,
                stride_bz_n,
                stride_bz_k,
                GATE,
                False,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
                SCALE_GROUP_K,
            )
        accumulator = int_weight_only_compute(
            accumulator,
            a,
            b,
            b_s,
            b_z,
            BLOCK_SIZE_K,
            n_width,
            SCALE_GROUP_K,
            COMPUTE_MODE,
            ROWS_MAJOR,
            INT_BITS,
            SWAP_AB,
            weight_global=None if BsGlobal is None else tl.load(BsGlobal),
            K_SLICES=K_SLICES,
            SCALE_MODE=SCALE_MODE,
        )
        a_ptrs += BLOCK_SIZE_K * stride_a_k
        b_ptrs += (BLOCK_SIZE_K // VPW) * stride_b_k
        bs_ptrs += SCALE_STEP * stride_bs_k
        if Bz is not None:
            bz_ptrs += SCALE_STEP * stride_bz_k

    if PDL:
        gdc_launch_dependents()
    accumulator = k_slices_sum(accumulator, K_SLICES)
    if SWAP_AB and COMPUTE_MODE == "dot":
        accumulator = tl.trans(accumulator)
    output_scale = BsGlobal
    if A_DTYPE == tl.int8:
        output_scale = Bs + offs_bn_lin * stride_bs_n
    out_row = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    gemm_epilogue(
        C,
        None,
        accumulator,
        out_row,
        pid_n,
        pid_m,
        out_row < M,
        stride_c_m,
        stride_c_n,
        0,
        0,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        GATE,
        None,
        BLOCK_SIZE_K,
        ACT_FN,
        SWIGLU_ALPHA,
        SWIGLU_LIMIT,
        SIMULATE_UNFUSED,
        INTERMEDIATE_DTYPE,
        COMPUTE_MODE="dot",
        N_COLS=N,
        GlobalScale=output_scale,
        GlobalScaleA=AsGlobal,
        Bias=Bias,
        stride_bias_e=stride_bias_e,
        stride_bias_n=stride_bias_n,
        PreAct=PreAct,
        stride_pa_m=stride_pa_m,
        stride_pa_n=stride_pa_n,
    )


@bayesian_autotune(
    block_fp8_scale_mode_configs(
        get_accelerator_autotuning_configs(
            group_sizes_m=DENSE_GROUP_SIZES_M,
            tune_block_nk=True,
            tune_block_m=True,
            warp_spec=True,
            swap_ab=True,
            swap_block_sizes_m=(1, 2, 4, 8, 16, 32, 64, 128),
            k_slices=(1, 2, 4),
            a_memory_modes=("descriptor", "pointer"),
            b_memory_modes=("descriptor", "pointer"),
            pre_hook=rebind_tiled_descriptors,
        )
    ),
    ["N", "K", "m_bit_length", "GATE", "BLOCK_N", "BLOCK_K", "GATE_SCALES"],
    n_trials=100,
    cold_banks=gemm_cold_banks,
    path_anchor_axes=PATH_ANCHOR_AXES,
    coupled_axes=(("BLOCK_SIZE_K", "num_stages"),),
    finite_check_args=("C",),
    prune_configs_by={
        "early_config_prune": compose_pruners(
            group_size_m_pruner(),
            block_within_dim_pruner("K"),
            swap_max_m_pruner("M", max_m=128),
            gate_stacked_tmem_trap_pruner(),
            warp_spec_compile_guard_pruner(),
            descriptor_support_pruner(),
            exact_memory_pruner(weight_only_2d_smem, weight_only_grouped_tmem, fallback=smem_pruner()),
            k_slices_pruner(),
            block_fp8_scale_mode_pruner(),
        )
    },
)
@triton.jit
def block_fp8_weight_only_matmul_2d_kernel(
    A,
    ADescriptor,
    B,
    BDescriptor,
    Bs,
    C,
    Bias,
    PreAct,
    M,
    N,
    K,
    m_bit_length,
    stride_a_m,
    stride_a_k,
    stride_b_n,
    stride_b_k,
    stride_bs_n,
    stride_bs_k,
    stride_c_m,
    stride_c_n,
    stride_bias_e,
    stride_bias_n,
    stride_pa_m,
    stride_pa_n,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    A_MEMORY_MODE: tl.constexpr = "pointer",
    B_MEMORY_MODE: tl.constexpr = "pointer",
    SCALE_MODE: tl.constexpr = "tile",  # where the coarse block scale lands (block_fp8_weight_only_dot)
    SCALE_POST: tl.constexpr = False,  # one scale block spans K (set at launch): "post", the output scale
    SWAP_AB: tl.constexpr = False,
    WARP_SPEC: tl.constexpr = False,
    GROUP_SIZE_M: tl.constexpr = None,
    K_SLICES: tl.constexpr = 1,
    GATE: tl.constexpr = False,
    GATE_SCALES: tl.constexpr = False,
    ACT_FN: tl.constexpr = "silu",
    SWIGLU_ALPHA: tl.constexpr = None,
    SWIGLU_LIMIT: tl.constexpr = None,
    SIMULATE_UNFUSED: tl.constexpr = False,
    INTERMEDIATE_DTYPE: tl.constexpr = tl.bfloat16,
    PDL: tl.constexpr = False,
):
    """Dense FP8 W8A16 GEMM with in-tile weight rescaling."""
    MODE: tl.constexpr = "post" if SCALE_POST else SCALE_MODE
    if PDL:
        gdc_wait()
    n_width: tl.constexpr = 2 * BLOCK_SIZE_N if GATE else BLOCK_SIZE_N
    pid_m, pid_n, offs_am, offs_bn, offs_k = swizzle_offsets(
        M, N, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, GATE=GATE, GROUP_SIZE_M=GROUP_SIZE_M
    )
    a_ptrs = operand_tile_ptrs(A, offs_am, offs_k, stride_a_m, stride_a_k, A_MEMORY_MODE, True)
    b_ptrs = matmul_weight_ptrs(B, offs_bn, offs_k, stride_b_n, stride_b_k, B_MEMORY_MODE, SWAP_AB)
    accumulator = acc_init("dot", BLOCK_SIZE_M, n_width, False, K_SLICES=K_SLICES)
    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K), warp_specialize=WARP_SPEC):
        a, _ = load_act_plain(
            a_ptrs,
            ADescriptor,
            pid_m * BLOCK_SIZE_M,
            k * BLOCK_SIZE_K,
            None,
            0,
            A_MEMORY_MODE,
            False,
        )
        accumulator = block_fp8_weight_only_dot(
            accumulator,
            a,
            b_ptrs,
            BDescriptor,
            Bs,
            0,
            pid_n * n_width,
            k * BLOCK_SIZE_K,
            0,
            offs_bn,
            k * BLOCK_SIZE_K + offs_k,
            0,
            stride_bs_n,
            stride_bs_k,
            GATE,
            False,
            B_MEMORY_MODE,
            SWAP_AB,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            BLOCK_N,
            BLOCK_K,
            GATE_SCALES,
            MODE,
            K_SLICES=K_SLICES,
        )
        a_ptrs += BLOCK_SIZE_K * stride_a_k
        b_ptrs += BLOCK_SIZE_K * stride_b_k
    if PDL:
        gdc_launch_dependents()
    accumulator = k_slices_sum(accumulator, K_SLICES)
    out_row = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    gemm_epilogue(
        C,
        None,
        accumulator,
        out_row,
        pid_n,
        pid_m,
        out_row < M,
        stride_c_m,
        stride_c_n,
        0,
        0,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        GATE,
        None,
        BLOCK_SIZE_K,
        ACT_FN,
        SWIGLU_ALPHA,
        SWIGLU_LIMIT,
        SIMULATE_UNFUSED,
        INTERMEDIATE_DTYPE,
        COMPUTE_MODE="dot",
        N_COLS=N,
        Bias=Bias,
        stride_bias_e=stride_bias_e,
        stride_bias_n=stride_bias_n,
        PreAct=PreAct,
        stride_pa_m=stride_pa_m,
        stride_pa_n=stride_pa_n,
        # "post": one scale block spans K, so the weight scale is a per-column output scale
        GlobalScale=Bs + weight_scale_rows(offs_bn, BLOCK_N, GATE_SCALES) * stride_bs_n if MODE == "post" else None,
    )


@bayesian_autotune(
    # Same 2D-swizzle loop physics as the tensor kernel — tune the tile, WS a pure perf axis
    # The same pointer/descriptor loaders as the quantized GEMMs, without scale loads.
    get_accelerator_autotuning_configs(
        group_sizes_m=DENSE_GROUP_SIZES_M,
        tune_block_nk=True,
        warp_spec=True,
        tune_block_m=True,
        swap_ab=True,
        swap_block_sizes_m=(1, 2, 4, 8, 16, 32, 64, 128),
        k_slices=(1, 2, 4),
        a_memory_modes=("descriptor", "pointer"),
        b_memory_modes=("descriptor", "pointer"),
        pre_hook=rebind_tiled_descriptors,
    ),
    # GATE keys the gate|up arm separately (its stacked dot is 2*BN wide).
    ["N", "K", "m_bit_length", "GATE"],
    n_trials=100,
    cold_banks=gemm_cold_banks,
    path_anchor_axes=PATH_ANCHOR_AXES,
    # 2D outputs are fully written (no sentinel/padding contract), so the numerics veto is safe
    finite_check_args=("C", "Cs"),
    prune_configs_by={
        "early_config_prune": compose_pruners(
            group_size_m_pruner(),
            block_within_dim_pruner("K"),
            swap_max_m_pruner("M", max_m=128),
            matched_memory_modes_pruner(),
            descriptor_support_pruner(),
            gate_stacked_tmem_trap_pruner(),
            smem_pruner(),
            warp_spec_compile_guard_pruner(),
            k_slices_pruner(),
        )
    },
)
@triton.jit
def full_precision_matmul_2d_kernel(
    A,  # (M, K) BF16/FP16 activations
    ADescriptor,
    B,  # (N, K) weights in A's dtype; under GATE the (2N, K) gate|up stack
    BDescriptor,
    C,  # (M, N) output; under GATE the GLU intermediate
    Bias,  # (E, N_out) per-expert output bias, N_out = 2N under GATE; read iff not None
    PreAct,  # (rows, 2N) gated pre-activation, written iff not None (the GLU backward's Z)
    # Shape
    M,
    N,
    K,
    m_bit_length,  # autotune key only (log2 M bucket); unused in body
    # Strides
    stride_a_m,
    stride_a_k,
    stride_b_k,
    stride_b_n,
    stride_c_m,
    stride_c_n,
    stride_bias_e,
    stride_bias_n,
    stride_pa_m,
    stride_pa_n,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    A_MEMORY_MODE: tl.constexpr = "pointer",
    B_MEMORY_MODE: tl.constexpr = "pointer",
    SWAP_AB: tl.constexpr = False,
    WARP_SPEC: tl.constexpr = False,
    GROUP_SIZE_M: tl.constexpr = None,
    K_SLICES: tl.constexpr = 1,
    # Dense gate|up fusion: B is the (2N, K) gate|up stack, C the [M, N] GLU output. Folds out at
    # compile time when GATE=False (the plain dense GEMM).
    GATE: tl.constexpr = False,
    ACT_FN: tl.constexpr = "silu",
    SWIGLU_ALPHA: tl.constexpr = None,
    SWIGLU_LIMIT: tl.constexpr = None,
    SIMULATE_UNFUSED: tl.constexpr = False,
    INTERMEDIATE_DTYPE: tl.constexpr = tl.bfloat16,
    PDL: tl.constexpr = False,
):
    """Full-precision (BF16/FP16) 2D matmul — the single-GEMM sibling of
    ``full_precision_matmul_grouped/batched``: plain ``tl.dot``, fp32 accumulation, no scales.
    ``GATE`` loads the stacked (2N, K) gate|up weight as one ``[BK, 2*BN]`` dot and applies the
    ``ACT_FN``/SwiGLU GLU; ``GATE=False`` is the plain dense GEMM. ``SWAP_AB`` (small-M decode) puts the
    weight rows on the MMA lhs and keeps the logical ``[BM, N]`` accumulator (``plain_dot``). 2D grid
    with swizzle for L2 reuse."""
    if PDL:
        gdc_wait()
    n_width: tl.constexpr = 2 * BLOCK_SIZE_N if GATE else BLOCK_SIZE_N
    pid_m, pid_n, offs_am, offs_bn, offs_k = swizzle_offsets(
        M, N, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, GATE=GATE, GROUP_SIZE_M=GROUP_SIZE_M
    )
    a_ptrs = operand_tile_ptrs(A, offs_am, offs_k, stride_a_m, stride_a_k, A_MEMORY_MODE, True)
    b_ptrs = matmul_weight_ptrs(B, offs_bn, offs_k, stride_b_n, stride_b_k, B_MEMORY_MODE, SWAP_AB)

    a_desc = operand_tile_descriptor(
        ADescriptor, A, M, K, stride_a_m, stride_a_k, BLOCK_SIZE_M, BLOCK_SIZE_K, A_MEMORY_MODE
    )
    b_desc = operand_tile_descriptor(
        BDescriptor, B, N, K, stride_b_n, stride_b_k, BLOCK_SIZE_N, BLOCK_SIZE_K, B_MEMORY_MODE, GATE
    )
    accumulator = acc_init("dot", BLOCK_SIZE_M, n_width, False, K_SLICES=K_SLICES)
    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K), warp_specialize=WARP_SPEC):
        a, _ = load_act_plain(
            a_ptrs, a_desc, pid_m * BLOCK_SIZE_M, k * BLOCK_SIZE_K, None, offs_am, A_MEMORY_MODE, False
        )
        w, _ = load_weight_plain(
            b_ptrs,
            b_desc,
            0,
            pid_n * n_width,
            k * BLOCK_SIZE_K,
            GATE,
            False,
            B_MEMORY_MODE,
            SWAP_AB,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
        )
        accumulator = plain_dot(accumulator, a, w, SWAP_AB, K_SLICES)
        a_ptrs += BLOCK_SIZE_K * stride_a_k
        b_ptrs += BLOCK_SIZE_K * stride_b_k
    if PDL:
        gdc_launch_dependents()
    accumulator = k_slices_sum(accumulator, K_SLICES)

    if GATE:
        out_row = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        gemm_epilogue(
            C,
            None,
            accumulator,
            out_row,
            pid_n,
            pid_m,
            out_row < M,
            stride_c_m,
            stride_c_n,
            0,
            0,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            GATE,
            None,
            BLOCK_SIZE_K,
            ACT_FN,
            SWIGLU_ALPHA,
            SWIGLU_LIMIT,
            SIMULATE_UNFUSED,
            INTERMEDIATE_DTYPE,
            COMPUTE_MODE="dot",
            N_COLS=N,
            Bias=Bias,
            stride_bias_e=stride_bias_e,
            stride_bias_n=stride_bias_n,
            PreAct=PreAct,
            stride_pa_m=stride_pa_m,
            stride_pa_n=stride_pa_n,
        )
    else:
        accumulator = add_bias(
            accumulator,
            Bias,
            stride_bias_e,
            stride_bias_n,
            0,
            pid_n,
            BLOCK_SIZE_N,
            N,
            False,
        )
        store_masked(
            C,
            accumulator,
            pid_m,
            pid_n,
            M,
            N,
            stride_c_m,
            stride_c_n,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
        )


@compile_time_only_triton_op(
    add_op_namespace_prefix("w8a8_block_dynamic_fp8_matmul"),
    mutates_args=(),
    opaque=True,
)
@path_autotune(("triton", "cublas"))
def w8a8_block_dynamic_fp8_matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    block_size: List[int],
    output_dtype: torch.dtype | None = None,
    gate: bool = False,
    act_fn: str | None = "silu",
    swiglu_alpha: float | None = None,
    swiglu_limit: float | None = None,
    simulate_unfused: bool = False,
    bias: torch.Tensor | None = None,
    save_pre_activation: bool = False,  # also return the fused GLU's (rows, 2N) pre-activation, for its backward
) -> List[torch.Tensor]:
    """Block-scale FP8 matmul: ``C = A @ B.T``; activations quantized offline in one pass.

    A:  (..., K) raw activations, bf16/fp16/fp32 (quantized to FP8 in one wrapper pass)
    B:  (N, K) FP8 weights — under ``gate`` the ``(2N, K)`` gate|up stack (gate rows [0,N), up [N,2N))
    Bs: (N // block_n, K // block_k) per-block weight scales (2N rows under ``gate``)

    ``gate`` fuses the gate|up projection into one stacked GEMM + SwiGLU, returning the
    ``[..., N]`` GLU intermediate (``output_dtype``); the fused-requant output formats stay on
    the MX path. Returns a one-element list (mirrors the MX/grouped/batched op signature).
    """
    assert len(block_size) == 2, f"block_size must be [block_n, block_k], got {block_size}"
    block_n, block_k = block_size[0], block_size[1]

    validate_dense_2d_operands(A, B)

    rows, K = B.shape
    # Under gate|up fusion B is the (2N, K) gate|up stack; N is the per-projection output width.
    N = rows // 2 if gate else rows
    M = A.numel() // A.shape[-1]
    assert K % block_k == 0, f"K ({K}) must be divisible by block_k ({block_k})"
    assert not gate or N % block_n == 0, (
        f"gate|up fusion needs N ({N}) divisible by block_n ({block_n}) — the up-proj scale block"
    )

    assert Bs.ndim == 2, f"Bs must be 2D (rows//block_n, K//block_k), got ndim={Bs.ndim}"
    assert Bs.shape == (triton.cdiv(rows, block_n), K // block_k), (
        f"Bs shape {tuple(Bs.shape)} != expected ({triton.cdiv(rows, block_n)}, {K // block_k})"
    )
    # cuBLAS MXFP8 fast path for power-of-two block scales, inside the op as the MX route
    if not gate and bias is None and not simulate_unfused:
        _smm = _torch_scaled_mm_2d_block(
            A, B, Bs, block_size, resolve_output_dtype(output_dtype, A, None), w8a8_block_dynamic_fp8_matmul.paths
        )
        if _smm is not None:
            return [_smm]

    bs_u8 = ue8m0_as_uint8(Bs)
    # split-K scratch (int_split_k_pruner): partials for the widest split over the split tiles' padded grid,
    # counters for the narrowest tile's grid; the activation quant zeroes the counters
    partials = counters = None
    if M <= BLOCK_FP8_SPLIT_K_MAX_M:
        partials, counters = split_k_workspace(
            A.device,
            SPLIT_K_VALUES[-1]
            * triton.cdiv(M, BLOCK_FP8_SPLIT_K_MAX_BLOCK_M)
            * BLOCK_FP8_SPLIT_K_MAX_BLOCK_M
            * triton.cdiv(N, SPLIT_K_MAX_BLOCK_N)
            * SPLIT_K_MAX_BLOCK_N
            * (2 if gate else 1),
            triton.cdiv(M, BLOCK_FP8_SPLIT_K_MIN_BLOCK) * triton.cdiv(N, BLOCK_FP8_SPLIT_K_MIN_BLOCK),
            zero_counters=False,
        )
    # UE8M0 weight scales are the DeepGEMM-Blackwell format — quantize activations to UE8M0
    # too so the kernel folds both group scales into the tcgen05 dot_scaled MMA (else fp32).
    # rows padded to the largest M tile, so the A box reads in bounds (see the tensor-dynamic op)
    A_q, A_s = fp8_act_quant_block_dynamic(
        A.view(M, K),
        block_k,
        use_ue8m0=bs_u8.dtype == torch.uint8,
        row_multiple=MATMUL_A_ROW_MULTIPLE,
        zero=counters,
    )
    a_rows = _padded_rows(M)
    C = A.new_empty(A.shape[:-1] + (gate_out_cols(N, gate, act_fn),), dtype=output_dtype)
    # Host TMA descriptors over the (a_rows, K) / (N, K) matrices — the placeholder box is
    # re-bound per tuned config by rebind_bd_descriptors. Read only by the descriptor
    # (host-TMA) configs the tuner picks for wide-N prefill; pointer configs never touch
    # them (the constexpr arm folds out in the load helpers).
    a_descriptor = TensorDescriptor(A_q, [a_rows, K], [K, 1], [1, block_k])
    b_descriptor = weight_descriptor(B, [1, block_k])

    pre_act = pre_activation_buffer(M, N, C, save_pre_activation and gate and act_fn is not None)
    with device_context(A.device):
        bias_stride_e, bias_stride_n = bias_strides(bias)
        compile_time_only_triton_wrap(w8a8_block_dynamic_fp8_matmul_kernel)[_dense_2d_grid(M, N, A.device.index or 0)](
            A_q,
            a_descriptor,
            A_s,
            B,
            b_descriptor,
            bs_u8,
            C,
            bias,
            pre_act,
            partials,
            counters,
            M,
            N,
            K,
            int(M).bit_length(),
            A_q.stride(0),
            A_q.stride(1),
            A_s.stride(0),
            A_s.stride(1),
            B.stride(1),
            B.stride(0),
            bs_u8.stride(1),
            bs_u8.stride(0),
            C.stride(-2),
            C.stride(-1),
            bias_stride_e,
            bias_stride_n,
            *pre_activation_strides(pre_act),
            block_n=block_n,
            block_k=block_k,
            GATE=gate,
            ACT_FN=act_fn,
            SWIGLU_ALPHA=swiglu_alpha,
            SWIGLU_LIMIT=swiglu_limit,
            SIMULATE_UNFUSED=simulate_unfused,
            INTERMEDIATE_DTYPE=tl_dtype(resolve_output_dtype(output_dtype, A, None)),
            **pdl_launch_kwargs(),
        )

    return with_pre_activation([C], pre_act)


@compile_time_only_triton_op(
    add_op_namespace_prefix("w8a8_block_static_fp8_matmul"),
    mutates_args=(),
    opaque=True,
)
@path_autotune(("inline_quant", "offline_quant"))
def w8a8_block_static_fp8_matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    block_size: List[int],
    output_dtype: torch.dtype | None = None,
    gate: bool = False,
    act_fn: str | None = "silu",
    swiglu_alpha: float | None = None,
    swiglu_limit: float | None = None,
    simulate_unfused: bool = False,
    bias: torch.Tensor | None = None,
    save_pre_activation: bool = False,  # also return the fused GLU's (rows, 2N) pre-activation, for its backward
) -> List[torch.Tensor]:
    """Block-scale FP8 matmul with static (per-tensor) activation quantization.

    A:  (..., K) raw bf16/fp16 activations — pre-quantized against ``As`` in the wrapper
    B:  (N, K) FP8 weights — under ``gate`` the ``(2N, K)`` gate|up stack
    As: scalar / (1,) — per-tensor static activation scale
    Bs: (N // block_n, K // block_k) per-block weight scales (2N rows under ``gate``)

    ``gate`` fuses the gate|up projection into one stacked GEMM + SwiGLU, returning the
    ``[..., N]`` GLU intermediate. Returns a one-element list (mirrors the MX/grouped op).
    """
    assert len(block_size) == 2, f"block_size must be [block_n, block_k], got {block_size}"
    block_n, block_k = block_size[0], block_size[1]

    assert B.dtype != torch.int8, "static activation quant is not supported on the FP4 path"
    assert not (block_n == B.size(0) and block_k == B.size(1)), (
        "static activation quant requires block-wise weights, not tensor-mode"
    )
    validate_dense_2d_operands(A, B)
    assert As.numel() == 1, f"As must be scalar or (1,), got {tuple(As.shape)}"

    rows, K = B.shape
    # Under gate|up fusion B is the (2N, K) gate|up stack; N is the per-projection output width.
    N = rows // 2 if gate else rows
    M = A.numel() // A.shape[-1]

    assert Bs.ndim == 2, f"Bs must be 2D (rows//block_n, K//block_k), got ndim={Bs.ndim}"
    assert K % block_k == 0, f"K ({K}) must be divisible by block_k ({block_k})"
    assert not gate or N % block_n == 0, (
        f"gate|up fusion needs N ({N}) divisible by block_n ({block_n}) — the up-proj scale block"
    )
    assert Bs.shape == (triton.cdiv(rows, block_n), K // block_k), (
        f"Bs shape {tuple(Bs.shape)} != expected ({triton.cdiv(rows, block_n)}, {K // block_k})"
    )

    def grid(META):
        return (
            triton.cdiv(M, META["BLOCK_SIZE_M"]),
            triton.cdiv(N, META["BLOCK_SIZE_N"]),
        )

    bs_u8 = ue8m0_as_uint8(Bs)
    C = A.new_empty(A.shape[:-1] + (gate_out_cols(N, gate, act_fn),), dtype=output_dtype)
    As = As.reshape(1).to(torch.float32)
    # Static pre-quant, bit-exact with the inline arm (same scalar, same cast): the kernel picks its arm off A's dtype,
    # and the path tuner times inline against offline per M bucket.
    A_q, _ = maybe_act_quant(
        A.view(M, K),
        lambda x: ((x.to(torch.float32) / As).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE), As),
        w8a8_block_static_fp8_matmul.paths.choose((N, K, M.bit_length(), gate, str(A.dtype))) == "offline_quant",
    )
    # Host-TMA descriptors over (M, K)/(N, K); placeholder boxes re-bound per config by
    # rebind_bd_descriptors. Read only by the descriptor configs the tuner picks for wide-N
    # prefill (offline fp8 A); pointer/inline configs never touch them.
    a_descriptor = maybe_descriptor(A_q, [1, block_k])
    b_descriptor = weight_descriptor(B, [1, block_k])

    pre_act = pre_activation_buffer(M, N, C, save_pre_activation and gate and act_fn is not None)
    with device_context(A.device):
        bias_stride_e, bias_stride_n = bias_strides(bias)
        compile_time_only_triton_wrap(w8a8_block_static_fp8_matmul_kernel)[grid](
            A_q,
            a_descriptor,
            As,
            B,
            b_descriptor,
            bs_u8,
            C,
            bias,
            pre_act,
            M,
            N,
            K,
            int(M).bit_length(),  # m_bit_length key bucket
            A_q.stride(0),
            A_q.stride(1),
            B.stride(1),
            B.stride(0),
            bs_u8.stride(1),
            bs_u8.stride(0),
            C.stride(-2),
            C.stride(-1),
            bias_stride_e,
            bias_stride_n,
            *pre_activation_strides(pre_act),
            # Meta-parameters (BM and BN come from the config; BK is the caller's
            # block_k — see the block-dynamic kernel)
            block_n=block_n,
            block_k=block_k,
            GATE=gate,
            ACT_FN=act_fn,
            SWIGLU_ALPHA=swiglu_alpha,
            SWIGLU_LIMIT=swiglu_limit,
            SIMULATE_UNFUSED=simulate_unfused,
            INTERMEDIATE_DTYPE=tl_dtype(resolve_output_dtype(output_dtype, A, None)),
            **pdl_launch_kwargs(),
        )

    return with_pre_activation([C], pre_act)


@compile_time_only_triton_op(
    add_op_namespace_prefix("w8a8_tensor_dynamic_fp8_matmul"),
    mutates_args=(),
    opaque=True,
)
@path_autotune(("triton", "cublas"))
def w8a8_tensor_dynamic_fp8_matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    As: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
    gate: bool = False,
    act_fn: str | None = "silu",
    swiglu_alpha: float | None = None,
    swiglu_limit: float | None = None,
    simulate_unfused: bool = False,
    bias: torch.Tensor | None = None,
    activation_scale_ub: float | None = None,
    save_pre_activation: bool = False,  # also return the fused GLU's (rows, 2N) pre-activation, for its backward
) -> List[torch.Tensor]:
    """Tensor-scale / row-wise FP8 matmul: ``C = A @ B.T``; activations quantized offline per row.

    A:  (..., K) raw activations, bf16/fp16/fp32 (flattened to (M, K)
        internally) — per-row scales computed via ``fp8_act_quant_tensor_wide(A, K)``, or
        quantized against ``As`` when a calibrated (static) one is given.
    B:  (N, K) FP8 weights — under ``gate`` the ``(2N, K)`` gate|up stack.
    Bs: scalar, (1,), or (1, 1) — single tensor-scale weight scale; or (N, 1) row-wise, one
        per (stacked) weight row.
    As: per-token scales for pre-quantized A, or a scalar calibrated scale for raw A;
        ``None`` derives one per row from the data.

    ``gate`` fuses the gate|up projection into one stacked GEMM + SwiGLU, returning the
    ``[..., N]`` GLU intermediate. Returns a one-element list (mirrors the MX/grouped op).
    """
    validate_dense_2d_operands(A, B)
    # a calibrated scalar As on a raw A keeps A's dtype; only a pre-quantized FP8 A defaults to bf16
    output_dtype = resolve_output_dtype(output_dtype, A, As if A.dtype == FP8_DTYPE else None)

    # cuBLAS per-tensor fast path, INSIDE the op for the same reasons as the MX one below:
    # every caller gets it, and a None falls through to the Triton launch unchanged.
    if not gate and not simulate_unfused and bias is None:
        _smm = _torch_scaled_mm_2d_tensor_wise(
            A, B, As, Bs, None, output_dtype, w8a8_tensor_dynamic_fp8_matmul.paths, activation_scale_ub
        )
        if _smm is not None:
            return [_smm]

    rows, K = B.shape
    # Under gate|up fusion B is the (2N, K) gate|up stack; N is the per-projection output width.
    N = rows // 2 if gate else rows
    M = A.numel() // A.shape[-1]

    assert Bs.numel() == 1 or is_rowwise(B, Bs), (
        f"Bs must be scalar, (1,) or row-wise ({rows}, 1), got {tuple(Bs.shape)}"
    )

    # One scale per row, derived here into rows padded to the largest M tile, or the calibrated
    # one every row reads (stride 0). The A box then reads the padded extent in bounds: a box past
    # the tensor's rows takes the TMA's zero-fill path, which costs the decode GEMV ~4us with cold
    # weights (B200, N=16384 K=5120, M=1). A pre-quantized A whose storage lacks the padded rows
    # (``fp8_act_quant_tensor_wide(row_multiple=...)`` provides them) is copied into a padded
    # buffer, cheaper than that path. An unaligned view also needs a copy for TMA's 16-byte base
    # alignment. Rows past M are never stored.
    qA, As, as_stride_m, _ = tensor_wide_act_operands(
        A.reshape(M, K),
        None if As is None else As.reshape(-1),
        row_multiple=MATMUL_A_ROW_MULTIPLE,
        activation_scale_ub=activation_scale_ub,
    )
    a_rows = _padded_rows(M)
    if (qA.storage_offset() * qA.element_size()) % 16 or not _holds_rows(qA, a_rows):
        qA = torch.empty(a_rows, K, device=qA.device, dtype=qA.dtype)[:M].copy_(qA)
    Bs = Bs.reshape(-1, 1)

    C = A.new_empty(A.shape[:-1] + (gate_out_cols(N, gate, act_fn),), dtype=output_dtype)
    # placeholder boxes, re-bound per tuned config by rebind_tiled_descriptors
    a_descriptor = TensorDescriptor(qA, [a_rows, K], [K, 1], [1, 16])
    b_descriptor = weight_descriptor(B, [1, 16])

    pre_act = pre_activation_buffer(M, N, C, save_pre_activation and gate and act_fn is not None)
    with device_context(A.device):
        bias_stride_e, bias_stride_n = bias_strides(bias)
        compile_time_only_triton_wrap(w8a8_tensor_dynamic_fp8_matmul_kernel)[_dense_2d_grid(M, N, A.device.index or 0)](
            qA,
            a_descriptor,
            As,
            B,
            b_descriptor,
            Bs,
            C,
            bias,
            pre_act,
            M,
            N,
            K,
            int(M).bit_length(),  # m_bit_length key bucket
            qA.stride(-2),
            qA.stride(-1),
            as_stride_m,
            B.stride(1),
            B.stride(0),
            row_scale_stride(Bs),
            C.stride(-2),
            C.stride(-1),
            bias_stride_e,
            bias_stride_n,
            *pre_activation_strides(pre_act),
            GATE=gate,
            ACT_FN=act_fn,
            SWIGLU_ALPHA=swiglu_alpha,
            SWIGLU_LIMIT=swiglu_limit,
            SIMULATE_UNFUSED=simulate_unfused,
            INTERMEDIATE_DTYPE=tl_dtype(output_dtype),
            **pdl_launch_kwargs(),
        )

    return with_pre_activation([C], pre_act)


def _gluon_svdquant_offered(
    B, b_global_scale, a_global_scale, lora_input, lora_b, gate, quantize_output, swizzled_scales, output_dtype
) -> bool:
    """Whether the two-CTA Gluon kernel (``gluon/svdquant_nvfp4.py``) can run an SVDQuant GEMM, on sm_10x under Triton
    >= 3.9: plain NVFP4 output (no GLU or requant) over swizzled scales, per-tensor globals, an unsplit ``(M, rank)``
    down projection in ``lora_b``'s dtype with a rank the kernel fits, and 16-byte output rows for its TMA stores."""
    if nvfp4_svdquant_matmul_gluon is None or not is_sm10x() or gate or quantize_output or not swizzled_scales:
        return False
    per_tensor = all(g is None or g.numel() == 1 for g in (a_global_scale, b_global_scale))
    return (
        per_tensor
        and lora_input.ndim == 2
        and lora_input.dtype == lora_b.dtype
        and lora_b.stride(-1) == 1
        and svdquant_rank_fits(lora_b.shape[1])
        and output_dtype in (torch.bfloat16, torch.float16)
        and B.shape[0] % 8 == 0
    )


@compile_time_only_triton_op(add_op_namespace_prefix("mx_dynamic_matmul"), mutates_args=(), opaque=True)
@path_autotune(("triton", "cublas", "inline_quant", "offline_quant", "gluon"))
def mx_dynamic_matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor | None,
    Bs: torch.Tensor,
    output_dtype: torch.dtype | None = None,
    activation_format: str | None = None,
    gate: bool = False,
    act_fn: str | None = "silu",
    swiglu_alpha: float | None = None,
    swiglu_limit: float | None = None,
    simulate_unfused: bool = False,
    quantize_output: bool = False,
    a_global_scale: torch.Tensor | None = None,
    b_global_scale: torch.Tensor | None = None,
    output_global_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    a_pre_quant_scale: torch.Tensor | None = None,
    svdquant_lora_a: torch.Tensor | None = None,
    svdquant_lora_b: torch.Tensor | None = None,
    save_pre_activation: bool = False,  # also return the fused GLU's (rows, 2N) pre-activation, for its backward
) -> List[torch.Tensor]:
    """MX/NVFP4 matmul ``C = A @ B.T``; activations quantized offline or inline, as the path tuner timed it.
    ``activation_format`` sets the
    activation grid — E4M3 (``"mxfp8"``, the default) or packed E2M1 (``"mxfp4"``,
    W4A4); NVFP4 weights (E4M3 scales) pin ``"nvfp4"``. Weight format detected from
    ``B.dtype``: ``int8`` → packed E2M1 (``B`` is ``(N, K//2)``); ``float8_e4m3fn`` →
    unpacked E4M3. The scale dtype carries the family: UE8M0 = MX group-32, E4M3 =
    NVFP4 group-16 (``Bs`` is ``(N, K//group)``); tile + dot path are autotuned.

    A:  (..., K) raw activations, bf16/fp16/fp32;
        leading dims are flattened to (M, K) and restored on the output
    """
    assert B.ndim == 2 and Bs.ndim in (2, 5, 6)  # 5D = pre-swizzled; 6D = the gate|up artifact
    if a_pre_quant_scale is not None and activation_format != "fp8" and svdquant_lora_a is None:
        assert As is None, "pre_quant_scale applies before activation quantization; pass raw inputs"
        A = permute_act_cols(A, None, a_pre_quant_scale)
    lora_input = None
    if activation_format == "fp8":
        assert not quantize_output and a_global_scale is None, (
            "ordinary FP8 inputs use As=input_scale and no fused requant"
        )
        output_dtype = resolve_output_dtype(output_dtype, A, None)
        group = mx_scale_family(Bs, A.shape[-1])
        weight_upcast = (
            Bs.ndim == 2
            and Bs.dtype == torch.float8_e4m3fn
            and group == MX_SCALE_GROUP_K
            and A.numel() // A.shape[-1] > 16
        )
        A, As, a_global_scale = prepare_fp8_mx_inputs(
            A,
            As,
            ue8m0_as_uint8(Bs).dtype,
            group,
            pre_quant_scale=a_pre_quant_scale,
            storage_dtype=torch.bfloat16 if weight_upcast else FP8_DTYPE,
        )
        if weight_upcast:
            return mx_weight_only_matmul_2d(
                A,
                B,
                Bs,
                output_dtype=output_dtype,
                gate=gate,
                act_fn=act_fn,
                swiglu_alpha=swiglu_alpha,
                swiglu_limit=swiglu_limit,
                simulate_unfused=simulate_unfused,
                b_global_scale=b_global_scale,
                a_global_scale=a_global_scale,
                bias=bias,
                save_pre_activation=save_pre_activation,
            )
    assert B.dtype in (torch.int8, torch.float8_e4m3fn), (
        f"B must be int8 (packed E2M1) or float8_e4m3fn (E4M3), got {B.dtype}"
    )
    assert A.stride(-1) == 1, f"A's rows must be contiguous, got strides {tuple(A.stride())}"
    # B may be row-major (the forward weight) or a transposed view of one: the kernel reads
    # both of B's strides, and `descriptor_support_pruner` keeps the TMA arms — which need a
    # unit-stride innermost dim — off the transposed form. This is what lets a backward pass
    # contract over N by handing in `B.t()` instead of materializing a transposed copy.
    assert B.is_contiguous() or B.t().is_contiguous(), (
        "B must be contiguous or a transposed view of a contiguous tensor, got strides "
        f"{tuple(B.stride())} for shape {tuple(B.shape)}"
    )
    # cuBLAS block-scaled fast path — INSIDE the op so every caller gets it (dispatchers,
    # direct op calls, prequantized-As callers) and so autograd keeps working: register_autograd
    # hangs on this op and saves INPUTS, so the registered dgrad serves a scaled_mm forward
    # unchanged. Measured 1.4-4.8x over the Triton kernel at every M (B200, 2026-08-27); a None
    # falls through to the Triton launch exactly as before.
    if not gate and not quantize_output and bias is None and not simulate_unfused and svdquant_lora_a is None:
        _smm = _torch_scaled_mm_2d(
            A,
            B,
            As,
            Bs,
            activation_format,
            a_global_scale,
            b_global_scale,
            resolve_output_dtype(output_dtype, A, None),
            mx_dynamic_matmul.paths,
        )
        if _smm is not None:
            return [_smm]

    WEIGHT_VALUES_PER_BYTE = NIBBLES_PER_BYTE if B.dtype == torch.int8 else 1

    rows, K_b = B.shape
    K = A.shape[-1]
    M = A.numel() // K
    # Under gate|up fusion B is the (2N, K) gate|up stack; N is the per-projection output width.
    N = rows // 2 if gate else rows
    assert K == WEIGHT_VALUES_PER_BYTE * K_b, f"K (={K}) must equal {WEIGHT_VALUES_PER_BYTE} * B.shape[1] (={K_b})"
    # Weight scales arrive row-major (rows, K // scale_group) — read affine, no gain swizzling only
    # one operand — or already SWIZZLE_32_4_4 (5D), swizzled once at load: the deployment contract,
    # the op never swizzles in the hot path. The format is the scale dtype (E4M3 = NVFP4 group-16,
    # UE8M0 = MX group-32). SWIZZLED_SCALES governs both operands (a swizzled weight is paired with
    # swizzled acts). Callers wanting the tcgen05 fast path pre-swizzle the weight (5D).
    swizzled_scales = Bs.ndim == 5
    scale_group = mx_scale_family(Bs, K)
    if not swizzled_scales:
        assert Bs.shape == (rows, K // scale_group), f"Bs shape {tuple(Bs.shape)} != ({rows}, {K // scale_group})"
    else:
        # the artifact's row blocks must match THIS weight (one matrix: leading dim 1) — a
        # wrong-layer artifact with a matching K would otherwise dequantize with garbage scales silently
        assert Bs.shape[:2] == (1, triton.cdiv(rows, 128)), (
            f"swizzled Bs carries {tuple(Bs.shape[:2])} (matrices, 128-row blocks), expected "
            f"{(1, triton.cdiv(rows, 128))} for this ({rows}, K) weight — wrong artifact"
        )
    b_u8 = e2m1_as_uint8(B)
    bs_u8 = ue8m0_as_uint8(Bs)  # caller's layout (5D swizzled / 2D affine); the op never swizzles
    activation_format = resolve_activation_format(activation_format, B, Bs)
    # resolve BEFORE the C alloc: with a pre-quantized A (As given) the default output is
    # bf16, not A's storage dtype (fp8 / packed int8 are not valid output element types)
    output_dtype = resolve_output_dtype(output_dtype, A, As)
    # Activation quant is always maybe_act_quant — offline, or inline in the kernel (fp4 packs in-register), as the
    # path tuner timed it. The offline arm writes swizzled scales directly when
    # the weight is swizzled (fused, no post-quant pass), else affine. Inline acts (small M) stay
    # affine in-register even under a swizzled weight — the dot_scaled reads the mixed layout fine.
    # NVFP4 two-level: a_global_scale (the calibrated activation global) normalizes the quant on both
    # arms — the offline kernel divides before the block quant, the inline arm via AsGlobal.
    # The offline arm pads its value rows to the largest M tile, as the tensor-dynamic op does.
    act_global_scale = normalize_global_scale(a_global_scale, 1)  # g_a; folds in-kernel
    if activation_format == "fp8":
        act_quant = None  # As carries unit group scales; A is already quantized.
    else:
        assert act_global_scale is None or activation_format == "nvfp4", "an activation global requires NVFP4"
        globals_kw = {} if act_global_scale is None else {"global_scale": act_global_scale}
        act_quant = functools.partial(
            MX_ACT_QUANT[activation_format],
            swizzled=swizzled_scales,
            row_multiple=MATMUL_A_ROW_MULTIPLE,
            **globals_kw,
        )
    # NVFP4 accumulator correction: the g_a·g_b product folded onto the fp32 accumulator
    input_global_scale = normalize_global_scale(b_global_scale, 1)  # g_b
    out_global_scale = normalize_global_scale(output_global_scale, 1)
    # As given ⇒ A is already quantized (the routed-op parity: a pre-quantized activation + its
    # scales); else quantize raw A (offline or inline, as the path tuner timed it).
    if svdquant_lora_a is not None:
        a_vals, as_scales, lora_input = svdquant_act_quant(
            A, svdquant_lora_a, a_pre_quant_scale, act_global_scale, swizzled_scales
        )
        if (
            _gluon_svdquant_offered(
                B,
                input_global_scale,
                act_global_scale,
                lora_input,
                svdquant_lora_b,
                gate,
                quantize_output,
                swizzled_scales,
                output_dtype,
            )
            and mx_dynamic_matmul.paths.choose(
                (N, K, M.bit_length(), bias is None, simulate_unfused, str(A.dtype)),
                offered=("triton", "gluon"),
            )
            == "gluon"
        ):
            C = nvfp4_svdquant_matmul_gluon(
                a_vals,
                as_scales,
                B,
                Bs,
                lora_input,
                svdquant_lora_b,
                act_global_scale,
                input_global_scale,
                bias,
                output_dtype,
                simulate_unfused,
            )[0]
            return [C.view(A.shape[:-1] + (N,))]
    elif As is not None:
        assert (As.dtype == torch.float8_e4m3fn) == (Bs.dtype == torch.float8_e4m3fn), (
            f"activation scales ({As.dtype}) must match the weight scale family ({Bs.dtype})"
        )
        assert swizzled_scales or As.ndim != 5, (
            "un-swizzled weights pair with affine (row-major) activation scales, got 5D As"
        )
        a_vals, as_scales = A.view(M, K), As
        # one SWIZZLED_SCALES flag governs both operands in-kernel: row-major activation
        # scales under a swizzled weight are swizzled here (the grouped wrapper does the same)
        if swizzled_scales and As.ndim == 2:
            as_scales = swizzle_mx_scales(As)
    else:
        offline = (
            mx_dynamic_matmul.paths.choose(
                (N, K, M.bit_length(), activation_format, str(B.dtype), str(Bs.dtype), gate, str(A.dtype)),
                offered=("inline_quant", "offline_quant"),
            )
            == "offline_quant"
        )
        a_vals, as_scales = maybe_act_quant(A.view(M, K), act_quant, offline)
    A_q = e2m1_as_uint8(a_vals)
    as_u8 = ue8m0_as_uint8(as_scales)
    # the act-scale layout is carried by the buffer itself: 5D = swizzled (the offline arm under
    # a swizzled weight, or pre-swizzled As); the inline arm's raw activation stays 2D (affine)
    act_swizzled = as_u8.ndim == 5
    # gate|up output: the GLU intermediate [M, N] (output_dtype), or — under ``quantize_output`` —
    # requantized (mxfp8: fp8 + (M, N//32) uint8 Cs; fp4: packed (M, N//2) + (M, N//out_g) scale).
    output_format = activation_format if quantize_output and gate else None
    requant = output_format is not None
    out_g = 16 if output_format == "nvfp4" else 32
    cs_dtype = torch.float8_e4m3fn if output_format == "nvfp4" else torch.uint8
    # Swizzled in -> swizzled out: a swizzled block requants Cs straight into the down's
    # SWIZZLE_32_4_4 layout (CSDescriptor), so the fused down reads it on the fast path. 2D dense
    # output rows are contiguous (no scatter), so it's always swizzle-able. Format-general — the
    # swizzle is a byte-tiling over the N // out_g scale grid (mxfp8/mxfp4 group-32, nvfp4 group-16).
    # Triton 3.6 stores the swizzled requant scales wrong through CSDescriptor (all configs, B200, 2D NVFP4 gate|up:
    # 130% mean error; correct on 3.7.1 and 3.9): there the kernel writes them row-major and they are swizzled after.
    swizzled_out = requant and swizzled_scales and is_triton_greater_or_equal("3.7")
    swizzle_after = requant and swizzled_scales and not swizzled_out
    if output_format in ("mxfp4", "nvfp4"):
        C = A.new_empty(A.shape[:-1] + (N // 2,), dtype=torch.int8)
    elif output_format == "mxfp8":
        C = A.new_empty(A.shape[:-1] + (N,), dtype=FP8_DTYPE)
    else:
        C = A.new_empty(A.shape[:-1] + (gate_out_cols(N, gate, act_fn),), dtype=output_dtype)
    if swizzled_out:
        cb_cs = triton.cdiv(N // out_g, 4)
        cs_ret = torch.empty(1, triton.cdiv(M, 128), cb_cs, 2, 256, device=A.device, dtype=cs_dtype)
        CSDescriptor = TensorDescriptor.from_tensor(cs_ret, [1, 1, 1, 2, 256])
        Cs = None  # row-major pointer unread here; CSDescriptor does the store
    elif requant:
        cs_ret = torch.empty(M, N // out_g, device=A.device, dtype=cs_dtype)
        Cs, CSDescriptor = cs_ret, None
    else:
        cs_ret, Cs, CSDescriptor = None, None, None  # unread (no OUTPUT_FORMAT)
    stride_cs_m = cs_ret.stride(0) if (requant and not swizzled_out) else 0
    stride_cs_n = cs_ret.stride(1) if (requant and not swizzled_out) else 0
    # Host-TMA descriptors over the packed (M, K_bytes) / (N, K_bytes) matrices — placeholder
    # box rebound per tuned config by rebind_mx_descriptors. Read only by the descriptor
    # configs the tuner picks; pointer configs never touch them.
    # The A box spans the padded rows where the storage holds them (the offline arm), so it reads
    # in bounds instead of taking the TMA zero-fill path (see the tensor-dynamic op).
    a_rows = _padded_rows(M)
    if not _holds_rows(A_q, a_rows):
        a_rows = M
    # a row-strided raw activation (the inline-quant arm) can sit off the 16-byte grid: the pointer arms serve it
    a_descriptor = (
        TensorDescriptor(A_q, [a_rows, A_q.shape[1]], [A_q.stride(0), 1], [1, 32]) if can_back_descriptor(A_q) else None
    )
    b_descriptor = weight_descriptor(b_u8, [1, 32], B)
    # One scale pointer per operand (as_u8/bs_u8) — the swizzled buffer on the fast path (also the
    # base for the BM<128 / BN<128 scalar gather), the affine scale otherwise — plus its descriptor,
    # built only on the swizzled path (dummy off the operand descriptor when un-swizzled, unread).
    as_descriptor = swizzled_scale_descriptor(as_u8) if act_swizzled else a_descriptor
    bs_descriptor = swizzled_scale_descriptor(bs_u8) if swizzled_scales else b_descriptor

    def grid(META):
        if META["PERSISTENT"]:
            tiles = triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"])
            return (min(tiles, persistent_program_count(A.device.index or 0)),)
        return (
            triton.cdiv(M, META["BLOCK_SIZE_M"]),
            triton.cdiv(N, META["BLOCK_SIZE_N"]),
            META["SPLIT_K"],
        )

    # split-K scratch (single-token decode without GATE, mx_auxiliary_pruner): only the one real row is reduced, so the
    # partials cover the widest split over the widest tile's padded grid, and the counters the narrowest split
    # tile's grid.
    partials = counters = None
    if M == 1 and not gate:
        partials, counters = split_k_workspace(
            A.device,
            SPLIT_K_VALUES[-1] * triton.cdiv(N, MX_SPLIT_K_MAX_BLOCK_N) * MX_SPLIT_K_MAX_BLOCK_N,
            triton.cdiv(N, MX_SPLIT_K_MIN_BLOCK_N),
        )

    pre_act = pre_activation_buffer(M, N, C, save_pre_activation and gate and act_fn is not None)
    with device_context(A.device):
        bias_stride_e, bias_stride_n = bias_strides(bias)
        compile_time_only_triton_wrap(mx_dynamic_matmul_kernel)[grid](
            A_q,
            a_descriptor,
            as_u8,
            as_descriptor,
            lora_input,
            b_u8,
            b_descriptor,
            bs_u8,
            bs_descriptor,
            svdquant_lora_b,
            partials,
            counters,
            C,
            Cs,
            bias,
            pre_act,
            CSDescriptor,
            act_global_scale,  # AsGlobal: g_a for the inline-quant arm (A/g_a)
            input_global_scale,  # AsBsGlobal = g_b (acc; g_a folds in-kernel via AsGlobal)
            # CsGlobal: requant output normalization (next proj's provided input_scale); None folds out
            out_global_scale,
            M,
            N,
            K,
            int(
                M
                # m_bit_length key bucket; int() concretizes M (a SymInt under torch.compile has no
                # .bit_length)
            ).bit_length(),
            A_q.stride(0),
            A_q.stride(1),
            as_u8.stride(0),  # As row stride (affine act-scale read; dead on the swizzled arm)
            as_u8.stride(-1),  # As group-axis stride (1 when row-major; see stride_as_k)
            lora_input.stride(-2) if lora_input is not None else 0,
            lora_input.stride(-1) if lora_input is not None else 0,
            b_u8.stride(1),
            b_u8.stride(0),
            bs_u8.stride(1),
            bs_u8.stride(0),
            svdquant_lora_b.stride(0) if svdquant_lora_b is not None else 0,
            svdquant_lora_b.stride(1) if svdquant_lora_b is not None else 0,
            C.stride(-2),
            C.stride(-1),
            stride_cs_m,
            stride_cs_n,
            bias_stride_e,
            bias_stride_n,
            *pre_activation_strides(pre_act),
            global_scale_stride(act_global_scale),
            global_scale_stride(input_global_scale),
            global_scale_stride(out_global_scale),
            SCALE_GROUP_K=scale_group,
            LORA_RANK=svdquant_lora_a.shape[0] if svdquant_lora_a is not None else 0,
            LORA_SPLIT_K=lora_input.shape[0] if lora_input is not None and lora_input.ndim == 3 else 1,
            ACTIVATION_FORMAT=activation_format,
            SWIZZLED_SCALES=swizzled_scales,
            SWIZZLED_OUT=swizzled_out,
            GATE=gate,
            ACT_FN=act_fn,
            SWIGLU_ALPHA=swiglu_alpha,
            SWIGLU_LIMIT=swiglu_limit,
            OUTPUT_FORMAT=output_format,
            SIMULATE_UNFUSED=simulate_unfused,
            INTERMEDIATE_DTYPE=tl_dtype(output_dtype),
            **pdl_launch_kwargs(),
        )
    # NVFP4's block scales are already normalized by the provided output global (CsGlobal =
    # output_global_scale) at requant, so the caller pairs cs_ret with that global as the down's As.
    if swizzle_after:
        cs_ret = swizzle_mx_scales(cs_ret)
    return with_pre_activation([C, cs_ret] if cs_ret is not None else [C], pre_act)


@compile_time_only_triton_op(add_op_namespace_prefix("full_precision_matmul_2d"), mutates_args=(), opaque=True)
@path_autotune(("triton", "cublas"))
def full_precision_matmul_2d(
    A: torch.Tensor,
    B: torch.Tensor,
    output_dtype: torch.dtype | None = None,
    gate: bool = False,
    act_fn: str | None = "silu",
    swiglu_alpha: float | None = None,
    swiglu_limit: float | None = None,
    simulate_unfused: bool = False,
    bias: torch.Tensor | None = None,
    save_pre_activation: bool = False,  # also return the fused GLU's (rows, 2N) pre-activation, for its backward
) -> List[torch.Tensor]:
    """Full-precision (BF16/FP16) 2D matmul ``C = A @ B.T``; no quantization anywhere. ``gate``
    fuses the ``(2N, K)`` gate|up projection into one stacked GEMM + SwiGLU, returning the
    ``[..., N]`` GLU intermediate. Returns a one-element list (mirrors the quantized 2D ops)."""
    validate_dense_2d_operands(A, B)
    assert A.dtype == B.dtype and A.dtype in (torch.bfloat16, torch.float16), (
        f"full-precision path needs matching BF16/FP16 A and B, got {A.dtype} / {B.dtype}"
    )
    rows, K = B.shape
    # Under gate|up fusion B is the (2N, K) gate|up stack; N is the per-projection output width.
    N = rows // 2 if gate else rows
    M = A.numel() // A.shape[-1]
    # a row-strided A, e.g. the last position of each sequence in `generate`, flattens to a view
    A_2d = A.view(M, K)
    # A plain GEMM can run on cuBLAS instead (B200, N=K=4096, M=8192: 1398 vs 1232 TFLOPS); the path tuner times both
    if (
        not gate
        and not simulate_unfused
        and output_dtype in (None, A.dtype)
        and (bias is None or bias.dtype == A.dtype)
        and full_precision_matmul_2d.paths.choose((N, K, M.bit_length(), bias is None, str(A.dtype))) == "cublas"
    ):
        return _cublas_linear(A, B, bias)
    C = A.new_empty(A.shape[:-1] + (gate_out_cols(N, gate, act_fn),), dtype=output_dtype)

    a_descriptor = maybe_descriptor(A.view(M, K), [16, 32])
    b_descriptor = weight_descriptor(B, [16, 32])

    def grid(META):
        return (
            triton.cdiv(M, META["BLOCK_SIZE_M"]),
            triton.cdiv(N, META["BLOCK_SIZE_N"]),
        )

    pre_act = pre_activation_buffer(M, N, C, save_pre_activation and gate and act_fn is not None)
    with device_context(A.device):
        bias_stride_e, bias_stride_n = bias_strides(bias)
        compile_time_only_triton_wrap(full_precision_matmul_2d_kernel)[grid](
            A_2d,
            a_descriptor,
            B,
            b_descriptor,
            C,
            bias,
            pre_act,
            M,
            N,
            K,
            int(M).bit_length(),  # m_bit_length key bucket
            A_2d.stride(0),
            A_2d.stride(1),
            B.stride(1),
            B.stride(0),
            C.stride(-2),
            C.stride(-1),
            bias_stride_e,
            bias_stride_n,
            *pre_activation_strides(pre_act),
            GATE=gate,
            ACT_FN=act_fn,
            SWIGLU_ALPHA=swiglu_alpha,
            SWIGLU_LIMIT=swiglu_limit,
            SIMULATE_UNFUSED=simulate_unfused,
            INTERMEDIATE_DTYPE=tl_dtype(resolve_output_dtype(output_dtype, A, None)),
            **pdl_launch_kwargs(),
        )

    return with_pre_activation([C], pre_act)


@compile_time_only_triton_op(
    add_op_namespace_prefix("mx_weight_only_matmul_2d"),
    mutates_args=(),
    opaque=True,
)
def mx_weight_only_matmul_2d(
    A: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    output_dtype: torch.dtype | None = None,
    gate: bool = False,
    act_fn: str | None = "silu",
    swiglu_alpha: float | None = None,
    swiglu_limit: float | None = None,
    simulate_unfused: bool = False,
    b_global_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    a_global_scale: torch.Tensor | None = None,
    save_pre_activation: bool = False,  # also return the fused GLU's (rows, 2N) pre-activation, for its backward
) -> List[torch.Tensor]:
    """weight-only dense matmul ``C = A @ B.T``: a RAW bf16/fp16 activation (no quant) against an
    MXFP4/NVFP4/MXFP8 weight upcast to bf16 in-loop (NVFP4's per-tensor fp32 ``b_global_scale``
    recovers on the accumulator; ``None`` = single-level) — the ``matmul_ogs`` format (fp4/fp8 weight bytes in
    memory, bf16 acts, weight upcast in-MMA). Affine (2D) weight scales only. ``gate`` fuses the
    ``(2N, K)`` gate|up projection + SwiGLU, returning the ``[..., N]`` GLU intermediate. Returns a
    one-element list (mirrors the other 2D ops). Packed-E2M1 K (B is (rows, K//2)) is handled
    below, so this op does its own shape checks (not ``validate_dense_2d_operands``)."""
    assert A.dtype in (torch.bfloat16, torch.float16, torch.float32), (
        f"weight-only takes a raw bf16/fp16/fp32 activation, got {A.dtype}"
    )
    assert Bs.ndim == 2, f"weight-only takes affine (2D) weight scales, got ndim={Bs.ndim}"
    WEIGHT_VALUES_PER_BYTE = 2 if B.dtype == torch.int8 else 1
    rows, K_b = B.shape
    K = A.shape[-1]
    M = A.numel() // K
    N = rows // 2 if gate else rows
    assert K == WEIGHT_VALUES_PER_BYTE * K_b, f"K (={K}) must equal {WEIGHT_VALUES_PER_BYTE} * B.shape[1] (={K_b})"
    scale_group = mx_scale_family(Bs, K)
    assert Bs.dtype != torch.float8_e4m3fn or scale_group == NVFP4_SCALE_GROUP_K or a_global_scale is not None, (
        "group-32 E4M3 FP4 weights require calibrated FP8 activations"
    )
    assert Bs.shape == (rows, K // scale_group), f"Bs shape {tuple(Bs.shape)} != ({rows}, {K // scale_group})"
    assert A.stride(-1) == 1, f"A's rows must be contiguous, got strides {tuple(A.stride())}"
    # a row-strided A, e.g. the last position of each sequence in `generate`, flattens to a view
    A_2d = A.view(M, K)
    b_u8 = e2m1_as_uint8(B)
    bs_u8 = ue8m0_as_uint8(Bs)
    b_global_scale = normalize_global_scale(b_global_scale, 1)
    a_global_scale = normalize_global_scale(a_global_scale, 1)
    C = A.new_empty(A.shape[:-1] + (gate_out_cols(N, gate, act_fn),), dtype=output_dtype)
    # Host-TMA descriptors over the (M, K) bf16 A and packed (N, K_bytes) weight — placeholder box
    # rebound per tuned config by rebind_tiled_descriptors, read only by the descriptor configs the
    # tuner picks (pointer configs never touch them). Scales stay affine (no scale descriptor).
    a_descriptor = maybe_descriptor(A_2d, [1, 32])
    b_descriptor = weight_descriptor(b_u8, [1, 32], B)

    def grid(META):
        return (
            triton.cdiv(M, META["BLOCK_SIZE_M"]),
            triton.cdiv(N, META["BLOCK_SIZE_N"]),
        )

    pre_act = pre_activation_buffer(M, N, C, save_pre_activation and gate and act_fn is not None)
    with device_context(A.device):
        bias_stride_e, bias_stride_n = bias_strides(bias)
        compile_time_only_triton_wrap(mx_weight_only_matmul_2d_kernel)[grid](
            A_2d,
            a_descriptor,
            a_global_scale,
            b_u8,
            b_descriptor,
            bs_u8,
            b_global_scale,
            C,
            bias,
            pre_act,
            M,
            N,
            K,
            int(M).bit_length(),
            A_2d.stride(0),
            A_2d.stride(1),
            global_scale_stride(a_global_scale),
            b_u8.stride(0),
            b_u8.stride(1),
            bs_u8.stride(0),
            bs_u8.stride(1),
            global_scale_stride(b_global_scale),
            C.stride(-2),
            C.stride(-1),
            bias_stride_e,
            bias_stride_n,
            *pre_activation_strides(pre_act),
            SCALE_GROUP_K=scale_group,
            WEIGHT_VALUES_PER_BYTE=WEIGHT_VALUES_PER_BYTE,
            GATE=gate,
            ACT_FN=act_fn,
            SWIGLU_ALPHA=swiglu_alpha,
            SWIGLU_LIMIT=swiglu_limit,
            SIMULATE_UNFUSED=simulate_unfused,
            INTERMEDIATE_DTYPE=tl_dtype(resolve_output_dtype(output_dtype, A, None)),
            **pdl_launch_kwargs(),
        )

    return with_pre_activation([C], pre_act)


@compile_time_only_triton_op(
    add_op_namespace_prefix("block_fp8_weight_only_matmul_2d"),
    mutates_args=(),
    opaque=True,
)
@path_autotune(("inline_dequant", "offline_dequant"))
def block_fp8_weight_only_matmul_2d(
    A: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    output_dtype: torch.dtype | None = None,
    gate: bool = False,
    act_fn: str | None = "silu",
    swiglu_alpha: float | None = None,
    swiglu_limit: float | None = None,
    simulate_unfused: bool = False,
    bias: torch.Tensor | None = None,
    save_pre_activation: bool = False,  # also return the fused GLU's (rows, 2N) pre-activation, for its backward
) -> List[torch.Tensor]:
    """Block/per-tensor FP8 weights with unquantized activations (ModelOpt FP8_PB_WO)."""
    assert A.dtype in (torch.bfloat16, torch.float16), "weight-only FP8 expects BF16/FP16 activations"
    assert A.is_contiguous(), "A must be contiguous"
    assert B.ndim == 2 and B.dtype == torch.float8_e4m3fn
    assert Bs.ndim == 2 or Bs.numel() == 1, "weight scales must be a 2D block grid or a scalar"
    rows, K = B.shape
    assert A.shape[-1] == K
    M = A.numel() // K
    N = rows // 2 if gate else rows

    # Prefill can instead dequantize the weight once (into cuBLAS when there is no GLU to fuse); the path tuner
    # times both per M bucket.
    if block_fp8_weight_only_matmul_2d.paths.choose((N, K, M.bit_length(), gate, str(A.dtype))) == "offline_dequant":
        weights = dequant_block_fp8_weight(B, Bs, A.dtype, gate=gate)
        # no GLU to fuse (ungated, or the raw gate|up output): cuBLAS over the dequantized rows
        if (not gate or act_fn is None) and output_dtype in (None, A.dtype) and (bias is None or bias.dtype == A.dtype):
            return _cublas_linear(A, weights, bias)
        return full_precision_matmul_2d(
            A,
            weights,
            output_dtype,
            gate,
            act_fn,
            swiglu_alpha,
            swiglu_limit,
            simulate_unfused,
            bias=bias,
            save_pre_activation=save_pre_activation,
        )

    Bs, scale_block_n, scale_block_k = block_fp8_weight_scale_grid(B, Bs, gate)
    Bs = ue8m0_as_uint8(Bs)
    dtype = resolve_output_dtype(output_dtype, A, None)
    C = A.new_empty(A.shape[:-1] + (gate_out_cols(N, gate, act_fn),), dtype=dtype)
    a_descriptor = maybe_descriptor(A.view(M, K), [1, 32])
    b_descriptor = weight_descriptor(B, [1, 32])

    pre_act = pre_activation_buffer(M, N, C, save_pre_activation and gate and act_fn is not None)
    with device_context(A.device):
        bias_stride_e, bias_stride_n = bias_strides(bias)
        compile_time_only_triton_wrap(block_fp8_weight_only_matmul_2d_kernel)[
            lambda meta: (triton.cdiv(M, meta["BLOCK_SIZE_M"]), triton.cdiv(N, meta["BLOCK_SIZE_N"]))
        ](
            A,
            a_descriptor,
            B,
            b_descriptor,
            Bs,
            C,
            bias,
            pre_act,
            M,
            N,
            K,
            # M=2 and M=3/4 need different one-tile swaps and cached configs.
            max(int(M) - 1, 0).bit_length(),
            A.stride(-2),
            A.stride(-1),
            B.stride(0),
            B.stride(1),
            Bs.stride(0),
            Bs.stride(1),
            C.stride(-2),
            C.stride(-1),
            bias_stride_e,
            bias_stride_n,
            *pre_activation_strides(pre_act),
            BLOCK_N=scale_block_n,
            BLOCK_K=scale_block_k,
            GATE=gate,
            ACT_FN=act_fn,
            SWIGLU_ALPHA=swiglu_alpha,
            SWIGLU_LIMIT=swiglu_limit,
            SIMULATE_UNFUSED=simulate_unfused,
            INTERMEDIATE_DTYPE=tl_dtype(dtype),
            GATE_SCALES=gate and Bs.shape[0] > 1,
            SCALE_POST=scale_block_k >= K,
            **pdl_launch_kwargs(),
        )

    return with_pre_activation([C], pre_act)


@compile_time_only_triton_op(
    add_op_namespace_prefix("int_weight_only_matmul_2d"),
    mutates_args=(),
    opaque=True,
)
@path_autotune(("inline_dequant", "offline_dequant", "inline_quant", "offline_quant"))
def int_weight_only_matmul_2d(
    A: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    output_dtype: torch.dtype | None = None,
    gate: bool = False,
    act_fn: str | None = "silu",
    swiglu_alpha: float | None = None,
    swiglu_limit: float | None = None,
    simulate_unfused: bool = False,
    b_zero: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    b_perm: torch.Tensor | None = None,
    a_pre_quant_scale: torch.Tensor | None = None,
    a_scale: torch.Tensor | None = None,
    b_scale2: torch.Tensor | None = None,
    save_pre_activation: bool = False,  # also return the fused GLU's (rows, 2N) pre-activation, for its backward
) -> List[torch.Tensor]:
    """Dense integer GEMM with interleaved uint32 weights and optional fused GLU.

    Weight width follows from the packed shape. Dequantization rounds `(q - zero) * scale`
    in the scale dtype before casting to the activation dtype. `b_perm` gathers act-order
    columns after the optional input smoothing; calibrated recipes quantize this prepared input.
    Prefill can dequantize weights once per call; decode keeps conversion inline.
    """
    bits = validate_int_operands(A, B, Bs, b_zero, b_perm, a_scale, b_scale2)
    smoothquant = a_scale is not None and b_scale2 is None
    a_scale = normalize_global_scale(a_scale, 1)
    b_scale2 = normalize_global_scale(b_scale2, 1)
    output_dtype = resolve_output_dtype(output_dtype, A, None)
    rows, _ = B.shape
    K = A.shape[-1]
    M = A.numel() // K
    N = rows // 2 if gate else rows
    # A calibrated activation can be quantized on load, saving the separate pass's launch (1.6us of the ModelOpt
    # W4A8 6144x4096 M=1 call), or once up front rather than once per N tile: the path tuner times both.
    quantize_on_load = (
        a_scale is not None
        and b_perm is None
        and a_pre_quant_scale is None
        and int_weight_only_matmul_2d.paths.choose(
            (N, K, M.bit_length(), bits, str(A.dtype), smoothquant), offered=("inline_quant", "offline_quant")
        )
        == "inline_quant"
    )
    # Prefill can instead dequantize the weight once into cuBLAS: weight-only to the activation dtype (bitwise the
    # same), W4A8 to its E4M3 weight for the FP8 tensorwise GEMM (ModelOpt's two-level weight, the activation
    # quantized as the Triton arm's offline pass does; nemotron qkv, B200: M=8192 621 -> 186us, M=64 24.1 ->
    # 19.4us). Where that
    # pays depends on M and the weight shape (B200, graph, weight-only: from M=512 at 4096x4096, yet only from M=8192
    # on smaller projections), so the path tuner times both per M bucket.
    fp8_cublas_eligible = (
        b_scale2 is not None
        and is_sm10x()
        and hasattr(torch.nn.functional, "scaled_mm")
        and (output_dtype == torch.bfloat16 and K % 16 == 0 and N % 16 == 0)
    )
    offline_dequant = (
        ((a_scale is None and A.ndim == 2 and output_dtype == A.dtype) or fp8_cublas_eligible)
        and not gate
        and bias is None
        and int_weight_only_matmul_2d.paths.choose(
            (N, K, M.bit_length(), bits, str(A.dtype), a_scale is None), offered=("inline_dequant", "offline_dequant")
        )
        == "offline_dequant"
    )

    if (b_perm is not None or a_pre_quant_scale is not None or a_scale is not None) and (
        offline_dequant or not quantize_on_load
    ):
        A = permute_act_cols(A, b_perm, a_pre_quant_scale, a_scale, torch.int8 if smoothquant else FP8_DTYPE)

    assert A.is_contiguous(), "A must be contiguous (the host-TMA descriptor arm reads its box)"

    if offline_dequant and a_scale is None:
        return _cublas_linear(A, dequantize_int_weight(B, Bs, K, b_zero, dtype=A.dtype))

    if offline_dequant:
        weight = dequantize_int_weight(B, Bs, K, b_zero, dtype=FP8_DTYPE, global_scale=b_scale2)
        out = _scaled_mm_2d(A.view(M, K), a_scale, weight, b_scale2, None, None, "fp8")
        return [out.view(*A.shape[:-1], N)]

    C = A.new_empty(A.shape[:-1] + (gate_out_cols(N, gate, act_fn),), dtype=output_dtype)
    # placeholder boxes, rebound per tuned config by rebind_tiled_descriptors
    a_descriptor = maybe_descriptor(A.view(M, K), [1, 32])
    b_descriptor = weight_descriptor(B, [1, 32])

    # no split-K: its arrival counters need zeroing, a memset node per CUDA-graph replay with no producer kernel to fold
    # it into, which costs more than the split saves (Qwen2.5-7B GPTQ INT4 qkv decode, cold weights, graph: 12.2 split
    # vs 8.2us unsplit; eager the split was 0.45us ahead)
    def grid(META):
        return (triton.cdiv(M, META["BLOCK_SIZE_M"]), triton.cdiv(N, META["BLOCK_SIZE_N"]))

    pre_act = pre_activation_buffer(M, N, C, save_pre_activation and gate and act_fn is not None)
    with device_context(A.device):
        bias_stride_e, bias_stride_n = bias_strides(bias)
        compile_time_only_triton_wrap(int_weight_only_matmul_2d_kernel)[grid](
            A,
            a_descriptor,
            a_scale,
            B,
            b_descriptor,
            Bs,
            b_zero,
            b_scale2,
            C,
            bias,
            pre_act,
            M,
            N,
            K,
            # M=2 and M=3 need different matched row tiles and cached configs.
            max(int(M) - 1, 0).bit_length(),
            A.stride(-2),
            A.stride(-1),
            B.stride(0),
            B.stride(1),
            Bs.stride(0),
            Bs.stride(1),
            *(b_zero.stride() if b_zero is not None else (0, 0)),
            C.stride(-2),
            C.stride(-1),
            bias_stride_e,
            bias_stride_n,
            *pre_activation_strides(pre_act),
            SCALE_GROUP_K=K // Bs.shape[1],
            INT_BITS=bits,
            ACT_QUANT=("int8" if smoothquant else "fp8") if quantize_on_load else None,
            GATE=gate,
            ACT_FN=act_fn,
            SWIGLU_ALPHA=swiglu_alpha,
            SWIGLU_LIMIT=swiglu_limit,
            SIMULATE_UNFUSED=simulate_unfused,
            INTERMEDIATE_DTYPE=tl_dtype(output_dtype),
            **pdl_launch_kwargs(),
        )

    return with_pre_activation([C], pre_act)


# ── torch scaled_mm fast path (2D dense, Blackwell) ──────────────────────────
#
# cuBLAS's block-scaled GEMM beats our Triton 2D kernel at EVERY measured M on the
# quantized-activation MX formats (B200, N=18432 K=6144, 200-trial tunes, 2026-08-27):
#     mxfp8  M=16 3.42x   M=256 3.17x   M=1024 1.57x   M=4096 1.55x   M=8192 1.42x
#     nvfp4  M=16 4.83x   M=256 4.15x   M=1024 2.48x   M=4096 1.81x   M=8192 1.80x
# and its bf16 output is bit-identical to ours at every checked shape (same offline act
# quant feeds both, fp32 accumulate). Only the M=1 swap-AB decode dispatch stays ahead
# (18.4us vs ~33), so the route floor is M >= 2.
#
# Per-tensor static FP8 wins at EVERY M, decode included, so that arm has no floor (B200,
# N=12288 K=4096, `quantize_rows_static` feeding both arms, cudagraph):
#     M=1 12.2us vs 14.0   M=8 9.8 vs 13.0   M=64 8.9 vs 12.0   M=512 23.2 vs 34.1
#     M=8192 320.5us vs 413.0
# GEMM alone that is 2807 TFLOP/s against our 1993, and cuBLAS lands within 1.4% of its own
# big-square best case (2846) — the 2-CTA + TMA warp-specialized architecture we cannot reach
# from Triton, not a tuning gap. Relerr 1.2e-5 against the Triton arm.
#
# Inductor before torch 2.14 refuses to lower scaled_mm with SWIZZLE_32_4_4 scales ("does not yet
# support non-trivial swizzles"); 2.14 and 2.15 hand the call back to the eager op. It never sees the call: the routes
# run inside the OPAQUE ops, which dynamo captures as leaves, so compiled callers get the cuBLAS
# path at runtime and eager pays no op dispatch. F.scaled_mm has no autograd formula while our ops
# carry registered dgrads, so differentiating callers fall through to the Triton ops. CUDA-graph
# capture is fine (measured under do_bench_cudagraph).

# Where a route is valid, the op's path tuner times it against the Triton kernel per M bucket: neither wins everywhere
# (UE8M0 block FP8, B200, N=12288 K=4096, graph: Triton through M=256, cuBLAS from 320; row-wise FP8: Triton at
# decode, cuBLAS from about M=256).


def _scaled_mm_2d(
    Aq: torch.Tensor,
    As: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    g_a: torch.Tensor | None,
    g_b: torch.Tensor | None,
    fmt: str,
) -> torch.Tensor:
    """``F.scaled_mm`` in the format's scaling; inside an opaque op's fake impl only the output is
    allocated, as the Triton launches are skipped there."""
    if launches_skipped():
        return Aq.new_empty(Aq.shape[0], B.shape[0], dtype=torch.bfloat16)
    F = torch.nn.functional
    ST, SW = F.ScalingType, F.SwizzleType
    if fmt == "fp8":  # one fp32 per operand, or one per row of each (per token / per output row)
        scaling = ST.TensorWise if Bs.numel() == 1 else ST.RowWise
        return F.scaled_mm(
            Aq,
            B.t(),
            As.reshape(()) if Bs.numel() == 1 else As.reshape(-1, 1),
            scaling,
            Bs.reshape(()) if Bs.numel() == 1 else Bs.reshape(1, -1),
            scaling,
            output_dtype=torch.bfloat16,
        )
    if fmt == "mxfp8":
        return F.scaled_mm(
            Aq,
            B.t(),
            As.view(torch.float8_e8m0fnu),
            ST.BlockWise1x32,
            Bs.view(torch.float8_e8m0fnu),
            ST.BlockWise1x32,
            swizzle_a=SW.SWIZZLE_32_4_4,
            swizzle_b=SW.SWIZZLE_32_4_4,
            output_dtype=torch.bfloat16,
        )
    one = torch.ones((), device=Aq.device, dtype=torch.float32)
    FP4 = torch.float4_e2m1fn_x2
    return F.scaled_mm(
        Aq.view(FP4),
        B.view(FP4).t(),
        [As.view(torch.float8_e4m3fn), one if g_a is None else g_a.reshape(()).float()],
        [ST.BlockWise1x16, ST.TensorWise],
        [Bs.view(torch.float8_e4m3fn), one if g_b is None else g_b.reshape(()).float()],
        [ST.BlockWise1x16, ST.TensorWise],
        swizzle_a=[SW.SWIZZLE_32_4_4, SW.NO_SWIZZLE],
        swizzle_b=[SW.SWIZZLE_32_4_4, SW.NO_SWIZZLE],
        output_dtype=torch.bfloat16,
    )


def _smm_reject(reason):
    if os.environ.get("FINEGRAINED_SCALED_MM_DEBUG"):
        print(f"[scaled_mm route] rejected: {reason}", flush=True)
    return None


def _torch_scaled_mm_2d_tensor_wise(A, B, As, Bs, activation_format, out_dtype, paths, activation_scale_ub=None):
    """The scaled_mm route for the K-constant FP8 scales, or ``None`` to take the Triton ops.

    One fp32 value per operand IS scaled_mm's ``TensorWise`` and one per row of each its
    ``RowWise``, so this arm needs neither swizzled scales nor a block-aligned K:
    - per-tensor weights with a STATIC activation scale (``TensorWise``);
    - row-wise weights with per-token activations, derived here by the same quant the Triton
      arm runs, or handed in pre-quantized (``RowWise``).
    Where it is valid, ``paths`` (the op's path tuner) decides between it and the Triton kernel.
    """
    if os.environ.get("FINEGRAINED_DISABLE_SCALED_MM"):
        return _smm_reject("env-disabled")
    if not is_sm10x():
        return _smm_reject("not-sm10x")
    if not (hasattr(torch.nn.functional, "scaled_mm") and hasattr(torch.nn.functional, "ScalingType")):
        return _smm_reject("no-F.scaled_mm")
    if activation_format not in (None, "fp8"):
        return _smm_reject("activation_format")
    if out_dtype is not torch.bfloat16:
        return _smm_reject("out-dtype")
    K = A.shape[-1]
    M = A.numel() // K
    rowwise = is_rowwise(B, Bs)
    if rowwise:
        if As is not None and As.numel() != M:
            return _smm_reject("static activation scale on row-wise weights")
    elif As is None or As.numel() != 1:
        return _smm_reject("not-static-per-tensor")
    if (As is not None and As.dtype is not torch.float32) or Bs.dtype is not torch.float32:
        # a UE8M0 container's scalar is an EXPONENT, which TensorWise would read as a multiplier
        return _smm_reject("non-fp32 scale")
    if K % 16 or B.shape[0] % 16:
        return _smm_reject("shape")
    if B.stride(-1) != 1 or (B.storage_offset() * B.element_size()) % 16:
        return _smm_reject("weight-layout")
    if paths.choose((B.shape[0], K, M.bit_length(), rowwise, str(A.dtype))) != "cublas":
        return _smm_reject("tuned to Triton")
    if rowwise:
        Aq, As, _, _ = tensor_wide_act_operands(A.reshape(M, K), As, activation_scale_ub=activation_scale_ub)
    else:
        As = As.reshape(-1).float()
        Aq = A.reshape(M, K) if A.dtype == FP8_DTYPE else quantize_rows_static(A.reshape(M, K), As)
    if (Aq.storage_offset() * Aq.element_size()) % 16:
        return _smm_reject("activation-alignment")
    out = _scaled_mm_2d(Aq, As.contiguous(), B, Bs.contiguous(), None, None, "fp8")
    return out.reshape(*A.shape[:-1], B.shape[0])


def _torch_scaled_mm_2d_block(A, B, Bs, block_size, out_dtype, paths):
    """The scaled_mm route for 128x128 block FP8, or ``None`` to take the Triton kernel. Same activation quant as the
    Triton kernel, fp32 accumulate.
    - sm_90: cuBLAS's block-scaled GEMM (``1 x 128`` activation, ``128 x 128`` weight fp32 scales), which promotes each
      block's partial in the warpgroup MMA pipeline: from M=256 it runs 2-3x the Triton kernel (H200, N=2048-6144,
      K=2048-7168, cold weights, CUDA graph); below M=16 cuBLAS has no kernel and Triton wins anyway.
    - sm_10x (UE8M0 scales, the DeepGEMM-Blackwell checkpoints): cuBLAS's MXFP8 GEMM, a power-of-two block scale being
      an MX group-32 scale repeated over its block (the activation quant writes each ``1 x 128`` scale into its four
      swizzled group-32 slots, the weight's ``128 x 128`` grid expands to one row per weight row), bit-identical;
      DeepSeek-V4 qkv prefill (B200, M=8192 N=12288 K=4096) GEMM 489 -> 288 us. Blackwell has no cuBLAS fp32-scale
      block GEMM."""

    if os.environ.get("FINEGRAINED_DISABLE_SCALED_MM"):
        return _smm_reject("env-disabled")

    if not (is_sm10x() or is_sm90()):
        return _smm_reject("arch")

    if not (hasattr(torch.nn.functional, "scaled_mm") and hasattr(torch.nn.functional, "ScalingType")):
        return _smm_reject("no-F.scaled_mm")

    bs_u8 = ue8m0_as_uint8(Bs)

    if is_sm10x() and bs_u8.dtype != torch.uint8:
        return _smm_reject("fp32 block scale")  # not a power of two: no MX form

    if list(block_size) != [128, 128]:
        return _smm_reject("block")

    if out_dtype is not torch.bfloat16:
        return _smm_reject("out-dtype")

    N, K = B.shape
    M = A.numel() // K

    if K % 128 or N % 128:
        return _smm_reject("shape")

    if B.stride(-1) != 1:
        return _smm_reject("weight-layout")

    if is_sm90() and M < 16:
        return _smm_reject("rows")

    if paths.choose((N, K, M.bit_length(), str(A.dtype))) != "cublas":
        return _smm_reject("tuned to Triton")

    if is_sm90():
        Aq, As = fp8_act_quant_block_dynamic(A.reshape(M, K), 128)
        F = torch.nn.functional
        out = F.scaled_mm(
            Aq,
            B.t(),
            As.t().contiguous().t(),
            F.ScalingType.BlockWise1x128,  # cuBLAS takes M-major activation scales
            Bs.float().t(),
            F.ScalingType.BlockWise128x128,
            swizzle_a=F.SwizzleType.NO_SWIZZLE,
            swizzle_b=F.SwizzleType.NO_SWIZZLE,
            output_dtype=torch.bfloat16,
        )
        return out.reshape(*A.shape[:-1], N)

    Aq, As = fp8_act_quant_block_dynamic(A.reshape(M, K), 128, use_ue8m0=True, swizzled=True)
    weight_rows = torch.arange(N, device=B.device, dtype=torch.int32) // 128
    Bs_mx = swizzle_mx_scales(bs_u8.repeat_interleave(4, dim=1), gather_idx=weight_rows)
    out = _scaled_mm_2d(Aq, As, B, Bs_mx, None, None, "mxfp8")
    return out.reshape(*A.shape[:-1], N)


def _torch_scaled_mm_2d(A, B, As, Bs, activation_format, a_global_scale, b_global_scale, out_dtype, paths):
    """The scaled_mm route, or ``None`` to take the Triton ops. Offered where the semantics are identical, and taken
    where ``paths`` (the op's path tuner) measured it faster: plain ungated GEMM, quantized activations in
    the WEIGHT's fmt, SWIZZLE_32_4_4 weight scales (Blackwell scaled_mm rejects row-major
    outright), bf16 out, eager, no grad."""
    if os.environ.get("FINEGRAINED_DISABLE_SCALED_MM"):
        return _smm_reject("env-disabled")
    if not is_sm10x():
        return _smm_reject("not-sm10x")
    if not (hasattr(torch.nn.functional, "scaled_mm") and hasattr(torch.nn.functional, "ScalingType")):
        return _smm_reject("no-F.scaled_mm")
    fmt = weight_format(B, Bs)
    if fmt not in ("mxfp8", "nvfp4") or activation_format == "bf16":
        return _smm_reject("format/activation_format")
    if (a_global_scale is not None and a_global_scale.numel() > 1) or (
        b_global_scale is not None and b_global_scale.numel() > 1
    ):
        # scaled_mm's second level is one TensorWise value per operand, so a gate|up stack whose
        # halves carry their own global has no form here — the Triton kernels fold it by column
        return _smm_reject("multi-valued global")
    # None follows the weights; resolve it before comparing (the bench and the integrations pass it)
    if resolve_activation_format(activation_format, B, Bs) != fmt:
        return _smm_reject("format-mismatch-after-resolve")
    if Bs.ndim != 5:  # affine (row-major) scales: scaled_mm rejects them on Blackwell
        return _smm_reject("affine-Bs")
    if out_dtype is not torch.bfloat16:
        return _smm_reject("out-dtype")
    M = A.numel() // A.shape[-1]
    group = 32 if fmt == "mxfp8" else 16
    K = A.shape[-1] if As is None else (A.shape[-1] * (2 if fmt == "nvfp4" else 1))
    if K % group or B.shape[0] % 16:
        return _smm_reject("shape")
    if As is not None and As.ndim != 5:
        return _smm_reject("affine-As")  # pre-quantized activations must arrive with swizzled scales too
    if (
        paths.choose((B.shape[0], K, M.bit_length(), fmt, As is None, str(A.dtype)), offered=("triton", "cublas"))
        != "cublas"
    ):
        return _smm_reject("tuned to Triton")
    if fmt == "mxfp8":
        Aq = A.reshape(M, K) if As is not None else None
        if Aq is None:
            Aq, As = mxfp8_act_quant(A.reshape(M, K), swizzled=True)
    else:
        Aq = A.reshape(M, K // 2) if As is not None else None
        if Aq is None:
            Aq, As = nvfp4_act_quant(A.reshape(M, K), swizzled=True, global_scale=a_global_scale)[:2]
    out = _scaled_mm_2d(Aq, As, B, Bs, a_global_scale, b_global_scale, fmt)
    return out.reshape(*A.shape[:-1], B.shape[0])


def matmul_2d(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor | None = None,
    Bs: torch.Tensor | None = None,
    *,
    bias: torch.Tensor | None = None,  # (E, N_out) per-expert output bias; (N_out,) for 2D
    activation_format: str | None = None,
    activation_scale_ub: float | None = None,
    gate: bool = False,
    act_fn: str | None = "silu",
    swiglu_alpha: float | None = None,
    swiglu_limit: float | None = None,
    quantize_output: bool = False,
    simulate_unfused: bool = False,
    output_dtype: torch.dtype | None = None,
    a_global_scale: torch.Tensor | None = None,
    b_global_scale: torch.Tensor | None = None,
    b_scale_exceptions: torch.Tensor | None = None,
    b_scale_exception_offsets: torch.Tensor | None = None,
    output_global_scale: torch.Tensor | None = None,
    b_zero: torch.Tensor | None = None,
    b_perm: torch.Tensor | None = None,
    a_pre_quant_scale: torch.Tensor | None = None,
    svdquant_lora_a: torch.Tensor | None = None,
    svdquant_lora_b: torch.Tensor | None = None,
) -> torch.Tensor | list[torch.Tensor]:
    """Dense (2D) quantized matmul dispatcher (W8A8 FP8, W4A8/W4A4 FP4) — the single-GEMM sibling of
    ``matmul_grouped``/``matmul_batched``, taking the same ``As``/``Bs`` scale spec,
    ``activation_format`` / gate|up fusion kwargs, and inferred quant block (no ``block_size`` argument — it
    falls out of the weight-scale shape, so the data can't disagree with a parameter).

    ``As`` is the activation block-scale spec, same as the routed ops: ``None`` → the op quantizes raw
    ``A`` dynamically; a per-tensor scalar → static (calibrated) FP8 activation scale; block scales →
    pre-quantized ``A``. ``Bs`` is the weight block scale. ``a_global_scale``/``b_global_scale`` are the
    two-level NVFP4 per-tensor second-level scales (calibrated ``input_scale`` ``g_a`` and
    ``weight_scale_2`` ``g_b``) — provided, never computed; the op folds ``g_a·g_b`` onto the
    accumulator (``a_global_scale`` rides raw ``A`` or a pre-quantized ``As`` alike).
    ``output_global_scale`` (NVFP4 requant only) is the NEXT proj's provided ``input_scale``:
    the fused requant normalizes the GLU intermediate by it, returning ``(C, Cs)`` the down-proj
    consumes as ``As=Cs, a_global_scale=output_global_scale``. ``b_zero`` is an integer weight's zero points
    (``None``: symmetric) and ``b_perm`` its act-order K order (``None``: natural).

    ``activation_format`` is the activations' quantization: ``None`` (default) = the weights' own
    format, ``"bf16"`` = weight-only (no activation quant), or an explicit ``"fp8"`` / ``"mxfp8"`` /
    ``"mxfp4"`` / ``"nvfp4"`` (``"mxfp8"`` on MXFP4 weights = the W4A8 chain; ``check_activation_format``
    has the per-family matrix). ``gate=True`` reads ``B`` as the interleaved ``(2N, K)`` gate|up weight and
    fuses the ``act_fn`` GLU (``swiglu_alpha``/``swiglu_limit`` its clamped variant), returning the
    ``[..., N]`` intermediate (``act_fn=None``: the raw ``[..., 2N]`` gate|up output instead);
    ``quantize_output=True`` (MX weights only) stores that intermediate in
    ``activation_format`` and returns ``(C, Cs)`` for the next op.

    ``svdquant_lora_a`` (rank, K) and ``svdquant_lora_b`` (N_out, rank) add ModelOpt's
    BF16 low-rank correction to dense NVFP4 W4A4. Both branches read the smoothed input before
    quantization. The correction is fused before GLU/requant; gate/up factor rows use the same
    interleaved order as B. ``simulate_unfused=True`` also matches ModelOpt's materialized
    BF16 linear outputs and addition; otherwise the final sum stays FP32 until the output cast.
    This recipe currently supports inference only.

    Routes by weight dtype + inferred block:
    - ``Bs`` None → full-precision.
    - uint32 words → integer GEMM.
    - MX/NVFP4 (int8/E4M3 weights with UE8M0 group-32 or E4M3 group-16 ``Bs``) →
      ``mx_dynamic_matmul``.
    - tensor-wide or row-wise FP8 (scalar or ``(N, 1)`` ``Bs``) → ``w8a8_tensor_dynamic_fp8_matmul``.
    - block FP8 → the static variant when ``As`` is a per-tensor scalar, else dynamic.
    - CSF-compressed NVFP4 weight scales (``prepare_nvfp4_csf_scales``): ``Bs`` is the fixed
      stream, ``b_scale_exceptions``/``b_scale_exception_offsets`` its exceptions and expert
      offsets; the op decodes them before the GEMM.

    ``activation_scale_ub`` caps the dynamic per-token amax for row-wise FP8;
    it requires raw activations and applies before conversion to E4M3.
    """
    save_pre_activation = needs_pre_activation(A, gate, act_fn)
    if b_scale_exceptions is not None:  # one prepared matrix decodes as a 1-expert stack
        Bs = csf_weight_scales(Bs, b_scale_exceptions, b_scale_exception_offsets)[0]
    validate_quantization_args(
        A,
        As,
        B,
        Bs,
        a_global_scale,
        b_global_scale,
        output_global_scale,
        b_zero,
        b_perm,
        a_pre_quant_scale,
        activation_format,
        quantize_output,
        activation_scale_ub,
    )
    assert act_fn is not None or not quantize_output, "the raw gate|up output (act_fn=None) is not requantized"
    validate_svdquant_operands(
        A, B, As, Bs, activation_format, output_dtype, svdquant_lora_a, svdquant_lora_b, a_pre_quant_scale
    )

    def _unwrap(ret: list[torch.Tensor]) -> torch.Tensor | tuple[torch.Tensor, ...]:
        # tuple, matching the routed siblings — callers branch on isinstance(out, tuple)
        return dispatcher_outputs(ret, save_pre_activation)

    if Bs is None:  # unquantized BF16/FP16 weights — plain dot, no scales
        assert As is None and a_global_scale is None and activation_format in (None, "bf16") and not quantize_output, (
            "the full-precision path (Bs=None) takes no activation scale or quantized activation format"
        )
        return _unwrap(
            full_precision_matmul_2d(
                A,
                B,
                output_dtype,
                gate,
                act_fn,
                swiglu_alpha,
                swiglu_limit,
                simulate_unfused,
                bias=bias,
                save_pre_activation=save_pre_activation,
            )
        )

    if B.dtype in INT_WEIGHT_DTYPES:  # integer words: weight-only
        return _unwrap(
            int_weight_only_matmul_2d(
                A,
                B,
                Bs,
                output_dtype,
                gate,
                act_fn,
                swiglu_alpha,
                swiglu_limit,
                simulate_unfused,
                b_zero=b_zero,
                bias=bias,
                b_perm=b_perm,
                a_pre_quant_scale=a_pre_quant_scale,
                a_scale=As,
                b_scale2=b_global_scale,
                save_pre_activation=save_pre_activation,
            )
        )

    if is_mx(B, Bs):
        if activation_format == "bf16":  # weight-only: raw bf16 activation, MX weight upcast in-MMA
            assert As is None and a_global_scale is None and not quantize_output, (
                "weight-only (activation_format='bf16') takes a raw bf16 activation, no As/global/requant"
            )
            assert output_global_scale is None, (
                "weight-only has no requant epilogue for output_global_scale to normalize"
            )
            return _unwrap(
                mx_weight_only_matmul_2d(
                    A,
                    B,
                    Bs,
                    output_dtype,
                    gate,
                    act_fn,
                    swiglu_alpha,
                    swiglu_limit,
                    simulate_unfused,
                    b_global_scale=b_global_scale,
                    bias=bias,
                    save_pre_activation=save_pre_activation,
                )
            )
        return _unwrap(
            mx_dynamic_matmul(
                A,
                B,
                As,
                Bs,
                output_dtype,
                activation_format,
                gate,
                act_fn,
                swiglu_alpha,
                swiglu_limit,
                simulate_unfused,
                quantize_output,
                a_global_scale,
                b_global_scale,
                output_global_scale,
                bias=bias,
                a_pre_quant_scale=a_pre_quant_scale,
                svdquant_lora_a=svdquant_lora_a,
                svdquant_lora_b=svdquant_lora_b,
                save_pre_activation=save_pre_activation,
            )
        )
    if activation_format == "bf16":
        assert As is None and not quantize_output, "weight-only takes raw activations without requantization"
        return _unwrap(
            block_fp8_weight_only_matmul_2d(
                A,
                B,
                Bs,
                output_dtype,
                gate,
                act_fn,
                swiglu_alpha,
                swiglu_limit,
                simulate_unfused,
                bias=bias,
                save_pre_activation=save_pre_activation,
            )
        )
    # FP8 activations are always E4M3 with the weight-implied scale granularity, so "fp8" is a
    # no-op format name (accepted for symmetry with the MoE ops); no other name applies here.
    assert activation_format in (None, "fp8"), f"FP8-weight activations are E4M3 ('fp8'), got {activation_format!r}"
    assert not quantize_output, "quantize_output (fused-requant gate|up output) is MX-only"
    # Infer the FP8 quant block from the weight-scale shape (scalar Bs = tensor-wide). The contraction
    # dim K tiles evenly, so block_k is exact; N may be non-aligned (a partial last block, so
    # N % Bs.shape[0] != 0 and plain division would under-count) — recover block_n from the even dim,
    # the square-block convention for these FP8 weights.
    if Bs.numel() == 1 or is_rowwise(B, Bs):
        block_size = None
    else:
        block_k = B.shape[1] // Bs.shape[1]
        block_n = B.shape[0] // Bs.shape[0] if B.shape[0] % Bs.shape[0] == 0 else block_k
        block_size = [block_n, block_k]
    if block_size is None:  # K-constant weight scale: per tensor or per row
        return _unwrap(
            w8a8_tensor_dynamic_fp8_matmul(
                A,
                B,
                Bs,
                As,
                output_dtype,
                gate,
                act_fn,
                swiglu_alpha,
                swiglu_limit,
                simulate_unfused,
                bias=bias,
                activation_scale_ub=activation_scale_ub,
                save_pre_activation=save_pre_activation,
            )
        )
    # Block-wise FP8: a per-tensor scalar As is the static (calibrated) activation scale; else dynamic.
    if As is not None:
        assert As.numel() == 1, "block-wise FP8 As is a per-tensor static scale (scalar)"
        return _unwrap(
            w8a8_block_static_fp8_matmul(
                A,
                B,
                As,
                Bs,
                block_size,
                output_dtype,
                gate,
                act_fn,
                swiglu_alpha,
                swiglu_limit,
                simulate_unfused,
                bias=bias,
                save_pre_activation=save_pre_activation,
            )
        )
    return _unwrap(
        w8a8_block_dynamic_fp8_matmul(
            A,
            B,
            Bs,
            block_size,
            output_dtype,
            gate,
            act_fn,
            swiglu_alpha,
            swiglu_limit,
            simulate_unfused,
            bias=bias,
            save_pre_activation=save_pre_activation,
        )
    )
