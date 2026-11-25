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


from typing import List

import torch
import triton
import triton.language as tl


from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from .autotune import bayesian_autotune, path_autotune
from .autotune.timing import gemm_cold_banks
from ._ops import add_op_namespace_prefix
from .compat import (
    FP8_DTYPE,
    MX_SCALE_GROUP_K,
    NVFP4_SCALE_GROUP_K,
    NIBBLES_PER_BYTE,
    compile_time_only_triton_op,
    compile_time_only_triton_wrap,
    device_context,
    get_accelerator_autotuning_configs,
    clone_config,
    narrow_scalar_autotuning_configs,
    tl_dtype,
    pdl_launch_kwargs,
    block_fp8_scale_mode_configs,
    int_scale_mode_configs,
)
from .descriptors import batched_weight_descriptor, rebind_batched_mx_bs_descriptor, rebind_batched_weight_descriptor
from .formats import (
    block_fp8_weight_scale_grid,
    validate_quantization_args,
    global_scale_stride,
    gate_out_cols,
    normalize_global_scale,
    e2m1_as_uint8,
    expert_weight_shape,
    is_mx,
    is_per_expert_global,
    mx_scale_family,
    normalize_per_expert_scale,
    resolve_activation_format,
    resolve_output_dtype,
    row_scale_stride,
    ue8m0_as_uint8,
    validate_dense_operands,
    weight_block_size,
    validate_int_operands,
    INT_WEIGHT_DTYPES,
)
from .epilogue import (
    fused_glu,
    pre_activation_buffer,
    pre_activation_strides,
    with_pre_activation,
    dispatcher_outputs,
    needs_pre_activation,
)
from .quant import (
    fp8_act_quant_block_dynamic,
    MX_ACT_QUANT,
    prepare_fp8_mx_inputs,
    permute_routed_rows,
    static_expert_act_operands,
    tensor_wide_act_operands,
)
from .swizzle import swizzled_scale_descriptor
from .scheduling import is_off_rank, routed_expert_start
from .mma import (
    block_dynamic_dot,
    block_fp8_weight_only_dot,
    fp8_dot,
    mx_compute,
    mx_weight_only_compute,
    plain_dot,
    static_dot,
    MMA_N_ATOM,
    int_weight_only_compute,
)
from .loading.scales import apply_row_scale, weight_scale_rows, csf_weight_scales
from .loading.tiles import (
    advance_ptrs,
    load_act_block_dynamic,
    load_act_mx,
    gather_act_cols,
    load_act_k_permuted,
    load_act_plain,
    load_act_static,
    load_weight_block_dynamic,
    load_weight_int,
    load_weight_int_group,
    load_weight_mx,
    load_weight_plain,
    load_weight_static,
    operand_tile_ptrs,
    oriented_tile_ptrs,
    weight_tile_ptrs,
)
from .epilogue import acc_init, bias_strides, gemm_epilogue
from .pruners import (
    PATH_ANCHOR_AXES,
    block_fp8_scale_mode_pruner,
    fp8_dot_warp_pruner,
    dot_scaled_staging_pruner,
    block_fits_dim_pruner,
    block_within_dim_pruner,
    compose_pruners,
    descriptor_support_pruner,
    gate_tile_cap_pruner,
    mx_config_pruner,
    require_moe_dims_aligned,
    scale_subblock_pruner,
    single_row_tile_pruner,
    smem_pruner,
    swizzled_scale_config_pruner,
    weight_only_swap_scope_pruner,
    int_scale_group_tile_pruner,
    exact_memory_pruner,
    int_weight_only_batched_smem,
    mx_batched_smem,
    tensor_batched_smem,
    weight_only_grouped_tmem,
)


@triton.jit
def expert_setup(
    A,
    B,
    C,
    Bs,
    ExpertIds,
    top_k,
    ScatterIdx,
    stride_a_m,
    stride_b_e,
    stride_c_m,
    stride_bs_e,
    stride_eid,
    ADVANCE_BS: tl.constexpr = True,
):
    """Per-(row, expert) prologue shared by the batched kernels: read the program
    ids, look up the routed expert, and advance the A/B/C/Bs base pointers to this
    row's slice. Returns ``(batch_id, pid_n, expert_id, A, B, C, Bs, in_row, out_row)`` — the
    resolved source/destination rows fold the gather/scatter out of the kernel bodies.

    ``ADVANCE_BS=False`` leaves ``Bs`` at the buffer base (the mx scale leaf applies the expert
    offset itself — its swizzled path indexes by 128-row block, not the row-major expert stride).

    ``A``'s source row is ``batch_id // top_k`` (the gate_up reading unexpanded activations, one
    row per token for its ``top_k`` routed rows; ``top_k=1`` is row ``batch_id``); ``C``'s destination
    row is ``ScatterIdx[batch_id]`` when ``ScatterIdx`` is not None else ``batch_id`` — the same virtual
    gather/scatter ``matmul_grouped`` does, so the routed rows need no materialized copy.

    The caller must early-return on the EP sentinel (``is_off_rank``)
    before any load — the pointer arithmetic itself is harmless, only the loads on a
    non-local expert would be out of bounds."""
    batch_id = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    # Cast to int64 to prevent overflow on expert_id * stride_b_e.
    expert_id = tl.load(ExpertIds + batch_id * stride_eid).to(tl.int64)
    in_row = batch_id // top_k
    out_row = tl.load(ScatterIdx + batch_id).to(tl.int64) if ScatterIdx is not None else batch_id
    A = A + in_row * stride_a_m
    B = B + expert_id * stride_b_e
    C = C + out_row * stride_c_m
    if ADVANCE_BS:
        Bs = Bs + expert_id * stride_bs_e
    return batch_id, pid_n, expert_id, A, B, C, Bs, in_row, out_row


def with_weight_stream(configs):
    """Cross the weight-stream axis into a batched kernel's configs: ``B_MEMORY_MODE`` pointer or a
    host TMA descriptor over the expert stack (``batched_weight_descriptor``), the box re-bound per
    config after the config's own pre_hook."""

    def stream(config, mode):
        def pre_hook(nargs, own=config.pre_hook):
            if own is not None:
                own(nargs)
            rebind_batched_weight_descriptor(nargs)

        return clone_config(config, pre_hook=pre_hook, B_MEMORY_MODE=mode)

    return [stream(config, mode) for config in configs for mode in ("pointer", "host_descriptor")]


@triton.jit
def batched_weight_row(expert_id, pid_n, N, n_width: tl.constexpr, GATE: tl.constexpr):
    """The weight tile's first row in the expert stack viewed as one matrix — the TMA coordinate of
    ``batched_weight_descriptor`` (an expert spans ``2N`` rows under GATE)."""
    return (expert_id * (2 * N if GATE else N) + pid_n * n_width).to(tl.int32)


@bayesian_autotune(
    with_weight_stream(get_accelerator_autotuning_configs(swap_ab=True, tune_block_n=True)),
    # one winner per (shape, requant): requant narrows the legal tiles to the quant block, so a
    # shared entry could replay a sub-block winner on a launch whose output scale needs the block.
    # GATE stacks a 2*BN-wide dot — a distinct config space that must not share a winner.
    # BLOCK_N/BLOCK_K (the launch-pinned quant block) bound the legal tiles the same way —
    # two checkpoints at one shape with different blocks must not share a winner.
    ["N", "K", "S", "OUTPUT_FORMAT", "GATE", "BLOCK_N", "BLOCK_K"],
    n_trials=100,
    cold_banks=gemm_cold_banks,
    path_anchor_axes=PATH_ANCHOR_AXES,
    prune_configs_by={
        "early_config_prune": compose_pruners(
            scale_subblock_pruner(),
            fp8_dot_warp_pruner(),
            descriptor_support_pruner(),
        )
    },
)
@triton.jit
def w8a8_block_dynamic_fp8_matmul_batched_kernel(
    A,  # (S, K) E4M3 activations (pre-quantized once by the wrapper)
    As,  # (S, K // BLOCK_SIZE_K) fp32 per-row, per-K-block activation scales
    B,  # (num_experts, N, K) FP8 weights; under GATE the (num_experts, 2N, K) gate|up stack
    BDescriptor,  # host TMA descriptor over B viewed (E * rows, K_stored); read iff B_MEMORY_MODE != "pointer"
    Bs,  # (num_experts, N // BLOCK_SIZE_N, K // BLOCK_SIZE_K) weight scales (2N under GATE)
    C,  # (S, N) output; under an OUTPUT_FORMAT the FP8-requantized intermediate
    Cs,  # (S, N // BLOCK_SIZE_N) per-(row, block) output scale; written iff OUTPUT_FORMAT
    Bias,  # (E, N_out) per-expert output bias, N_out = 2N under GATE; read iff not None
    PreAct,  # (rows, 2N) gated pre-activation, written iff not None (the GLU backward's Z)
    ExpertIds,  # (S,) — which expert each batch element routes to
    ScatterIdx,  # (S,) int — batch_id -> destination row of C; read only when not None
    # Shape
    S,
    N,
    K,
    # Strides
    stride_a_m,
    stride_a_k,
    stride_as_m,
    stride_b_e,
    stride_b_k,
    stride_b_n,
    stride_bs_e,
    stride_bs_k,
    stride_bs_n,
    stride_c_m,
    stride_c_n,
    stride_cs_m,
    stride_cs_n,
    stride_bias_e,
    stride_bias_n,
    stride_pa_m,
    stride_pa_n,
    stride_eid,
    top_k,  # routed rows per source row of A: program batch_id reads row batch_id // top_k
    num_experts,
    # Meta-parameters. BLOCK_N/BLOCK_K are the QUANT block (one scale per (BLOCK_N, BLOCK_K) tile of
    # the weight); BLOCK_SIZE_* are the tuned COMPUTE tile. The N tile may subdivide the quant block
    # (BLOCK_SIZE_N <= BLOCK_N); the K tile is the quant block (one scale step per K iteration).
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr = "pointer",
    SWAP_AB: tl.constexpr = False,
    # Gate|up fusion epilogue (GATE=False -> plain batched GEMM, every arm below folds out)
    GATE: tl.constexpr = False,
    ACT_FN: tl.constexpr = "silu",
    SWIGLU_ALPHA: tl.constexpr = None,
    SWIGLU_LIMIT: tl.constexpr = None,
    # the output format name (None | "fp8")
    OUTPUT_FORMAT: tl.constexpr = None,
    SIMULATE_UNFUSED: tl.constexpr = False,
    INTERMEDIATE_DTYPE: tl.constexpr = tl.bfloat16,
    PDL: tl.constexpr = False,
):
    """Block-scale batched FP8 expert matmul kernel.

    Each program handles one routed token row and one N-tile, looking up the
    owning expert from ``ExpertIds``. Activations arrive pre-quantized (one wrapper
    pass — an inline quant would repeat per N-tile and pay a per-tile amax reduction).

    ``SWAP_AB`` (tuner axis, M=1 decode): load the weight output-rows-major ``[BN, BK]`` and put
    those rows in the MMA M dim, padding the single token to the N=16 atom; column 0 of the
    ``[BN, 16]`` accumulator is the result. No-swap keeps the token in M (padded to 16).

    ``GATE`` fuses the gate|up projection: ``B`` is the ``(E, 2N, K)`` gate|up weight with the
    two projections INTERLEAVED per row (gate even, up odd — ``split_gate_up`` is the inverse),
    run as two dots (the decode-validated form), SwiGLU-combined, and — under
    an ``OUTPUT_FORMAT`` — FP8-requantized into ``C`` + a per-(row, block) scalar ``Cs``. Every gate arm
    folds out at compile time; ``GATE=False`` is the plain GEMM, bit-identical."""
    if PDL:
        gdc_wait()
    batch_id, pid_n, expert_id, A, B, C, Bs, in_row, out_row = expert_setup(
        A,
        B,
        C,
        Bs,
        ExpertIds,
        top_k,
        ScatterIdx,
        stride_a_m,
        stride_b_e,
        stride_c_m,
        stride_bs_e,
        stride_eid,
    )
    # EP sentinel: row routed to a non-local expert; output is left uninit.
    if is_off_rank(expert_id, num_experts):
        return

    # One scale per quant block, broadcast over the tile, so an N tile narrower than BLOCK_N just
    # reads its own block: tile pid_n sits in block (pid_n * BLOCK_SIZE_N) // BLOCK_N, which is pid_n
    # when the tile IS the block. Narrower tiles multiply the N grid (see scale_subblock_pruner).
    n_width: tl.constexpr = 2 * BLOCK_SIZE_N if GATE else BLOCK_SIZE_N
    offs_bn = pid_n * n_width + tl.arange(0, n_width)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = operand_tile_ptrs(A, tl.arange(0, BLOCK_SIZE_M) * 0, offs_k, stride_a_m, stride_a_k, "pointer", True)
    as_ptrs = As + in_row * stride_as_m + tl.zeros((BLOCK_SIZE_M,), tl.int32)
    # One gate|up weight tile + one block-scale pointer, like every other kernel: the n_width
    # span shares a tile + a single dot, each row's scale block following from its global row.
    b_ptrs = weight_tile_ptrs(B, offs_bn, offs_k, stride_b_n, stride_b_k, SWAP_AB)
    bs_ptr = Bs
    bs_off = weight_scale_rows(offs_bn, BLOCK_N, GATE) * stride_bs_n
    acc = acc_init("dot", BLOCK_SIZE_M, n_width, SWAP_AB)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a, a_s = load_act_block_dynamic(a_ptrs, as_ptrs, None, None, 0, 0, 0, 0, 0, "pointer", False, False, False)
        w, b_s = load_weight_block_dynamic(
            b_ptrs,
            BDescriptor,
            bs_ptr + bs_off,
            None,
            0,
            0,
            batched_weight_row(expert_id, pid_n, N, n_width, GATE),
            k * BLOCK_SIZE_K,
            0,
            0,
            GATE,
            False,
            B_MEMORY_MODE,
            SWAP_AB,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
        )
        acc = block_dynamic_dot(acc, a, a_s, w, b_s, BLOCK_SIZE_K, SWAP_AB, False, True)
        a_ptrs, as_ptrs, b_ptrs, bs_ptr, _, _ = advance_ptrs(
            a_ptrs,
            as_ptrs,
            b_ptrs,
            bs_ptr,
            b_ptrs,
            bs_ptr,
            BLOCK_SIZE_K * stride_a_k,
            1,
            BLOCK_SIZE_K * stride_b_k,
            stride_bs_k,
            "pointer",
            "pointer",
            True,
            True,
            False,
        )

    if PDL:
        gdc_launch_dependents()
    gemm_epilogue(
        C,
        Cs,
        acc,
        out_row,
        pid_n,
        0,
        out_row,
        1,
        stride_c_n,
        stride_cs_m,
        stride_cs_n,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        GATE,
        OUTPUT_FORMAT,
        BLOCK_K,
        ACT_FN,
        SWIGLU_ALPHA,
        SWIGLU_LIMIT,
        SIMULATE_UNFUSED,
        INTERMEDIATE_DTYPE,
        COMPUTE_MODE="dot",
        SWAP_AB=SWAP_AB,
        FAKE_BATCH=True,
        Bias=Bias,
        stride_bias_e=stride_bias_e,
        stride_bias_n=stride_bias_n,
        PreAct=PreAct,
        stride_pa_m=stride_pa_m,
        stride_pa_n=stride_pa_n,
        global_row=expert_id,
    )


@bayesian_autotune(
    with_weight_stream(get_accelerator_autotuning_configs(swap_ab=True, tune_block_n=True)),
    # keyed like the block-dynamic sibling: requant narrows the legal tiles to the quant block
    ["N", "K", "S", "OUTPUT_FORMAT", "GATE", "BLOCK_N", "BLOCK_K"],
    n_trials=100,
    cold_banks=gemm_cold_banks,
    path_anchor_axes=PATH_ANCHOR_AXES,
    prune_configs_by={
        "early_config_prune": compose_pruners(
            scale_subblock_pruner(),
            fp8_dot_warp_pruner(),
            descriptor_support_pruner(),
        )
    },
)
@triton.jit
def w8a8_block_static_fp8_matmul_batched_kernel(
    A,  # (S, K) E4M3 activations (pre-quantized against the static scale by the wrapper)
    As,  # calibrated (static) activation scale: one value, or one per expert
    B,  # (num_experts, N, K) FP8 weights; under GATE the (num_experts, 2N, K) gate|up stack
    BDescriptor,  # host TMA descriptor over B viewed (E * rows, K_stored); read iff B_MEMORY_MODE != "pointer"
    Bs,  # (num_experts, N // BLOCK_SIZE_N, K // BLOCK_SIZE_K) weight scales (2N under GATE)
    C,  # (S, N) output; under an OUTPUT_FORMAT the FP8-requantized intermediate
    Cs,  # (S, N // BLOCK_SIZE_N) per-(row, block) output scale; written iff OUTPUT_FORMAT
    Bias,  # (E, N_out) per-expert output bias, N_out = 2N under GATE; read iff not None
    PreAct,  # (rows, 2N) gated pre-activation, written iff not None (the GLU backward's Z)
    ExpertIds,  # (S,) — which expert each batch element routes to
    ScatterIdx,  # (S,) int — batch_id -> destination row of C; read only when not None
    # Shape
    S,
    N,
    K,
    # Strides
    stride_a_m,
    stride_a_k,
    stride_b_e,
    stride_b_k,
    stride_b_n,
    stride_as_e,  # 0 = one calibrated scale shared by every expert
    stride_bs_e,
    stride_bs_k,
    stride_bs_n,
    stride_c_m,
    stride_c_n,
    stride_cs_m,
    stride_cs_n,
    stride_bias_e,
    stride_bias_n,
    stride_pa_m,
    stride_pa_n,
    stride_eid,
    top_k,  # routed rows per source row of A: program batch_id reads row batch_id // top_k
    num_experts,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr = "pointer",
    SWAP_AB: tl.constexpr = False,
    # Gate|up fusion epilogue (GATE=False -> plain batched GEMM, every arm below folds out)
    GATE: tl.constexpr = False,
    ACT_FN: tl.constexpr = "silu",
    SWIGLU_ALPHA: tl.constexpr = None,
    SWIGLU_LIMIT: tl.constexpr = None,
    OUTPUT_FORMAT: tl.constexpr = None,  # None | "fp8" (per-(row, block) requant of the intermediate)
    SIMULATE_UNFUSED: tl.constexpr = False,
    INTERMEDIATE_DTYPE: tl.constexpr = tl.bfloat16,
    PDL: tl.constexpr = False,
):
    """Block-scale batched FP8 expert matmul with a static (per-tensor) activation scale — the
    block-dynamic batched sibling (one program per routed token + N-tile, fake-batch decode,
    ``SWAP_AB``, ``GATE`` gate|up fusion) with the 2D ``block_static`` format: ``A`` arrives
    pre-quantized against the calibrated scalar, per-block weight scales apply per-K-tile
    (``accumulate`` ``"static"``, ``FAKE_BATCH``), and the scalar activation scale multiplies the
    accumulator once after the loop. bf16 GLU output only (no fused requant). GATE=False is the plain GEMM."""
    if PDL:
        gdc_wait()
    batch_id, pid_n, expert_id, A, B, C, Bs, in_row, out_row = expert_setup(
        A,
        B,
        C,
        Bs,
        ExpertIds,
        top_k,
        ScatterIdx,
        stride_a_m,
        stride_b_e,
        stride_c_m,
        stride_bs_e,
        stride_eid,
    )
    # EP sentinel: row routed to a non-local expert; output is left uninit.
    if is_off_rank(expert_id, num_experts):
        return

    # this batch's expert scale: stride 0 means one calibrated scale for every expert. It feeds
    # the inline quant arm and folds back onto the accumulator post-loop.
    a_s_static = tl.load(As + expert_id.to(tl.int32) * stride_as_e)

    # the N tile may subdivide the quant block — see the dynamic sibling / scale_subblock_pruner
    n_width: tl.constexpr = 2 * BLOCK_SIZE_N if GATE else BLOCK_SIZE_N
    offs_bn = pid_n * n_width + tl.arange(0, n_width)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = operand_tile_ptrs(A, tl.arange(0, BLOCK_SIZE_M) * 0, offs_k, stride_a_m, stride_a_k, "pointer", True)
    # One gate|up weight tile over the interleaved rows + one block-scale pointer;
    # each weight row's scale block follows from its global row.
    b_ptrs = weight_tile_ptrs(B, offs_bn, offs_k, stride_b_n, stride_b_k, SWAP_AB)
    bs_ptr = Bs
    bs_off = weight_scale_rows(offs_bn, BLOCK_N, GATE) * stride_bs_n
    acc = acc_init("dot", BLOCK_SIZE_M, n_width, SWAP_AB)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # raw A quantizes in register against this expert's scale; a pre-quantized E4M3 token
        # (fake-batch replicated) takes the other arm and ignores it
        a, unused_act_scale = load_act_static(a_ptrs, 0, 0, 0, None, 0, a_s_static, "pointer", False)
        w, b_s = load_weight_static(
            b_ptrs,
            BDescriptor,
            bs_ptr + bs_off,
            None,
            0,
            0,
            batched_weight_row(expert_id, pid_n, N, n_width, GATE),
            k * BLOCK_SIZE_K,
            0,
            0,
            GATE,
            False,
            B_MEMORY_MODE,
            SWAP_AB,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
        )
        acc = static_dot(acc, a, w, b_s, SWAP_AB, BLOCK_SIZE_K, True)
        a_ptrs, _, b_ptrs, bs_ptr, _, _ = advance_ptrs(
            a_ptrs,
            a_ptrs,
            b_ptrs,
            bs_ptr,
            b_ptrs,
            bs_ptr,
            BLOCK_SIZE_K * stride_a_k,
            0,
            BLOCK_SIZE_K * stride_b_k,
            stride_bs_k,
            "pointer",
            "pointer",
            False,
            True,
            False,
        )

    acc = acc * a_s_static
    if PDL:
        gdc_launch_dependents()
    gemm_epilogue(
        C,
        Cs,
        acc,
        out_row,
        pid_n,
        0,
        out_row,
        1,
        stride_c_n,
        stride_cs_m,
        stride_cs_n,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        GATE,
        OUTPUT_FORMAT,
        BLOCK_K,
        ACT_FN,
        SWIGLU_ALPHA,
        SWIGLU_LIMIT,
        SIMULATE_UNFUSED,
        INTERMEDIATE_DTYPE,
        COMPUTE_MODE="dot",
        SWAP_AB=SWAP_AB,
        FAKE_BATCH=True,
        Bias=Bias,
        stride_bias_e=stride_bias_e,
        stride_bias_n=stride_bias_n,
        PreAct=PreAct,
        stride_pa_m=stride_pa_m,
        stride_pa_n=stride_pa_n,
        global_row=expert_id,
    )


@bayesian_autotune(
    # S (routed rows) keyed like the block-dynamic/mx batched siblings — decode re-tunes per batch.
    with_weight_stream(get_accelerator_autotuning_configs(tune_block_nk=True, swap_ab=True)),
    # GATE keys the gate|up arm separately: its 2*BN tile is a different config space, and an
    # ungated crown replayed under GATE can overflow shared memory
    ["N", "K", "S", "GATE"],
    n_trials=100,
    cold_banks=gemm_cold_banks,
    path_anchor_axes=PATH_ANCHOR_AXES,
    # BLOCK_SIZE_K/N are tuned axes; the K-loop is maskless and the N-tile store is
    # row-masked only — veto non-dividing tiles on both.
    prune_configs_by={
        "early_config_prune": compose_pruners(
            fp8_dot_warp_pruner(),
            block_within_dim_pruner("K"),
            block_within_dim_pruner("N", "BLOCK_SIZE_N"),
            single_row_tile_pruner(),
            descriptor_support_pruner(),
            exact_memory_pruner(tensor_batched_smem, fallback=smem_pruner()),
        )
    },
)
@triton.jit
def w8a8_tensor_dynamic_fp8_matmul_batched_kernel(
    A,  # (S, K) pre-quantized FP8 activations
    As,  # per-token activation scales (S,), or a calibrated (static) one: shared, or per expert
    B,  # (num_experts, N, K) FP8 weights; under GATE the (num_experts, 2N, K) gate|up stack
    BDescriptor,  # host TMA descriptor over B viewed (E * rows, K_stored); read iff B_MEMORY_MODE != "pointer"
    Bs,  # (num_experts, N, 1) row-wise weight scales, or (num_experts, 1, 1) per tensor (stride_bs_n 0)
    C,  # (S, N) output; under GATE the bf16 GLU intermediate
    Bias,  # (E, N_out) per-expert output bias, N_out = 2N under GATE; read iff not None
    PreAct,  # (rows, 2N) gated pre-activation, written iff not None (the GLU backward's Z)
    ExpertIds,  # (S,) — which expert each batch element routes to
    ScatterIdx,  # (S,) int — batch_id -> destination row of C; read only when not None
    # Shape
    S,
    N,
    K,
    # Strides
    stride_a_m,
    stride_a_k,
    stride_as_m,
    stride_as_e,  # 0 = the scale is per token; 1 = one calibrated scale per expert
    stride_b_e,
    stride_b_k,
    stride_b_n,
    stride_bs_e,
    stride_bs_n,
    stride_c_m,
    stride_c_n,
    stride_bias_e,
    stride_bias_n,
    stride_pa_m,
    stride_pa_n,
    stride_eid,
    top_k,  # routed rows per source row of A: program batch_id reads row batch_id // top_k
    num_experts,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr = "pointer",
    SWAP_AB: tl.constexpr = False,
    # Gate|up fusion epilogue (GATE=False -> plain batched GEMM, every arm below folds out)
    GATE: tl.constexpr = False,
    ACT_FN: tl.constexpr = "silu",
    SWIGLU_ALPHA: tl.constexpr = None,
    SWIGLU_LIMIT: tl.constexpr = None,
    SIMULATE_UNFUSED: tl.constexpr = False,
    INTERMEDIATE_DTYPE: tl.constexpr = tl.bfloat16,
    PDL: tl.constexpr = False,
):
    """Tensor-scale / row-wise batched FP8 expert matmul kernel.

    Activations are already quantized; the kernel applies per-token activation
    scales and per-expert weight scales constant along K (per tensor, or per output row).

    ``SWAP_AB`` (tuner axis, M=1 decode): weight output rows in the MMA M dim (``B`` as ``[BN, BK]``,
    single token padded to N=16); column 0 of the ``[BN, 16]`` accumulator is the result. Both
    scales are applied once after the loop, the weight's on the acc's weight-row axis.
    ``GATE`` fuses the gate|up projection (``B`` the interleaved (2N, K) stack, its scales
    interleaved alike) into one tile + SwiGLU, emitting the bf16 intermediate; ``GATE=False``
    is the plain GEMM (bit-identical)."""
    if PDL:
        gdc_wait()
    batch_id, pid_n, expert_id, A, B, C, Bs, in_row, out_row = expert_setup(
        A,
        B,
        C,
        Bs,
        ExpertIds,
        top_k,
        ScatterIdx,
        stride_a_m,
        stride_b_e,
        stride_c_m,
        stride_bs_e,
        stride_eid,
    )
    # EP sentinel: row routed to a non-local expert; output is left uninit.
    if is_off_rank(expert_id, num_experts):
        return

    # under GATE the gate|up rows are interleaved, so the tile is one 2*BN span
    n_width: tl.constexpr = 2 * BLOCK_SIZE_N if GATE else BLOCK_SIZE_N
    offs_bn = pid_n * n_width + tl.arange(0, n_width)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = operand_tile_ptrs(A, tl.arange(0, BLOCK_SIZE_M) * 0, offs_k, stride_a_m, stride_a_k, "pointer", True)
    b_ptrs = oriented_tile_ptrs(B, offs_bn, offs_k, stride_b_n, stride_b_k, SWAP_AB)
    a_s = tl.load(As + in_row * stride_as_m + expert_id * stride_as_e)

    accumulator = acc_init("dot", BLOCK_SIZE_M, n_width, SWAP_AB)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a, unused_act_scale = load_act_static(a_ptrs, 0, 0, 0, None, 0, a_s, "pointer", False)
        b, unused_weight_scale = load_weight_plain(
            b_ptrs,
            BDescriptor,
            0,
            batched_weight_row(expert_id, pid_n, N, n_width, GATE),
            k * BLOCK_SIZE_K,
            GATE,
            False,
            B_MEMORY_MODE,
            SWAP_AB,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
        )
        accumulator = accumulator + fp8_dot(a, b, SWAP_AB, BLOCK_SIZE_K)
        a_ptrs, _, b_ptrs, _, _, _ = advance_ptrs(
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
            "pointer",
            "pointer",
            False,
            False,
            False,
        )

    # the scales fold on the raw accumulator; `gemm_epilogue` owns the finalize.
    # Finalizing here too was invisible under no-swap (a pass-through) and collapsed the
    # swapped tile twice, so every SWAP_AB config failed to compile and the tuner quietly
    # dropped the whole swap arm at this shape.
    accumulator = apply_row_scale(accumulator * a_s, Bs, offs_bn, stride_bs_n, SWAP_AB)
    if PDL:
        gdc_launch_dependents()
    gemm_epilogue(
        C,
        None,
        accumulator,
        out_row,
        pid_n,
        0,
        out_row,
        1,
        stride_c_n,
        1,
        1,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        GATE,
        None,
        1,
        ACT_FN,
        SWIGLU_ALPHA,
        SWIGLU_LIMIT,
        SIMULATE_UNFUSED,
        INTERMEDIATE_DTYPE,
        COMPUTE_MODE="dot",
        SWAP_AB=SWAP_AB,
        FAKE_BATCH=True,
        Bias=Bias,
        stride_bias_e=stride_bias_e,
        stride_bias_n=stride_bias_n,
        PreAct=PreAct,
        stride_pa_m=stride_pa_m,
        stride_pa_n=stride_pa_n,
        global_row=expert_id,
    )


# The MXFP4/MXFP8 (and packed-activation) splits key themselves — the tuner appends every tensor
# arg's dtype to its cache key. BLOCK_SIZE_M is always 1 here (per-token decode), so plain `dot`
# is excluded (only scalar / dot_scaled-swap are emitted); the swapped dot helper stays
# implemented for future shapes but is not fielded. Swap verdicts are B200 (sm_100) — re-measure
# on H100 or the target device before inheriting.
@bayesian_autotune(
    with_weight_stream(
        get_accelerator_autotuning_configs(
            mx=True,
            tune_block_nk=True,
            compute_modes=("dot_scaled", "scalar"),
            swap_ab=True,
            pre_hook=rebind_batched_mx_bs_descriptor,
        )
    ),
    # ACTIVATION_FORMAT keys the inline act-quant grid: A stays raw bf16 under every
    # format, so the tuner's dtype-appended key can't split W4A8 from W4A4 itself.
    # SWIZZLED_SCALES keys the weight-scale load: it constrains the config space (BK % 128 == 0)
    # and picks a different optimum (full-block descriptor vs the pointer scale), so the swizzled
    # and un-swizzled launches of one shape must not share a tune.
    # GATE keys the tune AND the GATE-conditional prunes (the packed-fp4 silent-zeros
    # fence in mx_config_pruner runs once per key, so a GATE=False-first tune must not
    # hand its winner to a GATE=True launch at the same shape).
    # OUTPUT_FORMAT keys the requant epilogue explicitly (the C/Cs dtype append splits it
    # incidentally today; this kernel's requant Cs is always row-major — no SWIZZLED_OUT axis).
    ["N", "K", "S", "ACTIVATION_FORMAT", "SWIZZLED_SCALES", "GATE", "OUTPUT_FORMAT"],
    n_trials=100,
    cold_banks=gemm_cold_banks,
    path_anchor_axes=PATH_ANCHOR_AXES,
    # BK-within-K + the sm_10x MMA-shape guards (swapped dot_scaled needs BN >= 128 for the
    # native scaled-MMA; smaller-BN swap configs never win and mislead the TPE).
    prune_configs_by={
        "early_config_prune": compose_pruners(
            mx_config_pruner("K", "N"),
            swizzled_scale_config_pruner(allow_gate_subblock=True),
            exact_memory_pruner(mx_batched_smem, fallback=smem_pruner()),
            gate_tile_cap_pruner(),
            dot_scaled_staging_pruner(),
            descriptor_support_pruner(),
        )
    },
)
@triton.jit
def mx_dynamic_matmul_batched_kernel(
    A,  # (S, K) activations: raw BF16/FP16 (inline-quant) or E4M3 (pre-quantized, As set)
    As,  # (S, K // SCALE_GROUP_K) UE8M0 act scales; None ⇒ inline-quant, read iff not None
    B,  # (num_experts, N, K[/2]); under GATE the (num_experts, 2N, K[/2]) gate|up stack
    # host TMA descriptor over B viewed (num_experts * (2N|N), K_bytes); read iff B_MEMORY_MODE != "pointer"
    BDescriptor,
    Bs,  # (num_experts, N, K // SCALE_GROUP_K) UE8M0 weight scales (2N under GATE)
    BSDescriptor,  # host TMA descriptor over Bs when SWIZZLED (BN=128 bulk load); dummy otherwise
    C,  # (S, N[/2]) output; under an OUTPUT_FORMAT the MX-requantized intermediate
    Cs,  # (S, N // SCALE_GROUP_K) UE8M0 output scale; written iff OUTPUT_FORMAT
    Bias,  # (E, N_out) per-expert output bias, N_out = 2N under GATE; read iff not None
    PreAct,  # (rows, 2N) gated pre-activation, written iff not None (the GLU backward's Z)
    # (1,) fp32 NVFP4 activation global g_a — SOLELY normalizes the inline raw-A quant (A/g_a); read iff not None
    AsGlobal,
    # (num_experts,) fp32 NVFP4 WEIGHT global g_b — recovers on the accumulator together with AsGlobal
    # (in-register product); read iff not None
    AsBsGlobal,
    # (1,) fp32 NVFP4 output global (next proj's provided input_scale); normalizes the requant; read iff not None
    CsGlobal,
    ExpertIds,  # (S,) — which expert each routed row uses
    ScatterIdx,  # (S,) int — batch_id -> destination row of C; read only when not None
    # Shape
    S,
    N,
    K,
    # Strides
    stride_a_m,
    stride_a_k,
    stride_as_m,
    stride_b_e,
    stride_b_k,
    stride_b_n,
    stride_bs_e,
    stride_bs_k,
    stride_bs_n,
    stride_c_m,
    stride_c_n,
    stride_cs_m,
    stride_cs_n,
    stride_bias_e,
    stride_bias_n,
    stride_pa_m,
    stride_pa_n,
    stride_as_global,  # expert stride of AsGlobal (0 broadcasts a shared scalar)
    stride_bs_global,  # expert stride of AsBsGlobal (``global_scale_stride``)
    stride_cs_global,  # expert stride of CsGlobal (0 broadcasts a shared scalar)
    stride_eid,
    top_k,  # routed rows per source row of A: program batch_id reads row batch_id // top_k
    num_experts,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr = "pointer",
    COMPUTE_MODE: tl.constexpr = "dot_scaled",
    ACTIVATION_FORMAT: tl.constexpr = "mxfp8",
    SWAP_AB: tl.constexpr = False,
    # SWIZZLED_SCALES: Bs arrives pre-swizzled (SWIZZLE_32_4_4) — the checkpoint stores one layout,
    # shared with the grouped (prefill) kernel. Read via load_weight's per-expert scale leaf off the
    # single Bs pointer (+ BSDescriptor for the BN=128 bulk load); un-swizzled Bs takes the affine
    # arm in the same leaf. The op never swizzles — a 3D caller runs un-swizzled at no penalty.
    SWIZZLED_SCALES: tl.constexpr = False,
    # Gate|up fusion epilogue (GATE=False -> plain batched GEMM, every arm below folds out)
    GATE: tl.constexpr = False,
    ACT_FN: tl.constexpr = "silu",
    SWIGLU_ALPHA: tl.constexpr = None,
    SWIGLU_LIMIT: tl.constexpr = None,
    # the output format name (None | "mxfp8" | "mxfp4" | "nvfp4")
    OUTPUT_FORMAT: tl.constexpr = None,
    SIMULATE_UNFUSED: tl.constexpr = False,
    INTERMEDIATE_DTYPE: tl.constexpr = tl.bfloat16,
    PDL: tl.constexpr = False,
):
    """Unified batched microscaled expert matmul (MXFP8/MXFP4/NVFP4, W4A8/W4A4) with
    fused act quant.

    One routed row + one N-tile per program; expert looked up from ``ExpertIds``. ``A`` is
    quantized to E4M3 per K-group inline (UE8M0 scale). The weight dtype picks the
    weight format (2 = packed E2M1 / MXFP4, 1 = unpacked E4M3 / MXFP8); ``COMPUTE_MODE``
    picks ``tl.dot_scaled`` (native M=128) vs the scalar CUDA-core reduce (wins at decode).

    ``SWAP_AB`` (tuner axis, M=1 decode): weight output rows in the MMA M dim (``B`` as ``[BN, BK]``,
    single token padded to N=16); column 0 of the ``[BN, 16]`` accumulator is the result. dot_scaled
    uses the swapped scaled-MMA; scalar reduces over K with the weight output-rows-major.
    """
    if PDL:
        gdc_wait()
    batch_id, pid_n, expert_id, A, B, C, Bs, in_row, out_row = expert_setup(
        A,
        B,
        C,
        Bs,
        ExpertIds,
        top_k,
        ScatterIdx,
        stride_a_m,
        stride_b_e,
        stride_c_m,
        stride_bs_e,
        stride_eid,
        ADVANCE_BS=False,  # scale leaf applies the per-expert offset (swizzled indexes by block)
    )
    # EP sentinel: row routed to a non-local expert; output is left uninit.
    if is_off_rank(expert_id, num_experts):
        return

    # each operand's format is its dtype: uint8 = packed E2M1 (two values per byte, W4A4
    # for A / MXFP4 for B — it also keys the autotune cache), else E4M3
    ACT_VALUES_PER_BYTE: tl.constexpr = 2 if A.dtype.element_ty == tl.uint8 else 1
    WEIGHT_VALUES_PER_BYTE: tl.constexpr = 2 if B.dtype.element_ty == tl.uint8 else 1
    n_width: tl.constexpr = 2 * BLOCK_SIZE_N if GATE else BLOCK_SIZE_N
    # Non-128 N: the partial last N-tile's pointer rows wrap into B (offs_bn % N) so the load
    # never reads past the expert's N rows; the wrapped columns' output is masked off (N_COLS)
    # in the epilogue. Inert when N % BLOCK_SIZE_N == 0 (the affine arm's BN|N veto), so it is
    # load-bearing only for the swizzled arm, whose scale rides pid_n's block index, not offs_bn.
    offs_bn = (pid_n * n_width + tl.arange(0, n_width)) % (2 * N if GATE else N)
    offs_kb = tl.arange(0, BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE)
    offs_sf = tl.arange(0, BLOCK_SIZE_K // SCALE_GROUP_K)
    offs_ka = tl.arange(0, BLOCK_SIZE_K // ACT_VALUES_PER_BYTE)
    a_ptrs = operand_tile_ptrs(A, tl.arange(0, BLOCK_SIZE_M) * 0, offs_ka, stride_a_m, stride_a_k, "pointer", True)
    # As is not None ⇒ pre-quantized: A is E4M3 + As UE8M0 (the down reading a requantized
    # intermediate). Else A is raw, quantized inline onto ACTIVATION_FORMAT's grid (gate_up / plain —
    # packed E2M1 under fp4, one act row per program so the quant is decode-free); As stays None.
    if As is not None:  # build the scale pointers only when the scale is read
        as_ptrs = As + in_row * stride_as_m + tl.arange(0, BLOCK_SIZE_M)[:, None] * 0 + offs_sf[None, :]
    else:
        as_ptrs = a_ptrs  # dead placeholder so advance_ptrs can take it unconditionally
    # GATE reads one weight tile spanning the interleaved gate|up rows, oriented by
    # SWAP_AB; load_weight reads value + scale (swizzled/un-swizzled hidden) off these pointers.
    b_ptrs = weight_tile_ptrs(B, offs_bn, offs_kb, stride_b_n, stride_b_k, SWAP_AB)
    accumulator = acc_init(COMPUTE_MODE, BLOCK_SIZE_M, n_width, SWAP_AB)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a, a_scale = load_act_mx(
            a_ptrs,
            as_ptrs,
            AsGlobal,
            expert_id * stride_as_global,
            None,
            None,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            "pointer",
            False,
            False,
            False,
            BLOCK_SIZE_M,
            BLOCK_SIZE_K,
            SCALE_GROUP_K,
            ACTIVATION_FORMAT,
        )
        b, b_s = load_weight_mx(
            b_ptrs,
            BDescriptor,
            Bs,
            None,
            BSDescriptor,
            Bs,
            0,
            batched_weight_row(expert_id, pid_n, N, n_width, GATE),
            k * (BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE),
            0,
            expert_id,
            pid_n,
            k,
            N,
            K,
            stride_bs_e,
            stride_bs_n,
            stride_bs_k,
            GATE,
            False,
            True,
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
            a_scale,
            b,
            b_s,
            COMPUTE_MODE,
            n_width,
            BLOCK_SIZE_K,
            SCALE_GROUP_K,
            SWAP_AB,
        )
        a_ptrs, as_ptrs, b_ptrs, _, _, _ = advance_ptrs(
            a_ptrs,
            as_ptrs,
            b_ptrs,
            b_ptrs,
            b_ptrs,
            b_ptrs,
            (BLOCK_SIZE_K // ACT_VALUES_PER_BYTE) * stride_a_k,
            BLOCK_SIZE_K // SCALE_GROUP_K,
            (BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE) * stride_b_k,
            0,
            "pointer",
            "pointer",
            As is not None,
            False,
            False,
        )

    # NVFP4 two-level: block e4m3 scales rode through the reduce; recover the combined per-tensor
    if PDL:
        gdc_launch_dependents()
    gemm_epilogue(
        C,
        Cs,
        accumulator,
        out_row,
        pid_n,
        0,
        out_row,
        1,
        stride_c_n,
        stride_cs_m,
        stride_cs_n,
        BLOCK_SIZE_M,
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
        SWAP_AB=SWAP_AB,
        FAKE_BATCH=True,
        N_COLS=N,
        CsGlobal=CsGlobal,
        stride_cs_global=stride_cs_global,
        GlobalScale=AsBsGlobal,
        stride_global_e=stride_bs_global,
        GlobalScaleA=AsGlobal,
        stride_global_a=stride_as_global,
        global_row=expert_id,
        Bias=Bias,
        stride_bias_e=stride_bias_e,
        stride_bias_n=stride_bias_n,
        PreAct=PreAct,
        stride_pa_m=stride_pa_m,
        stride_pa_n=stride_pa_n,
    )


@bayesian_autotune(
    # weight-only plain bf16 dot (fp4/fp8 weight upcast per-group in-loop), plus the swapped
    # decode reduce (weight output rows lead the tile, no MMA — see the scope pruner).
    with_weight_stream(
        get_accelerator_autotuning_configs(
            tune_block_nk=True, compute_modes=("dot", "dot_scaled", "scalar"), swap_ab=True
        )
    ),
    ["N", "K", "S", "GATE"],
    n_trials=100,
    cold_banks=gemm_cold_banks,
    path_anchor_axes=PATH_ANCHOR_AXES,
    prune_configs_by={
        # No BK-within-K veto: this kernel's tail tile slides back in bounds (see the K-loop),
        # so any BK the shape can hold is legal — that is the point, it lets a K=2880 decode
        # take a 256-byte burst instead of 32. BK must still FIT (the clamp needs K >= BK).
        "early_config_prune": compose_pruners(
            block_fits_dim_pruner("K"),
            block_within_dim_pruner("N", "BLOCK_SIZE_N"),
            mx_config_pruner("K", "N", block_within_k=False),  # dot_scaled shape gates
            weight_only_swap_scope_pruner(),
            descriptor_support_pruner(),
        )
    },
)
@triton.jit
def mx_weight_only_matmul_batched_kernel(
    A,  # (rows, K) raw BF16/FP16 activations — NOT quantized
    B,  # (num_experts, N, K[/2]) MXFP4/NVFP4/MXFP8 weights; 2N under GATE
    BDescriptor,  # host TMA descriptor over B viewed (E * rows, K_stored); read iff B_MEMORY_MODE != "pointer"
    Bs,  # (num_experts, N, K // SCALE_GROUP_K) group scales — UE8M0 (MX) or E4M3 (NVFP4)
    BsGlobal,  # (num_experts,) fp32 NVFP4 per-expert global — recovers on the accumulator; read iff not None
    C,
    Bias,  # (E, N_out) per-expert output bias, N_out = 2N under GATE; read iff not None
    PreAct,  # (rows, 2N) gated pre-activation, written iff not None (the GLU backward's Z)
    ExpertIds,
    ScatterIdx,
    S,
    N,
    K,
    stride_a_m,
    stride_a_k,
    stride_b_e,
    stride_b_k,
    stride_b_n,
    stride_bs_e,
    stride_bs_n,
    stride_bs_k,
    stride_c_m,
    stride_c_n,
    stride_bias_e,
    stride_bias_n,
    stride_pa_m,
    stride_pa_n,
    stride_bs_global,  # expert stride of BsGlobal (``global_scale_stride``)
    stride_eid,
    top_k,  # routed rows per source row of A: program batch_id reads row batch_id // top_k
    num_experts,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    WEIGHT_VALUES_PER_BYTE: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr = "pointer",
    COMPUTE_MODE: tl.constexpr = "dot",
    SWAP_AB: tl.constexpr = False,
    GATE: tl.constexpr = False,
    # gate|up as an ungated GEMM over the interleaved 2N rows (no stacked tile: same footprint as ungated); the
    # epilogue takes the tile's BLOCK_SIZE_N rows as BLOCK_SIZE_N // 2 (gate, up) pairs and writes N // 2 columns
    PAIRED_GLU: tl.constexpr = False,
    ACT_FN: tl.constexpr = "silu",
    SWIGLU_ALPHA: tl.constexpr = None,
    SWIGLU_LIMIT: tl.constexpr = None,
    SIMULATE_UNFUSED: tl.constexpr = False,
    INTERMEDIATE_DTYPE: tl.constexpr = tl.bfloat16,
    PDL: tl.constexpr = False,
):
    """weight-only batched (decode) expert matmul: raw bf16 activations against MXFP4/MXFP8 weights upcast
    to bf16 in-loop (unpack + per-group group-scale), plain ``tl.dot``. One routed row + one N-tile
    per program (expert from ``ExpertIds``). Pointer/affine. ``SWAP_AB`` (tuner axis, M=1 decode):
    weight output rows lead the tile and the CUDA-core reduce replaces the MMA. ``GATE`` fuses gate|up."""
    if PDL:
        gdc_wait()
    batch_id, pid_n, expert_id, A, B, C, Bs, in_row, out_row = expert_setup(
        A,
        B,
        C,
        Bs,
        ExpertIds,
        top_k,
        ScatterIdx,
        stride_a_m,
        stride_b_e,
        stride_c_m,
        stride_bs_e,
        stride_eid,
        ADVANCE_BS=False,
    )
    if is_off_rank(expert_id, num_experts):  # EP sentinel: non-local expert, output left uninit
        return
    n_width: tl.constexpr = 2 * BLOCK_SIZE_N if GATE else BLOCK_SIZE_N
    # non-128 N: the last N-tile's rows run past B (N=320, n_width=256 -> tile 2 wants rows
    # 512..767 of 640), so wrap them back into the tensor. The wrapped columns are masked off by
    # the epilogue's N_COLS. An unwrapped read is out of bounds and faults once the allocation
    # layout puts an unmapped page there — invisible in a short run, an illegal access in a long one.
    offs_bn = (pid_n * n_width + tl.arange(0, n_width)) % (2 * N if GATE else N)
    offs_kb = tl.arange(0, BLOCK_SIZE_K // WEIGHT_VALUES_PER_BYTE)
    a_ptrs = operand_tile_ptrs(
        A,
        tl.arange(0, BLOCK_SIZE_M) * 0,
        tl.arange(0, BLOCK_SIZE_K),
        stride_a_m,
        stride_a_k,
        "pointer",
        True,
    )
    b_ptrs = weight_tile_ptrs(B, offs_bn, offs_kb, stride_b_n, stride_b_k, SWAP_AB)
    accumulator = acc_init(COMPUTE_MODE, BLOCK_SIZE_M, n_width, SWAP_AB)
    # Each trip indexes off the BASE tile by the scalar ``k_start`` rather than advancing a
    # pointer tile in place: an advanced tile stays live across the loop, and at [2*BN, BK/2]
    # int64 that is ~128 registers per thread of addresses alone — enough to halve resident
    # CTAs and starve the weight stream (measured n_regs 128 with spills vs 55 for the same
    # math indexed from a base). The clamp below already computes ``k_start``, so the walk is
    # the same addresses either way.
    # The K-loop is maskless, which normally pins BK to a divisor of K — leaving a
    # non-power-of-two K (gpt-oss 2880) with BK=64, a 32-byte burst per weight row over 45
    # trips. Instead the LAST tile slides back to end at K (``k_start`` clamp): every load
    # stays in bounds, the tile re-reads positions the previous trip already accumulated, and
    # zeroing those activation lanes cancels them for every arm (a zero operand contributes
    # nothing to the dot, the scaled MMA, or the reduce). BK | K makes the clamp a no-op, so
    # aligned shapes keep today's pointer walk bit-for-bit.
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_start = tl.minimum(k * BLOCK_SIZE_K, K - BLOCK_SIZE_K)
        overlap = k * BLOCK_SIZE_K - k_start
        a, unused_act_scale = load_act_plain(a_ptrs + k_start * stride_a_k, 0, 0, 0, None, 0, "pointer", False)
        if overlap > 0:  # only the slid tail trip pays the select
            a = tl.where(tl.arange(0, BLOCK_SIZE_K)[None, :] >= overlap, a, 0.0)
        b_k = b_ptrs + (k_start // WEIGHT_VALUES_PER_BYTE) * stride_b_k
        w, w_s = load_weight_mx(
            b_k,
            BDescriptor,
            Bs,
            None,
            None,
            Bs,
            0,
            batched_weight_row(expert_id, pid_n, N, n_width, GATE),
            k_start // WEIGHT_VALUES_PER_BYTE,
            0,
            expert_id,
            pid_n,
            k,
            N,
            K,
            stride_bs_e,
            stride_bs_n,
            stride_bs_k,
            GATE,
            False,
            True,
            B_MEMORY_MODE,
            SWAP_AB,
            False,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            SCALE_GROUP_K,
            WEIGHT_VALUES_PER_BYTE,
            k_col_off=-(overlap // SCALE_GROUP_K),
        )
        accumulator = mx_weight_only_compute(
            accumulator,
            a,
            w,
            w_s,
            COMPUTE_MODE,
            BLOCK_SIZE_K,
            n_width,
            SCALE_GROUP_K,
            SWAP_AB,
        )

    if PDL:
        gdc_launch_dependents()
    gemm_epilogue(
        C,
        None,
        accumulator,
        out_row,
        pid_n,
        0,
        out_row,
        1,
        stride_c_n,
        1,
        1,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N // 2 if PAIRED_GLU else BLOCK_SIZE_N,
        GATE or PAIRED_GLU,
        None,
        BLOCK_SIZE_K,
        ACT_FN,
        SWIGLU_ALPHA,
        SWIGLU_LIMIT,
        SIMULATE_UNFUSED,
        INTERMEDIATE_DTYPE,
        COMPUTE_MODE=COMPUTE_MODE,
        SWAP_AB=SWAP_AB,
        FAKE_BATCH=True,
        N_COLS=N // 2 if PAIRED_GLU else N,
        GlobalScale=BsGlobal,
        stride_global_e=stride_bs_global,
        global_row=expert_id,
        Bias=Bias,
        stride_bias_e=stride_bias_e,
        stride_bias_n=stride_bias_n,
        PreAct=PreAct,
        stride_pa_m=stride_pa_m,
        stride_pa_n=stride_pa_n,
    )


@bayesian_autotune(
    # the MX weight-only batched kernel's space minus dot_scaled: the upcast dot, plus the swapped decode reduce at
    # the MMA tiles and at narrow ones (8 / 16 rows: a decode grid of N / 8 programs, the measured winner)
    with_weight_stream(
        int_scale_mode_configs(
            get_accelerator_autotuning_configs(
                tune_block_nk=True,
                compute_modes=("dot", "scalar"),
                swap_ab=True,
            )
        )
        + narrow_scalar_autotuning_configs(block_ns=(8, 16), SWAP_AB=True)
    ),
    # the width and the scale group decide which tiles fit and compile: part of the key
    ["N", "K", "S", "INT_BITS", "SCALE_GROUP_K"],
    n_trials=100,
    cold_banks=gemm_cold_banks,
    path_anchor_axes=PATH_ANCHOR_AXES,
    prune_configs_by={
        # the tail K tile slides back in bounds (see the K-loop), so BK need only fit K
        "early_config_prune": compose_pruners(
            block_fits_dim_pruner("K"),
            block_within_dim_pruner("N", "BLOCK_SIZE_N"),
            weight_only_swap_scope_pruner(),
            int_scale_group_tile_pruner(divides_k=False),
            descriptor_support_pruner(),
            exact_memory_pruner(int_weight_only_batched_smem, weight_only_grouped_tmem),
        )
    },
)
@triton.jit
def int_weight_only_matmul_batched_kernel(
    A,  # (rows, K) prepared bf16/fp16, FP8 (W4A8), or INT8 (SmoothQuant) activations
    AsGlobal,  # fp32 calibrated input scale; None for weight-only
    B,  # (num_experts, N, K // VPW) interleaved uint32 words of VPW = 32 // INT_BITS values
    BDescriptor,  # host TMA descriptor over B viewed (E * rows, K_stored); read iff B_MEMORY_MODE != "pointer"
    Bs,  # (num_experts, N, K // SCALE_GROUP_K) float group scales
    Bz,  # (num_experts, N, K // SCALE_GROUP_K) integer zero points; None for a symmetric weight
    BsGlobal,  # fp32 W4A8 second-level weight scale; None otherwise
    BPerm,  # (num_experts, K) int32 act-order K orders, tile column j reading A[:, BPerm[e, j]]; None: natural order
    C,
    Bias,  # (E, N) per-expert output bias; read iff not None
    PreAct,  # (rows, 2N) gated pre-activation, written iff not None (the GLU backward's Z)
    ExpertIds,
    ScatterIdx,
    S,
    N,
    K,
    stride_a_m,
    stride_a_k,
    stride_as_global,
    stride_b_e,
    stride_b_k,
    stride_b_n,
    stride_bs_e,
    stride_bs_n,
    stride_bs_k,
    stride_bz_e,
    stride_bz_n,
    stride_bz_k,
    stride_bs_global,
    stride_perm_e,
    stride_c_m,
    stride_c_n,
    stride_bias_e,
    stride_bias_n,
    stride_pa_m,
    stride_pa_n,
    stride_eid,
    top_k,  # routed rows per source row of A: program batch_id reads row batch_id // top_k
    num_experts,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    INT_BITS: tl.constexpr = 4,
    B_MEMORY_MODE: tl.constexpr = "pointer",
    COMPUTE_MODE: tl.constexpr = "dot",
    SCALE_MODE: tl.constexpr = "tile",  # where the group scale lands (int_weight_only_compute)
    SWAP_AB: tl.constexpr = False,
    PAIRED_GLU: tl.constexpr = False,  # see mx_weight_only_matmul_batched_kernel
    ACT_FN: tl.constexpr = "silu",
    SWIGLU_ALPHA: tl.constexpr = None,
    SWIGLU_LIMIT: tl.constexpr = None,
    SIMULATE_UNFUSED: tl.constexpr = False,
    INTERMEDIATE_DTYPE: tl.constexpr = tl.bfloat16,
    PDL: tl.constexpr = False,
):
    """Integer batched expert matmul: bf16/fp16 weight-only, calibrated INT4/FP8, or INT8 SmoothQuant.
    One routed row + one N-tile per program (expert from ``ExpertIds``). ``SWAP_AB`` puts the dequantized weight on
    the MMA lhs or selects the scalar decode reduce. ``PAIRED_GLU`` fuses the gate|up SwiGLU."""
    if PDL:
        gdc_wait()
    batch_id, pid_n, expert_id, A, B, C, Bs, in_row, out_row = expert_setup(
        A,
        B,
        C,
        Bs,
        ExpertIds,
        top_k,
        ScatterIdx,
        stride_a_m,
        stride_b_e,
        stride_c_m,
        stride_bs_e,
        stride_eid,
        ADVANCE_BS=False,
    )
    if is_off_rank(expert_id, num_experts):  # EP sentinel: non-local expert, output left uninit
        return
    # a non-128 N's last tile wraps back into the tensor; the epilogue's N_COLS masks those columns
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    # Repeat this routed token across the swapped MMA's N atom; FAKE_BATCH stores column zero.
    ACT_ROWS: tl.constexpr = MMA_N_ATOM if SWAP_AB and COMPUTE_MODE == "dot" else BLOCK_SIZE_M
    a_ptrs = operand_tile_ptrs(
        A,
        tl.arange(0, ACT_ROWS) * 0,
        tl.arange(0, BLOCK_SIZE_K),
        stride_a_m,
        stride_a_k,
        "pointer",
        True,
    )
    k_perm = None
    a_rows = None
    if BPerm is not None:
        k_perm = BPerm + expert_id * stride_perm_e
        a_rows = A + (tl.arange(0, ACT_ROWS) * 0)[:, None] * stride_a_m
    # output-rows-major: the scalar reduce and the BM <= 16 mma.sync tiles (int_dequant_tile)
    VPW: tl.constexpr = 32 // INT_BITS  # values per uint32 word
    b_ptrs = weight_tile_ptrs(B, offs_bn, tl.arange(0, BLOCK_SIZE_K // VPW), stride_b_n, stride_b_k, True)
    accumulator = acc_init(
        COMPUTE_MODE, BLOCK_SIZE_M, BLOCK_SIZE_N, SWAP_AB, tl.int32 if A.dtype.element_ty == tl.int8 else tl.float32
    )
    k_last = tl.cdiv(K, BLOCK_SIZE_K) - 1
    a_next = None
    if BPerm is not None:  # BK fits K: the first tile never slides
        a_next = gather_act_cols(a_rows, k_perm, 0, stride_a_k, BLOCK_SIZE_K)
    # maskless K-loop indexed off the base tile; the last tile slides back to end at K and zeroes the
    # activation lanes the previous trip already accumulated
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_start = tl.minimum(k * BLOCK_SIZE_K, K - BLOCK_SIZE_K)
        overlap = k * BLOCK_SIZE_K - k_start
        a = load_act_k_permuted(a_ptrs + k_start * stride_a_k, 0, 0, k_start, None, 0, a_next, "pointer", False)
        if BPerm is not None:
            k_next = tl.minimum(tl.minimum(k + 1, k_last) * BLOCK_SIZE_K, K - BLOCK_SIZE_K)
            a_next = gather_act_cols(a_rows, k_perm, k_next, stride_a_k, BLOCK_SIZE_K)
        if overlap > 0:
            a = tl.where(tl.arange(0, BLOCK_SIZE_K)[None, :] >= overlap, a, 0)
        b_k = b_ptrs + (k_start // VPW) * stride_b_k
        w, w_s = load_weight_int(
            b_k,
            BDescriptor,
            Bs,
            Bs,
            0,
            batched_weight_row(expert_id, pid_n, N, BLOCK_SIZE_N, False),
            k_start // VPW,
            expert_id,
            pid_n,
            k,
            N,
            K,
            stride_bs_e,
            stride_bs_n,
            stride_bs_k,
            False,
            True,
            B_MEMORY_MODE,
            True,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            SCALE_GROUP_K,
            k_col_off=-(overlap // SCALE_GROUP_K),
            BITS=INT_BITS,
        )
        w_z = None
        if Bz is not None:
            w_z = load_weight_int_group(
                Bz,
                Bz,
                expert_id,
                pid_n,
                k,
                N,
                K,
                stride_bz_e,
                stride_bz_n,
                stride_bz_k,
                False,
                True,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
                SCALE_GROUP_K,
                k_col_off=-(overlap // SCALE_GROUP_K),
            )
        accumulator = int_weight_only_compute(
            accumulator,
            a,
            w,
            w_s,
            w_z,
            BLOCK_SIZE_K,
            BLOCK_SIZE_N,
            SCALE_GROUP_K,
            COMPUTE_MODE,
            True,
            INT_BITS,
            SWAP_AB,
            weight_global=None if BsGlobal is None else tl.load(BsGlobal + expert_id * stride_bs_global),
            SCALE_MODE=SCALE_MODE,
        )

    if PDL:
        gdc_launch_dependents()
    output_scale = BsGlobal
    output_scale_stride = stride_bs_global
    if A.dtype.element_ty == tl.int8:
        output_scale = Bs + offs_bn * stride_bs_n
        output_scale_stride = stride_bs_e
    gemm_epilogue(
        C,
        None,
        accumulator,
        out_row,
        pid_n,
        0,
        out_row,
        1,
        stride_c_n,
        1,
        1,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N // 2 if PAIRED_GLU else BLOCK_SIZE_N,
        PAIRED_GLU,
        None,
        BLOCK_SIZE_K,
        ACT_FN,
        SWIGLU_ALPHA,
        SWIGLU_LIMIT,
        SIMULATE_UNFUSED,
        INTERMEDIATE_DTYPE,
        COMPUTE_MODE=COMPUTE_MODE,
        SWAP_AB=SWAP_AB,
        FAKE_BATCH=True,
        N_COLS=N // 2 if PAIRED_GLU else N,
        global_row=expert_id,
        Bias=Bias,
        stride_bias_e=stride_bias_e,
        stride_bias_n=stride_bias_n,
        PreAct=PreAct,
        stride_pa_m=stride_pa_m,
        stride_pa_n=stride_pa_n,
        GlobalScale=output_scale,
        stride_global_e=output_scale_stride,
        GlobalScaleA=AsGlobal,
        stride_global_a=stride_as_global,
    )


@bayesian_autotune(
    with_weight_stream(get_accelerator_autotuning_configs(tune_block_nk=True, swap_ab=True, swap_block_sizes_m=(1, 2))),
    # S (routed rows) keyed like the fp8/mx batched siblings — decode re-tunes per batch;
    # GATE keys the gate|up arm separately (its stacked dot is 2*BN wide).
    ["N", "K", "S", "GATE"],
    n_trials=100,
    cold_banks=gemm_cold_banks,
    path_anchor_axes=PATH_ANCHOR_AXES,
    # BLOCK_SIZE_K/N are tuned axes; the K-loop is maskless and the N-tile store is
    # row-masked only — veto non-dividing tiles on both.
    prune_configs_by={
        "early_config_prune": compose_pruners(
            block_within_dim_pruner("K"),
            block_within_dim_pruner("N", "BLOCK_SIZE_N"),
            descriptor_support_pruner(),
            smem_pruner(),
        )
    },
)
@triton.jit
def full_precision_matmul_batched_kernel(
    A,  # (rows, K) BF16/FP16 activations
    B,  # (num_experts, N, K) weights in A's dtype; under GATE the (num_experts, 2N, K) gate|up stack
    BDescriptor,  # host TMA descriptor over B viewed (E * rows, K_stored); read iff B_MEMORY_MODE != "pointer"
    C,  # (S, N) output; under GATE the GLU intermediate
    Bias,  # (E, N_out) per-expert output bias, N_out = 2N under GATE; read iff not None
    PreAct,  # (rows, 2N) gated pre-activation, written iff not None (the GLU backward's Z)
    ExpertIds,  # (S,) — which expert each batch element routes to
    ScatterIdx,  # (S,) int — batch_id -> destination row of C; read only when not None
    # Shape
    S,
    N,
    K,
    # Strides
    stride_a_m,
    stride_a_k,
    stride_b_e,
    stride_b_k,
    stride_b_n,
    stride_c_m,
    stride_c_n,
    stride_bias_e,
    stride_bias_n,
    stride_pa_m,
    stride_pa_n,
    stride_eid,
    top_k,  # routed rows per source row of A: program batch_id reads row batch_id // top_k
    num_experts,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr = "pointer",
    SWAP_AB: tl.constexpr = False,
    # Gate|up fusion epilogue (GATE=False -> plain batched GEMM). No requant arm: the
    # full-precision chain has no quantized intermediate — down consumes the GLU output as is.
    GATE: tl.constexpr = False,
    ACT_FN: tl.constexpr = "silu",
    SWIGLU_ALPHA: tl.constexpr = None,
    SWIGLU_LIMIT: tl.constexpr = None,
    SIMULATE_UNFUSED: tl.constexpr = False,
    INTERMEDIATE_DTYPE: tl.constexpr = tl.bfloat16,
    PDL: tl.constexpr = False,
):
    """Full-precision batched expert matmul kernel: plain ``tl.dot`` over unquantized
    BF16/FP16 activations and weights, fp32 accumulation, no scales anywhere. ``GATE``
    computes gate|up as ONE stacked tile + dot (straight-line, both orientations) and
    applies the ``ACT_FN``/SwiGLU ``glu``. ``SWAP_AB`` (tuner axis, decode): weight
    output rows in the MMA M dim, the logical ``[BM, N]`` accumulator kept (``plain_dot``)."""
    if PDL:
        gdc_wait()
    batch_id, pid_n, expert_id, A, B, C, unused_scale_base, in_row, out_row = expert_setup(
        A,
        B,
        C,
        B,  # no scales on the full-precision path: a placeholder, returned untouched (Triton 3.6 cannot return None)
        ExpertIds,
        top_k,
        ScatterIdx,
        stride_a_m,
        stride_b_e,
        stride_c_m,
        0,
        stride_eid,
        ADVANCE_BS=False,
    )
    # EP sentinel: row routed to a non-local expert; output is left uninit.
    if is_off_rank(expert_id, num_experts):
        return

    n_width: tl.constexpr = 2 * BLOCK_SIZE_N if GATE else BLOCK_SIZE_N
    offs_bn = pid_n * n_width + tl.arange(0, n_width)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = operand_tile_ptrs(A, tl.arange(0, BLOCK_SIZE_M) * 0, offs_k, stride_a_m, stride_a_k, "pointer", True)
    # GATE reads one weight tile spanning the interleaved gate|up rows;
    # GATE=False -> the plain oriented tile.
    b_ptrs = weight_tile_ptrs(B, offs_bn, offs_k, stride_b_n, stride_b_k, SWAP_AB)

    accumulator = acc_init("dot", BLOCK_SIZE_M, n_width, False)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a, unused_act_scale = load_act_plain(a_ptrs, 0, 0, 0, None, 0, "pointer", False)
        w, unused_weight_scale = load_weight_plain(
            b_ptrs,
            BDescriptor,
            0,
            batched_weight_row(expert_id, pid_n, N, n_width, GATE),
            k * BLOCK_SIZE_K,
            GATE,
            False,
            B_MEMORY_MODE,
            SWAP_AB,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
        )
        accumulator = plain_dot(accumulator, a, w, SWAP_AB)
        a_ptrs, _, b_ptrs, _, _, _ = advance_ptrs(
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
            "pointer",
            "pointer",
            False,
            False,
            False,
        )

    if PDL:
        gdc_launch_dependents()
    gemm_epilogue(
        C,
        None,
        accumulator,
        out_row,
        pid_n,
        0,
        out_row,
        1,
        stride_c_n,
        1,
        1,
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
        FAKE_BATCH=True,
        Bias=Bias,
        stride_bias_e=stride_bias_e,
        stride_bias_n=stride_bias_n,
        PreAct=PreAct,
        stride_pa_m=stride_pa_m,
        stride_pa_n=stride_pa_n,
        global_row=expert_id,
    )


@bayesian_autotune(
    block_fp8_scale_mode_configs(
        with_weight_stream(
            get_accelerator_autotuning_configs(tune_block_nk=True, swap_ab=True, swap_block_sizes_m=(1, 2))
        )
    ),
    # S (routed rows) keyed like the fp8/mx batched siblings — decode re-tunes per batch;
    # GATE keys the gate|up arm separately (its stacked dot is 2*BN wide).
    ["N", "K", "S", "GATE", "BLOCK_N", "BLOCK_K", "GATE_SCALES"],
    n_trials=100,
    cold_banks=gemm_cold_banks,
    path_anchor_axes=PATH_ANCHOR_AXES,
    # BLOCK_SIZE_K/N are tuned axes; the K-loop is maskless and the N-tile store is
    # row-masked only — veto non-dividing tiles on both.
    prune_configs_by={
        "early_config_prune": compose_pruners(
            block_within_dim_pruner("K"),
            block_within_dim_pruner("N", "BLOCK_SIZE_N"),
            descriptor_support_pruner(),
            smem_pruner(),
            block_fp8_scale_mode_pruner(),
        )
    },
)
@triton.jit
def block_fp8_weight_only_matmul_batched_kernel(
    A,  # (rows, K) BF16/FP16 activations
    B,  # (num_experts, N, K) FP8 weights; under GATE the (num_experts, 2N, K) gate|up stack
    BDescriptor,  # host TMA descriptor over B viewed (E * rows, K_stored); read iff B_MEMORY_MODE != "pointer"
    Bs,  # coarse FP8 weight scales
    C,  # (S, N) output; under GATE the GLU intermediate
    Bias,  # (E, N_out) per-expert output bias, N_out = 2N under GATE; read iff not None
    PreAct,  # (rows, 2N) gated pre-activation, written iff not None (the GLU backward's Z)
    ExpertIds,  # (S,) — which expert each batch element routes to
    ScatterIdx,  # (S,) int — batch_id -> destination row of C; read only when not None
    # Shape
    S,
    N,
    K,
    # Strides
    stride_a_m,
    stride_a_k,
    stride_b_e,
    stride_b_k,
    stride_b_n,
    stride_bs_e,
    stride_bs_n,
    stride_bs_k,
    stride_c_m,
    stride_c_n,
    stride_bias_e,
    stride_bias_n,
    stride_pa_m,
    stride_pa_n,
    stride_eid,
    top_k,  # routed rows per source row of A: program batch_id reads row batch_id // top_k
    num_experts,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    B_MEMORY_MODE: tl.constexpr = "pointer",
    SCALE_MODE: tl.constexpr = "tile",  # where the coarse block scale lands (block_fp8_weight_only_dot)
    SCALE_POST: tl.constexpr = False,  # one scale block spans K (set at launch): "post", the output scale
    SWAP_AB: tl.constexpr = False,
    GATE: tl.constexpr = False,
    GATE_SCALES: tl.constexpr = False,
    ACT_FN: tl.constexpr = "silu",
    SWIGLU_ALPHA: tl.constexpr = None,
    SWIGLU_LIMIT: tl.constexpr = None,
    SIMULATE_UNFUSED: tl.constexpr = False,
    INTERMEDIATE_DTYPE: tl.constexpr = tl.bfloat16,
    PDL: tl.constexpr = False,
):
    """Batched FP8 W8A16 expert GEMM with optional fused gate/up activation."""
    MODE: tl.constexpr = "post" if SCALE_POST else SCALE_MODE
    if PDL:
        gdc_wait()
    batch_id, pid_n, expert_id, A, B, C, unused_scale_base, in_row, out_row = expert_setup(
        A,
        B,
        C,
        Bs,  # the scale leaf applies the expert offset
        ExpertIds,
        top_k,
        ScatterIdx,
        stride_a_m,
        stride_b_e,
        stride_c_m,
        stride_bs_e,
        stride_eid,
        ADVANCE_BS=False,
    )
    # EP sentinel: row routed to a non-local expert; output is left uninit.
    if is_off_rank(expert_id, num_experts):
        return

    n_width: tl.constexpr = 2 * BLOCK_SIZE_N if GATE else BLOCK_SIZE_N
    offs_bn = pid_n * n_width + tl.arange(0, n_width)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = operand_tile_ptrs(A, tl.arange(0, BLOCK_SIZE_M) * 0, offs_k, stride_a_m, stride_a_k, "pointer", True)
    b_ptrs = weight_tile_ptrs(B, offs_bn, offs_k, stride_b_n, stride_b_k, SWAP_AB)

    accumulator = acc_init("dot", BLOCK_SIZE_M, n_width, False)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a, unused_act_scale = load_act_plain(a_ptrs, 0, 0, 0, None, 0, "pointer", False)
        accumulator = block_fp8_weight_only_dot(
            accumulator,
            a,
            b_ptrs,
            BDescriptor,
            Bs,
            0,
            batched_weight_row(expert_id, pid_n, N, n_width, GATE),
            k * BLOCK_SIZE_K,
            expert_id,
            offs_bn,
            k * BLOCK_SIZE_K + offs_k,
            stride_bs_e,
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
        )
        a_ptrs, _, b_ptrs, _, _, _ = advance_ptrs(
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
            "pointer",
            "pointer",
            False,
            False,
            False,
        )

    if PDL:
        gdc_launch_dependents()
    gemm_epilogue(
        C,
        None,
        accumulator,
        out_row,
        pid_n,
        0,
        out_row,
        1,
        stride_c_n,
        1,
        1,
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
        FAKE_BATCH=True,
        Bias=Bias,
        stride_bias_e=stride_bias_e,
        stride_bias_n=stride_bias_n,
        PreAct=PreAct,
        stride_pa_m=stride_pa_m,
        stride_pa_n=stride_pa_n,
        global_row=expert_id,
        # "post": one scale block spans K, so the weight scale is a per-column output scale
        GlobalScale=Bs + weight_scale_rows(offs_bn, BLOCK_N, GATE_SCALES) * stride_bs_n if MODE == "post" else None,
        stride_global_e=stride_bs_e,
    )


GATE_UNSTACK_MAX_S = 16  # the unstacked-gate decode band (see the dispatch in the wrapper)


def unstacked_gate(
    gemm,
    output_dtype,
    simulate_unfused,
    act_fn,
    swiglu_alpha,
    swiglu_limit,
    quant_group=None,
    use_ue8m0=False,
    save_pre_activation=False,
):
    """The ``gate`` contract as one ungated GEMM over the stacked weight, ``gemm(intermediate_dtype)``,
    then the one-kernel ``fused_glu``. The GLU reads the fp32 accumulators as the stacked epilogue
    does; ``simulate_unfused`` lands them in ``output_dtype`` first, the unfused-reference order.
    ``quant_group`` requantizes the GLU output and returns ``[q, scales]``; ``save_pre_activation`` appends the raw
    gate|up output, the GLU's input."""
    [gate_up] = gemm(output_dtype if simulate_unfused else torch.float32)
    out = fused_glu(
        gate_up,
        act_fn,
        swiglu_alpha,
        swiglu_limit,
        quant_group=quant_group,
        use_ue8m0=use_ue8m0,
        out_dtype=output_dtype,
    )
    return with_pre_activation(
        list(out) if quant_group is not None else [out], gate_up if save_pre_activation else None
    )


def routed_rows_per_row(A: torch.Tensor, expert_ids: torch.Tensor) -> int:
    """Routed rows per row of ``A``: 1 when ``A`` holds every routed row, ``top_k`` when it holds one
    row per token (the gate_up reading the unexpanded hidden). Program ``s`` reads row ``s // top_k``."""
    S, rows = expert_ids.shape[0], A.shape[0]
    assert rows == 0 or S % rows == 0, f"{S} routed rows do not split evenly over A's {rows} rows"
    return S // rows if rows else 1


def routed_source_rows(A: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor | None:
    """Each routed row's source row of ``A`` (``s // top_k``) for a pass that lays the routed rows out, or ``None``
    when ``A`` already holds one row per routed row."""
    top_k = routed_rows_per_row(A, expert_ids)
    if top_k == 1:
        return None
    return torch.arange(expert_ids.shape[0], device=A.device, dtype=torch.int32) // top_k


@compile_time_only_triton_op(
    add_op_namespace_prefix("w8a8_block_dynamic_fp8_matmul_batched"),
    mutates_args=(),
    opaque=True,
)
def w8a8_block_dynamic_fp8_matmul_batched(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor | None,
    Bs: torch.Tensor,
    expert_ids: torch.Tensor,
    block_size: List[int],
    gate: bool = False,
    act_fn: str | None = "silu",
    swiglu_alpha: float | None = None,
    swiglu_limit: float | None = None,
    simulate_unfused: bool = False,
    activation_format: str | None = None,
    quantize_output: bool = False,
    output_dtype: torch.dtype | None = None,
    scatter_idx: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    save_pre_activation: bool = False,  # also return the fused GLU's (rows, 2N) pre-activation, for its backward
) -> List[torch.Tensor]:
    """Block-scale batched FP8 matmul: C[s] = A[s] @ B[expert_ids[s]].T; activations
    quantized offline in one pass. The ``gate``/``act_fn``/``swiglu_*``/``requant``/``output_dtype``
    flags are the dispatcher's gate|up fusion kwargs (torch custom ops take only primitives —
    ``matmul_batched`` unpacks the bundle). Program ``s`` reads row ``s // top_k`` of A and writes
    row ``scatter_idx[s]`` of C (None = row s). Returns ``[C]``, or ``[C, Cs]`` under
    ``requant``.

    A:  (rows, K) raw bf16/fp16 activations — row ``s // top_k`` per program
    B:  (num_experts, N, K) FP8 weights; under ``gate`` the (num_experts, 2N, K) gate|up stack
    Bs: (num_experts, N // block_n, K // block_k) per-block weight scales (2N under gate)
    """
    validate_dense_operands(A, B)

    output_dtype = resolve_output_dtype(output_dtype, A, As)
    # S is the routed-row count (one program per expert_id); A holds S // top_k rows when the
    # gate_up reads the unexpanded hidden.
    K = A.shape[1]
    S = expert_ids.shape[0]
    top_k = routed_rows_per_row(A, expert_ids)
    num_experts, n_rows, N = expert_weight_shape(B, gate)

    assert len(block_size) == 2, f"block_size must be [block_n, block_k], got {block_size}"
    block_n, block_k = block_size[0], block_size[1]
    require_moe_dims_aligned(N, K, block_n, block_k)
    assert Bs.shape == (num_experts, n_rows // block_n, K // block_k), (
        f"Bs shape {tuple(Bs.shape)} != expected ({num_experts}, {n_rows // block_n}, {K // block_k})"
    )

    bs_u8 = ue8m0_as_uint8(Bs)
    # Offline quant wins here even at decode. An inline quant would rerun once per N-tile
    # of the (S x N-tiles) grid, and block-FP8 quant is an fp32 amax+div per element, so
    # the redundant work outweighs the extra launch down to T=1 (inline only edges ahead
    # near T=64). UE8M0 quant is ~free per pass, which is why the MX kernels do it inline.
    assert activation_format in (None, "fp8"), f"block-dynamic activations are E4M3 ('fp8'), got {activation_format!r}"
    output_format = "fp8" if quantize_output else None
    requant = output_format is not None
    # the requantized intermediate's scale groups follow gate_up's block_n, and the
    # down consumes per-block_k — a non-square block format would misalign them
    assert not requant or block_size[0] == block_size[1], (
        f"the fused 'fp8' requant needs square quant blocks, got {block_size}"
    )
    # The decode band runs the ``gate`` contract UNSTACKED (``unstacked_gate``): this same op
    # with ``act_fn=None`` (the raw gate|up output), then the one-kernel ``fused_glu``. Both forms
    # read the same interleaved 2*BN-row tile; the fused epilogue's requant pins the output tile to
    # the quant block, which takes the narrower N grids the raw output tunes to at a few rows.
    # DeepSeek-V3 MoE decode (T=1, cold weights, graph): 73.2us unstacked vs 73.6 fused, bit-identical.
    # A requant is the same offline quant the raw activation gets below, applied to the GLU output.
    if gate and act_fn is not None and S <= GATE_UNSTACK_MAX_S:
        return unstacked_gate(
            lambda intermediate_dtype: w8a8_block_dynamic_fp8_matmul_batched(
                A,
                B,
                As,
                Bs,
                expert_ids,
                block_size,
                gate=True,
                act_fn=None,
                activation_format=activation_format,
                output_dtype=intermediate_dtype,
                scatter_idx=scatter_idx,
                bias=bias,
            ),
            output_dtype,
            simulate_unfused,
            act_fn,
            swiglu_alpha,
            swiglu_limit,
            quant_group=block_n if requant else None,
            use_ue8m0=bs_u8.dtype == torch.uint8,
            save_pre_activation=save_pre_activation,
        )
    # A raw (As is None) -> quantize here (offline); else pre-quantized (As given, e.g. the
    # requantized intermediate handed to the down projection).
    if As is None:
        A_q, A_s = fp8_act_quant_block_dynamic(A, block_k, use_ue8m0=bs_u8.dtype == torch.uint8)
    else:
        A_q, A_s = A, As
    if requant:
        C = A.new_empty(S, N, dtype=FP8_DTYPE)
        # UE8M0 model (ue8m0 weights) -> UE8M0 intermediate scales (whole-model contract);
        # the kernel infers the requant format from this dtype. fp32 weights keep fp32.
        cs_dtype = bs_u8.dtype  # uint8 (UE8M0) or float32 — the whole-model scale format
        Cs = torch.empty(S, N // block_n, device=A.device, dtype=cs_dtype)
    else:
        C = A.new_empty(S, gate_out_cols(N, gate, act_fn), dtype=output_dtype)
        Cs = None  # unread without an OUTPUT_FORMAT; strides literal below

    # the N tile is tuned (it may subdivide the block scale — see scale_subblock_pruner)
    grid = lambda meta: (S, triton.cdiv(N, meta["BLOCK_SIZE_N"]))  # noqa: E731

    pre_act = pre_activation_buffer(S, N, C, save_pre_activation and gate and act_fn is not None)
    with device_context(A.device):
        bias_stride_e, bias_stride_n = bias_strides(bias)
        compile_time_only_triton_wrap(w8a8_block_dynamic_fp8_matmul_batched_kernel)[grid](
            A_q,
            A_s,
            B,
            batched_weight_descriptor(B),
            bs_u8,
            C,
            Cs,
            bias,
            pre_act,
            expert_ids,
            scatter_idx,  # None = C is expert-sorted; read only when not None (folds at trace time)
            S,
            N,
            K,
            A_q.stride(0),
            A_q.stride(1),
            A_s.stride(0),
            B.stride(0),
            B.stride(2),
            B.stride(1),
            bs_u8.stride(0),
            bs_u8.stride(2),
            bs_u8.stride(1),
            C.stride(0),
            C.stride(1),
            Cs.stride(0) if requant else 1,
            Cs.stride(1) if requant else 1,
            bias_stride_e,
            bias_stride_n,
            *pre_activation_strides(pre_act),
            expert_ids.stride(0),
            top_k,
            BLOCK_SIZE_K=block_k,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_experts=num_experts,
            GATE=gate,
            ACT_FN=act_fn,
            SWIGLU_ALPHA=swiglu_alpha,
            SWIGLU_LIMIT=swiglu_limit,
            OUTPUT_FORMAT=output_format,
            SIMULATE_UNFUSED=simulate_unfused,
            INTERMEDIATE_DTYPE=tl_dtype(output_dtype),
            **pdl_launch_kwargs(),
        )

    return with_pre_activation([C, Cs] if requant else [C], pre_act)


@compile_time_only_triton_op(
    add_op_namespace_prefix("w8a8_block_static_fp8_matmul_batched"),
    mutates_args=(),
    opaque=True,
)
def w8a8_block_static_fp8_matmul_batched(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    expert_ids: torch.Tensor,
    block_size: List[int],
    gate: bool = False,
    act_fn: str | None = "silu",
    swiglu_alpha: float | None = None,
    swiglu_limit: float | None = None,
    simulate_unfused: bool = False,
    activation_format: str | None = None,
    quantize_output: bool = False,
    output_dtype: torch.dtype | None = None,
    scatter_idx: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    save_pre_activation: bool = False,  # also return the fused GLU's (rows, 2N) pre-activation, for its backward
) -> List[torch.Tensor]:
    """Block-scale batched FP8 matmul with a static (per-tensor calibrated) activation scale — the
    block-dynamic batched sibling with the 2D ``block_static`` format. ``A`` is raw here: the op
    quantizes it against the scalar ``As`` (offline), the kernel applies the per-block weight scales
    in the K-loop and the scalar once post-loop. Returns ``[C]``, or ``[C, Cs]`` under
    ``output_format="fp8"`` (the per-row output scale is independent of the per-tensor input scale).

    A:  (rows, K) raw bf16/fp16 activations — row ``s // top_k`` per program
    B:  (num_experts, N, K) FP8 weights; under ``gate`` the (num_experts, 2N, K) gate|up stack
    As: scalar / (1,) for one calibrated scale, or (num_experts,) for a MoE that
        calibrates each expert separately
    Bs: (num_experts, N // block_n, K // block_k) per-block weight scales (2N under gate)
    """
    validate_dense_operands(A, B)

    output_dtype = resolve_output_dtype(output_dtype, A, None)
    K = A.shape[1]
    S = expert_ids.shape[0]
    top_k = routed_rows_per_row(A, expert_ids)
    num_experts, n_rows, N = expert_weight_shape(B, gate)

    assert len(block_size) == 2, f"block_size must be [block_n, block_k], got {block_size}"
    block_n, block_k = block_size[0], block_size[1]
    require_moe_dims_aligned(N, K, block_n, block_k)
    assert Bs.shape == (num_experts, n_rows // block_n, K // block_k), (
        f"Bs shape {tuple(Bs.shape)} != expected ({num_experts}, {n_rows // block_n}, {K // block_k})"
    )
    assert activation_format in (None, "fp8"), f"block-static activations are E4M3 ('fp8'), got {activation_format!r}"
    output_format = "fp8" if quantize_output else None
    requant = output_format is not None
    assert not requant or block_n == block_k, f"the fused 'fp8' requant needs square quant blocks, got {block_size}"

    A_q, As, as_stride = static_expert_act_operands(A, As, num_experts)
    bs_u8 = ue8m0_as_uint8(Bs)
    if requant:
        C = A.new_empty(S, N, dtype=FP8_DTYPE)
        Cs = torch.empty(S, N // block_n, device=A.device, dtype=bs_u8.dtype)
    else:
        C = A.new_empty(S, gate_out_cols(N, gate, act_fn), dtype=output_dtype)
        Cs = None  # unread without an OUTPUT_FORMAT; strides literal below

    # the N tile is tuned (it may subdivide the block scale — see scale_subblock_pruner)
    grid = lambda meta: (S, triton.cdiv(N, meta["BLOCK_SIZE_N"]))  # noqa: E731

    pre_act = pre_activation_buffer(S, N, C, save_pre_activation and gate and act_fn is not None)
    with device_context(A.device):
        bias_stride_e, bias_stride_n = bias_strides(bias)
        compile_time_only_triton_wrap(w8a8_block_static_fp8_matmul_batched_kernel)[grid](
            A_q,
            As,
            B,
            batched_weight_descriptor(B),
            bs_u8,
            C,
            Cs,
            bias,
            pre_act,
            expert_ids,
            scatter_idx,  # None = C is expert-sorted; read only when not None (folds at trace time)
            S,
            N,
            K,
            A_q.stride(0),
            A_q.stride(1),
            B.stride(0),
            B.stride(2),
            B.stride(1),
            as_stride,
            bs_u8.stride(0),
            bs_u8.stride(2),
            bs_u8.stride(1),
            C.stride(0),
            C.stride(1),
            Cs.stride(0) if requant else 1,
            Cs.stride(1) if requant else 1,
            bias_stride_e,
            bias_stride_n,
            *pre_activation_strides(pre_act),
            expert_ids.stride(0),
            top_k,
            num_experts,
            BLOCK_SIZE_K=block_k,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GATE=gate,
            ACT_FN=act_fn,
            SWIGLU_ALPHA=swiglu_alpha,
            SWIGLU_LIMIT=swiglu_limit,
            OUTPUT_FORMAT=output_format,
            SIMULATE_UNFUSED=simulate_unfused,
            INTERMEDIATE_DTYPE=tl_dtype(output_dtype),
            **pdl_launch_kwargs(),
        )

    return with_pre_activation([C, Cs] if requant else [C], pre_act)


@compile_time_only_triton_op(
    add_op_namespace_prefix("w8a8_tensor_dynamic_fp8_matmul_batched"),
    mutates_args=(),
    opaque=True,
)
def w8a8_tensor_dynamic_fp8_matmul_batched(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor | None,
    Bs: torch.Tensor,
    expert_ids: torch.Tensor,
    gate: bool = False,
    act_fn: str | None = "silu",
    swiglu_alpha: float | None = None,
    swiglu_limit: float | None = None,
    simulate_unfused: bool = False,
    output_dtype: torch.dtype | None = None,
    scatter_idx: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    activation_scale_ub: float | None = None,
    save_pre_activation: bool = False,  # also return the fused GLU's (rows, 2N) pre-activation, for its backward
) -> List[torch.Tensor]:
    """Tensor-scale / row-wise batched FP8 matmul: C[s] = A[s] @ B[expert_ids[s]].T. ``A`` raw
    (``As`` None) -> quantized here (offline, per-token); else pre-quantized (``As`` given).
    Program ``s`` reads row ``s // top_k`` of A and writes row ``scatter_idx[s]`` of C (None = row s).

    A:  (rows, K) raw or pre-quantized FP8 activations — row ``s // top_k`` per program
    B:  (num_experts, N, K) FP8 expert weights; under ``gate`` the (num_experts, 2N, K) stack
    As: (rows,) per-token scales alongside a pre-quantized A, or — on a raw A — the calibrated
        (static) activation scale: one value, or one per expert
    Bs: (num_experts,) or (num_experts, 1, 1) per-expert weight scales, or (num_experts, N, 1)
        row-wise (2N rows under ``gate``)
    """
    validate_dense_operands(A, B)

    output_dtype = resolve_output_dtype(output_dtype, A, As)
    K = A.shape[1]
    S = expert_ids.shape[0]
    top_k = routed_rows_per_row(A, expert_ids)
    num_experts, rows, _ = B.shape
    # under gate|up fusion B is the (E, 2N, K) stack; N is the per-projection output width
    N = rows // 2 if gate else rows

    Bs = normalize_per_expert_scale(Bs, num_experts)

    bs_u8 = ue8m0_as_uint8(Bs)
    qA, As, as_stride_m, as_stride_e = tensor_wide_act_operands(
        A, As, num_experts, activation_scale_ub=activation_scale_ub
    )
    C = A.new_empty(S, gate_out_cols(N, gate, act_fn), dtype=output_dtype)

    def grid(META):
        return (S, triton.cdiv(N, META["BLOCK_SIZE_N"]))

    pre_act = pre_activation_buffer(S, N, C, save_pre_activation and gate and act_fn is not None)
    with device_context(A.device):
        bias_stride_e, bias_stride_n = bias_strides(bias)
        compile_time_only_triton_wrap(w8a8_tensor_dynamic_fp8_matmul_batched_kernel)[grid](
            qA,
            As,
            B,
            batched_weight_descriptor(B),
            bs_u8,
            C,
            bias,
            pre_act,
            expert_ids,
            scatter_idx,  # None = C is expert-sorted; read only when not None (folds at trace time)
            S,
            N,
            K,
            qA.stride(0),
            qA.stride(1),
            as_stride_m,
            as_stride_e,
            B.stride(0),
            B.stride(2),
            B.stride(1),
            bs_u8.stride(0),
            row_scale_stride(bs_u8),
            C.stride(0),
            C.stride(1),
            bias_stride_e,
            bias_stride_n,
            *pre_activation_strides(pre_act),
            expert_ids.stride(0),
            top_k,
            num_experts=num_experts,
            GATE=gate,
            ACT_FN=act_fn,
            SWIGLU_ALPHA=swiglu_alpha,
            SWIGLU_LIMIT=swiglu_limit,
            SIMULATE_UNFUSED=simulate_unfused,
            **pdl_launch_kwargs(),
        )

    return with_pre_activation([C], pre_act)


@compile_time_only_triton_op(add_op_namespace_prefix("mx_dynamic_matmul_batched"), mutates_args=(), opaque=True)
def mx_dynamic_matmul_batched(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor | None,
    Bs: torch.Tensor,
    expert_ids: torch.Tensor,
    gate: bool = False,
    act_fn: str | None = "silu",
    swiglu_alpha: float | None = None,
    swiglu_limit: float | None = None,
    simulate_unfused: bool = False,
    activation_format: str | None = None,
    quantize_output: bool = False,
    output_dtype: torch.dtype | None = None,
    scatter_idx: torch.Tensor | None = None,
    a_global_scale: torch.Tensor | None = None,
    b_global_scale: torch.Tensor | None = None,
    output_global_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    a_pre_quant_scale: torch.Tensor | None = None,
    save_pre_activation: bool = False,  # also return the fused GLU's (rows, 2N) pre-activation, for its backward
) -> List[torch.Tensor]:
    """Batched MX matmul ``C[s] = A[s] @ B[expert_ids[s]].T``; activations quantized
    inline in the kernel (decode: one act row per program, inline is free). The
    ``gate``/``act_fn``/``swiglu_*``/``requant``/``output_dtype`` flags are ``matmul_batched``'s
    gate|up fusion kwargs. Program ``s`` reads row ``s // top_k`` of A and writes row
    ``scatter_idx[s]`` of C (None = row s). Returns ``[C]``, or
    ``[C, Cs]`` under ``requant``. Weight format is detected from ``B.dtype``: ``int8`` → packed
    E2M1 (MXFP4, ``B`` is ``(num_experts, N, K//2)``); ``float8_e4m3fn`` → unpacked E4M3 (MXFP8);
    both use UE8M0 group-32 scales; under ``gate`` the (num_experts, 2N, K[/2]) gate|up stack.

    A:  (rows, K) activations — raw bf16/fp16/fp32 (inline-quant) or pre-quantized E4M3
    expert_ids: (S,) which expert each routed row uses
    """
    assert A.ndim == 2 and B.ndim == 3 and Bs.ndim in (3, 5)  # 5D = pre-swizzled
    assert expert_ids.ndim == 1
    # A raw (As None) -> quantized inline in the kernel (decode-free UE8M0); pre-quantized
    # (As given, e.g. the down reading a requantized intermediate) -> loaded with its scales
    # (the kernel folds on As is None).
    # the kernel quantizes raw A inline on this grid (fp4 formats pack in-register);
    # NVFP4 batched runs on the software arms — decode grid BM <= 16 < the native
    # mxf4nvf4 M=128 staging (scalar / swap-scalar column-unpack + E4M3 scale decode)
    activation_format = resolve_activation_format(activation_format, B, Bs)
    output_format = activation_format if quantize_output else None
    requant = quantize_output
    if a_pre_quant_scale is not None and activation_format != "fp8":
        assert As is None, "pre_quant_scale applies before activation quantization; pass raw inputs"
        A = permute_routed_rows(
            A,
            None,
            expert_ids.numel(),
            routed_source_rows(A, expert_ids),
            expert_ids=expert_ids,
            pre_quant_scale=a_pre_quant_scale,
            num_experts=B.shape[0],
        )
    if activation_format == "fp8":
        assert not quantize_output and a_global_scale is None, (
            "ordinary FP8 inputs use As=input_scale and no fused requant"
        )
        output_dtype = resolve_output_dtype(output_dtype, A, None)
        group = mx_scale_family(Bs, A.shape[-1])
        A, As, a_global_scale = prepare_fp8_mx_inputs(
            A,
            As,
            ue8m0_as_uint8(Bs).dtype,
            group,
            B.shape[0],
            expert_ids.numel(),
            routed_source_rows(A, expert_ids),
            expert_ids=expert_ids,
            pre_quant_scale=a_pre_quant_scale,
        )
    if As is not None:
        assert (As.dtype == torch.float8_e4m3fn) == (Bs.dtype == torch.float8_e4m3fn), (
            f"activation scales ({As.dtype}) must match the weight scale family ({Bs.dtype})"
        )
    pre_quantized = As is not None
    assert B.dtype in (torch.int8, torch.float8_e4m3fn), (
        f"B must be int8 (packed E2M1) or float8_e4m3fn (E4M3), got {B.dtype}"
    )
    WEIGHT_VALUES_PER_BYTE = NIBBLES_PER_BYTE if B.dtype == torch.int8 else 1
    # NVFP4 raw activations pre-quantize HERE, above the layout derivation below — the quant
    # packs A to E2M1, so ACT_VALUES_PER_BYTE and K must be read off the packed tensor. Offline
    # beats the inline arm at every M for NVFP4 (unlike the UE8M0 formats, whose exponent-only
    # inline quant is free): its E4M3 block scale costs an amax divide plus a global normalize
    # per group, and the decode grid re-runs that in every N-tile program against the SAME
    # routed row. Measured bit-identical, GLM decode gate_up 34.2 -> 31.9us, down 18.9 -> 16.9us.
    # The act scale stays affine under a swizzled weight: load_act_mx reads it off as_ptrs
    # row-major, SWIZZLED_SCALES governs only the weight side.
    if As is None and activation_format == "nvfp4" and A.dtype not in (torch.int8, torch.float8_e4m3fn):
        # a per-expert g_a quantizes each routed row against ITS expert's global, the row -> expert
        # map being this op's own `expert_ids`; a gathered A holds one row per token, routed to
        # top_k experts at once, so it quantizes per routed row, through the gather
        top_k = routed_rows_per_row(A, expert_ids)
        quantize_per_routed_row = is_per_expert_global(a_global_scale) and top_k > 1
        routed_rows = (
            torch.arange(expert_ids.shape[0], device=A.device, dtype=torch.int32) // top_k
            if quantize_per_routed_row
            else None
        )
        A, As = MX_ACT_QUANT["nvfp4"](
            A,
            global_scale=normalize_global_scale(a_global_scale, B.shape[0]),
            expert_index=expert_ids,
            gather_idx=routed_rows,
        )
        pre_quantized = True
    # int8 A = caller-provided packed-E2M1 activations (W4A4, native mxf4 MMA): K is two
    # values per stored byte and the scales are mandatory (nothing left to quantize).
    ACT_VALUES_PER_BYTE = NIBBLES_PER_BYTE if A.dtype == torch.int8 else 1
    if ACT_VALUES_PER_BYTE == NIBBLES_PER_BYTE:
        assert As is not None, "packed-E2M1 activations need their UE8M0 scales (As)"

    output_dtype = resolve_output_dtype(output_dtype, A, As)
    K = A.shape[1] * ACT_VALUES_PER_BYTE
    S = expert_ids.shape[0]
    top_k = routed_rows_per_row(A, expert_ids)
    num_experts, n_rows, N = expert_weight_shape(B, gate)
    K_b = B.shape[2]
    assert K == WEIGHT_VALUES_PER_BYTE * K_b, f"K (={K}) must equal {WEIGHT_VALUES_PER_BYTE} * B.shape[2] (={K_b})"
    # Bs arrives either row-major (num_experts, n_rows, K // scale_group) — read affine — or
    # already SWIZZLE_32_4_4 (5D: 1, num_experts * n_rows // 128, cols // 4, 2, 256), the shared
    # checkpoint layout swizzled once at model load (the deployment contract, no per-call
    # rearrange). The format is the scale dtype (E4M3 = NVFP4 group-16, UE8M0 = MX group-32); the
    # swizzled cols encode (K // scale_group) // 4.
    swizzled_scales = Bs.ndim == 5
    scale_group = mx_scale_family(Bs, K)
    if not swizzled_scales:
        assert Bs.shape == (num_experts, n_rows, K // scale_group), (
            f"Bs shape {tuple(Bs.shape)} != ({num_experts}, {n_rows}, {K // scale_group})"
        )
    else:
        # the artifact's expert count and per-expert row blocks must match THIS weight stack — a
        # wrong-layer artifact with a matching K would otherwise dequantize with garbage scales silently
        assert Bs.shape[:2] == (num_experts, triton.cdiv(n_rows, 128)), (
            f"swizzled Bs carries {tuple(Bs.shape[:2])} (experts, 128-row blocks), expected "
            f"{(num_experts, triton.cdiv(n_rows, 128))} for ({n_rows}, K) weights — wrong artifact"
        )

    a_u8 = e2m1_as_uint8(A)
    as_u8 = ue8m0_as_uint8(As)  # None when raw (A quantized inline)
    b_u8 = e2m1_as_uint8(B)
    bs_u8 = ue8m0_as_uint8(Bs)
    # The op never swizzles: Bs is read in whatever layout it arrives (format-agnostic — MX or
    # NVFP4). A pre-swizzled SWIZZLE_32_4_4 Bs (5D, the shared checkpoint layout the grouped kernel
    # also consumes) takes the fast descriptor/gather path; a row-major (3D) Bs takes the affine
    # path at no penalty. Callers swizzle once at load (public swizzle_mx_scales) to opt into perf.
    # The descriptor is built only on the swizzled path — the un-swizzled arm never reads it (None).
    bs_descriptor = swizzled_scale_descriptor(bs_u8) if swizzled_scales else None
    # Requant scales are written ROW-MAJOR (never SWIZZLE_32_4_4), unlike the grouped/2D
    # requant which fuse the swizzle in-epilogue. This is deliberate, not a gap: batched is the
    # decode kernel — one distinct routed row per program (FAKE_BATCH replicates it across the BM
    # lanes), so it never forms the 128-distinct-row MMA tile the tcgen05 swizzled scaled-MMA
    # fast path needs. Swizzled scales give decode no speedup, and the 128-row swizzle block
    # can't be written from a one-row-per-program grid without cross-program collisions. The
    # down projection reads this row-major intermediate directly (its As is row-major too).
    if output_format in ("mxfp4", "nvfp4"):
        # packed E2M1 intermediate (nibble pairs along N) + group scales (UE8M0 for MX,
        # E4M3 for NVFP4) — feeds a W4A4 down as-is
        assert N % (2 * scale_group) == 0, f"N (={N}) must be a multiple of {2 * scale_group} to pack E2M1 pairs"
        C = a_u8.new_empty((S, N // 2), dtype=torch.int8)
        Cs = torch.empty(
            S,
            N // scale_group,
            device=a_u8.device,
            dtype=bs_u8.dtype,  # UE8M0 -> uint8, NVFP4 -> e4m3 (the binder-safe weight-scale dtype)
        )
    elif requant:
        C = a_u8.new_empty((S, N), dtype=FP8_DTYPE)
        Cs = torch.empty(S, N // MX_SCALE_GROUP_K, device=a_u8.device, dtype=torch.uint8)
    else:
        C = a_u8.new_empty((S, gate_out_cols(N, gate, act_fn)), dtype=output_dtype)
        Cs = None  # unread without an OUTPUT_FORMAT; strides literal below

    def grid(META):
        return (S, triton.cdiv(N, META["BLOCK_SIZE_N"]))

    # NVFP4 accumulator correction: the per-expert g_a·g_b product folded onto the fp32 accumulator.
    # g_b per expert and g_a scalar go down SEPARATELY; the kernel multiplies them in-register
    # (the old host-side g_a*g_b product was a torch launch per GEMM per call)
    input_global_scale = normalize_global_scale(b_global_scale, B.shape[0])
    act_global_scale = normalize_global_scale(a_global_scale, B.shape[0])
    out_global_scale = normalize_global_scale(output_global_scale, B.shape[0])
    pre_act = pre_activation_buffer(S, N, C, save_pre_activation and gate and act_fn is not None)
    with device_context(a_u8.device):
        bias_stride_e, bias_stride_n = bias_strides(bias)
        compile_time_only_triton_wrap(mx_dynamic_matmul_batched_kernel)[grid](
            a_u8,
            as_u8,  # None when raw (A quantized inline)
            b_u8,
            batched_weight_descriptor(b_u8, B),
            bs_u8,
            bs_descriptor,
            C,
            Cs,
            bias,
            pre_act,
            act_global_scale,  # AsGlobal: g_a per tensor or per expert (acc, and the inline-quant arm's A/g_a)
            input_global_scale,  # AsBsGlobal = g_b per expert (acc; g_a folds in-kernel via AsGlobal)
            # CsGlobal: requant output normalization (next proj's provided input_scale); None folds out
            out_global_scale,
            expert_ids,
            scatter_idx,  # None = C is expert-sorted; read only when not None (folds at trace time)
            S,
            N,
            K,
            a_u8.stride(0),
            a_u8.stride(1),
            as_u8.stride(0) if pre_quantized else 1,
            b_u8.stride(0),
            b_u8.stride(2),
            b_u8.stride(1),
            bs_u8.stride(0),
            bs_u8.stride(2),
            bs_u8.stride(1),
            C.stride(0),
            C.stride(1),
            Cs.stride(0) if requant else 1,
            Cs.stride(1) if requant else 1,
            bias_stride_e,
            bias_stride_n,
            *pre_activation_strides(pre_act),
            global_scale_stride(act_global_scale),
            global_scale_stride(input_global_scale),
            global_scale_stride(out_global_scale),
            expert_ids.stride(0),
            top_k,
            SCALE_GROUP_K=scale_group,
            num_experts=num_experts,
            SWIZZLED_SCALES=swizzled_scales,
            ACTIVATION_FORMAT=activation_format,
            GATE=gate,
            ACT_FN=act_fn,
            SWIGLU_ALPHA=swiglu_alpha,
            SWIGLU_LIMIT=swiglu_limit,
            OUTPUT_FORMAT=output_format,
            SIMULATE_UNFUSED=simulate_unfused,
            INTERMEDIATE_DTYPE=tl_dtype(output_dtype),
            **pdl_launch_kwargs(),
        )
    return with_pre_activation([C, Cs] if requant else [C], pre_act)


@compile_time_only_triton_op(
    add_op_namespace_prefix("full_precision_matmul_batched"),
    mutates_args=(),
    opaque=True,
)
def full_precision_matmul_batched(
    A: torch.Tensor,
    B: torch.Tensor,
    expert_ids: torch.Tensor,
    gate: bool = False,
    act_fn: str | None = "silu",
    swiglu_alpha: float | None = None,
    swiglu_limit: float | None = None,
    simulate_unfused: bool = False,
    activation_format: str | None = None,
    quantize_output: bool = False,
    output_dtype: torch.dtype | None = None,
    scatter_idx: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    save_pre_activation: bool = False,  # also return the fused GLU's (rows, 2N) pre-activation, for its backward
) -> List[torch.Tensor]:
    """Full-precision (BF16/FP16) batched matmul: C[s] = A[s] @ B[expert_ids[s]].T — no
    quantization anywhere, fp32 accumulation. ``gate``/``act_fn``/``swiglu_*``/
    ``simulate_unfused`` are the dispatcher's gate|up fusion kwargs (GLU only; ``requant`` is
    meaningless without a quantized format). Program ``s`` reads row ``s // top_k`` of A and
    writes row ``scatter_idx[s]`` of C (None = row s).

    A:  (rows, K) BF16/FP16 activations — row ``s // top_k`` per program
    B:  (num_experts, N, K) expert weights in A's dtype; under ``gate`` the (num_experts, 2N, K) stack
    """
    validate_dense_operands(A, B)
    assert A.dtype == B.dtype and A.dtype in (torch.bfloat16, torch.float16), (
        f"full-precision path needs matching BF16/FP16 A and B, got {A.dtype} / {B.dtype}"
    )
    assert activation_format in (None, "bf16") and not quantize_output, (
        "the full-precision path quantizes nothing — no quantized activation format or requant applies"
    )

    output_dtype = resolve_output_dtype(output_dtype, A, None)
    K = A.shape[1]
    S = expert_ids.shape[0]
    top_k = routed_rows_per_row(A, expert_ids)
    num_experts, _, N = expert_weight_shape(B, gate)
    C = A.new_empty(S, gate_out_cols(N, gate, act_fn), dtype=output_dtype)

    def grid(META):
        return (S, triton.cdiv(N, META["BLOCK_SIZE_N"]))

    pre_act = pre_activation_buffer(S, N, C, save_pre_activation and gate and act_fn is not None)
    with device_context(A.device):
        bias_stride_e, bias_stride_n = bias_strides(bias)
        compile_time_only_triton_wrap(full_precision_matmul_batched_kernel)[grid](
            A,
            B,
            batched_weight_descriptor(B),
            C,
            bias,
            pre_act,
            expert_ids,
            scatter_idx,  # None = C is expert-sorted; read only when not None (folds at trace time)
            S,
            N,
            K,
            A.stride(0),
            A.stride(1),
            B.stride(0),
            B.stride(2),
            B.stride(1),
            C.stride(0),
            C.stride(1),
            bias_stride_e,
            bias_stride_n,
            *pre_activation_strides(pre_act),
            expert_ids.stride(0),
            top_k,
            num_experts=num_experts,
            GATE=gate,
            ACT_FN=act_fn,
            SWIGLU_ALPHA=swiglu_alpha,
            SWIGLU_LIMIT=swiglu_limit,
            SIMULATE_UNFUSED=simulate_unfused,
            INTERMEDIATE_DTYPE=tl_dtype(output_dtype),
            **pdl_launch_kwargs(),
        )

    return with_pre_activation([C], pre_act)


@compile_time_only_triton_op(
    add_op_namespace_prefix("block_fp8_weight_only_matmul_batched"),
    mutates_args=(),
    opaque=True,
)
def block_fp8_weight_only_matmul_batched(
    A: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    expert_ids: torch.Tensor,
    gate: bool = False,
    act_fn: str | None = "silu",
    swiglu_alpha: float | None = None,
    swiglu_limit: float | None = None,
    simulate_unfused: bool = False,
    output_dtype: torch.dtype | None = None,
    scatter_idx: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    save_pre_activation: bool = False,  # also return the fused GLU's (rows, 2N) pre-activation, for its backward
) -> List[torch.Tensor]:
    """FP8 W8A16 expert GEMM with in-tile weight rescaling. Program ``s`` reads row ``s // top_k`` of A."""
    validate_dense_operands(A, B)
    assert A.dtype in (torch.bfloat16, torch.float16), "FP8 weight-only takes raw BF16/FP16 activations"
    Bs, scale_block_n, scale_block_k = block_fp8_weight_scale_grid(B, Bs, gate)
    Bs = ue8m0_as_uint8(Bs)

    output_dtype = resolve_output_dtype(output_dtype, A, None)
    K = A.shape[1]
    S = expert_ids.shape[0]
    num_experts, _, N = expert_weight_shape(B, gate)
    C = A.new_empty(S, gate_out_cols(N, gate, act_fn), dtype=output_dtype)

    def grid(META):
        return (S, triton.cdiv(N, META["BLOCK_SIZE_N"]))

    pre_act = pre_activation_buffer(S, N, C, save_pre_activation and gate and act_fn is not None)
    with device_context(A.device):
        bias_stride_e, bias_stride_n = bias_strides(bias)
        compile_time_only_triton_wrap(block_fp8_weight_only_matmul_batched_kernel)[grid](
            A,
            B,
            batched_weight_descriptor(B),
            Bs,
            C,
            bias,
            pre_act,
            expert_ids,
            scatter_idx,  # None = C is expert-sorted; read only when not None (folds at trace time)
            S,
            N,
            K,
            A.stride(0),
            A.stride(1),
            B.stride(0),
            B.stride(2),
            B.stride(1),
            Bs.stride(0),
            Bs.stride(1),
            Bs.stride(2),
            C.stride(0),
            C.stride(1),
            bias_stride_e,
            bias_stride_n,
            *pre_activation_strides(pre_act),
            expert_ids.stride(0),
            routed_rows_per_row(A, expert_ids),
            num_experts,
            BLOCK_N=scale_block_n,
            BLOCK_K=scale_block_k,
            GATE=gate,
            GATE_SCALES=gate and Bs.shape[1] > 1,
            SCALE_POST=scale_block_k >= K,
            ACT_FN=act_fn,
            SWIGLU_ALPHA=swiglu_alpha,
            SWIGLU_LIMIT=swiglu_limit,
            SIMULATE_UNFUSED=simulate_unfused,
            INTERMEDIATE_DTYPE=tl_dtype(output_dtype),
            **pdl_launch_kwargs(),
        )

    return with_pre_activation([C], pre_act)


@compile_time_only_triton_op(
    add_op_namespace_prefix("mx_weight_only_matmul_batched"),
    mutates_args=(),
    opaque=True,
)
def mx_weight_only_matmul_batched(
    A: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    expert_ids: torch.Tensor,
    gate: bool = False,
    act_fn: str | None = "silu",
    swiglu_alpha: float | None = None,
    swiglu_limit: float | None = None,
    simulate_unfused: bool = False,
    output_dtype: torch.dtype | None = None,
    scatter_idx: torch.Tensor | None = None,
    b_global_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    save_pre_activation: bool = False,  # also return the fused GLU's (rows, 2N) pre-activation, for its backward
) -> List[torch.Tensor]:
    """weight-only batched (decode) matmul: ``C[s] = A[s] @ B[expert_ids[s]].T`` with raw bf16/fp16
    activations against MXFP4/NVFP4/MXFP8 weights upcast to bf16 in-loop — the ``matmul_ogs`` format.
    Affine (3D) weight scales — UE8M0 group-32 (MX) or E4M3 group-16 (NVFP4, whose per-expert
    fp32 ``b_global_scale`` ``(E,)`` recovers on the accumulator; ``None`` = single-level).
    Returns ``[C]``."""
    assert A.dtype in (torch.bfloat16, torch.float16, torch.float32), (
        f"weight-only takes a raw bf16/fp16/fp32 activation, got {A.dtype}"
    )
    assert Bs.ndim == 3, f"weight-only batched takes affine (3D) weight scales, got ndim={Bs.ndim}"
    output_dtype = resolve_output_dtype(output_dtype, A, None)
    # gate|up runs as PAIRED_GLU: the upcast bf16 dot gains no native MMA from a stacked 2*BN tile, which only
    # halves occupancy on the weight-bandwidth-bound loop
    paired = gate and act_fn is not None
    K = A.shape[1]
    S = expert_ids.shape[0]
    top_k = routed_rows_per_row(A, expert_ids)
    WEIGHT_VALUES_PER_BYTE = 2 if B.dtype == torch.int8 else 1
    num_experts, rows, K_b = B.shape
    assert K == WEIGHT_VALUES_PER_BYTE * K_b, f"K ({K}) must equal {WEIGHT_VALUES_PER_BYTE} * B.shape[2] ({K_b})"
    N = rows if paired else rows // 2 if gate else rows
    scale_group = mx_scale_family(Bs, K)
    assert Bs.dtype != torch.float8_e4m3fn or scale_group == NVFP4_SCALE_GROUP_K, (
        "group-32 E4M3 FP4 weights require calibrated FP8 activations"
    )
    b_global_scale = normalize_global_scale(b_global_scale, num_experts)
    C = A.new_empty(S, rows // 2 if paired else gate_out_cols(N, gate, act_fn), dtype=output_dtype)
    b_u8 = e2m1_as_uint8(B)
    bs_u8 = ue8m0_as_uint8(Bs)

    def grid(META):
        return (S, triton.cdiv(N, META["BLOCK_SIZE_N"]))

    pre_act = pre_activation_buffer(S, rows // 2 if gate else N, C, save_pre_activation and gate and act_fn is not None)
    with device_context(A.device):
        bias_stride_e, bias_stride_n = bias_strides(bias)
        compile_time_only_triton_wrap(mx_weight_only_matmul_batched_kernel)[grid](
            A,
            b_u8,
            batched_weight_descriptor(b_u8, B),
            bs_u8,
            b_global_scale,
            C,
            bias,
            pre_act,
            expert_ids,
            scatter_idx,
            S,
            N,
            K,
            A.stride(0),
            A.stride(1),
            b_u8.stride(0),
            b_u8.stride(2),
            b_u8.stride(1),
            bs_u8.stride(0),
            bs_u8.stride(1),
            bs_u8.stride(2),
            C.stride(0),
            C.stride(1),
            bias_stride_e,
            bias_stride_n,
            *pre_activation_strides(pre_act),
            global_scale_stride(b_global_scale),
            expert_ids.stride(0),
            top_k,
            num_experts=num_experts,
            SCALE_GROUP_K=scale_group,
            WEIGHT_VALUES_PER_BYTE=WEIGHT_VALUES_PER_BYTE,
            GATE=gate and not paired,
            PAIRED_GLU=paired,
            ACT_FN=act_fn,
            SWIGLU_ALPHA=swiglu_alpha,
            SWIGLU_LIMIT=swiglu_limit,
            SIMULATE_UNFUSED=simulate_unfused,
            INTERMEDIATE_DTYPE=tl_dtype(output_dtype),
            **pdl_launch_kwargs(),
        )

    return with_pre_activation([C], pre_act)


@compile_time_only_triton_op(
    add_op_namespace_prefix("int_weight_only_matmul_batched"),
    mutates_args=(),
    opaque=True,
)
@path_autotune(("gather", "permute"))
def int_weight_only_matmul_batched(
    A: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    expert_ids: torch.Tensor,
    gate: bool = False,
    act_fn: str | None = "silu",
    swiglu_alpha: float | None = None,
    swiglu_limit: float | None = None,
    simulate_unfused: bool = False,
    output_dtype: torch.dtype | None = None,
    scatter_idx: torch.Tensor | None = None,
    b_zero: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    b_perm: torch.Tensor | None = None,
    a_pre_quant_scale: torch.Tensor | None = None,
    a_scale: torch.Tensor | None = None,
    b_scale2: torch.Tensor | None = None,
    save_pre_activation: bool = False,  # also return the fused GLU's (rows, 2N) pre-activation, for its backward
) -> List[torch.Tensor]:
    """Integer weight-only batched (decode) matmul: ``C[s] = A[s] @ B[expert_ids[s]].T`` with raw bf16/fp16
    activations against 2/4/8-bit integer weights, ``B`` ``(E, N, K // VPW)`` interleaved uint32 words
    (``int_weight_only_matmul_2d``), ``Bs`` ``(E, N, K // group)`` float
    group scales, ``b_zero`` the matching integer zero points (``None``: symmetric) and ``b_perm`` ``(E, K)`` int32
    the act-order K orders (``None``: natural): the kernel gathers each row's columns itself, or one
    ``permute_routed_rows`` launch lays the rows out first, as the path tuner timed it (B200, Qwen3-30B-A3B gate|up:
    S=8 8.8 vs 9.8us for the gather, S=32 a tie, S=128 70.6 vs 68.0us and S=512 236.6 vs 224.4us for the permute).
    Returns ``[C]``. The weight
    is dequantized to the activation dtype (``((q - zero) * scale)`` rounded in the scale dtype, then cast), as the
    torch
    "dequantize, then matmul" reference does, so results match it up to fp32 summation order."""
    bits = validate_int_operands(A, B, Bs, b_zero, b_perm, a_scale, b_scale2)
    smoothquant = a_scale is not None and b_scale2 is None
    a_scale = normalize_global_scale(a_scale, B.shape[0])
    b_scale2 = normalize_global_scale(b_scale2, B.shape[0])
    output_dtype = resolve_output_dtype(output_dtype, A, None)

    # per-row group scales make the raw gate|up output (act_fn=None) just the plain GEMM over the interleaved rows
    if gate and act_fn is None:
        gate = False

    K = A.shape[1]
    S = expert_ids.shape[0]
    num_experts, N, _ = B.shape

    if (
        a_scale is not None
        or a_pre_quant_scale is not None
        or (
            b_perm is not None
            and int_weight_only_matmul_batched.paths.choose(
                (N, K, num_experts, S.bit_length(), gate, str(A.dtype)), offered=("gather", "permute")
            )
            == "permute"
        )
    ):
        A = permute_routed_rows(
            A,
            b_perm,
            S,
            routed_source_rows(A, expert_ids),
            expert_ids=expert_ids,
            pre_quant_scale=a_pre_quant_scale,
            num_experts=num_experts,
            quant_scale=a_scale,
            quant_dtype=torch.int8 if smoothquant else FP8_DTYPE,
        )
        b_perm = None

    C = A.new_empty(S, N // 2 if gate else N, dtype=output_dtype)

    def grid(META):
        return (S, triton.cdiv(N, META["BLOCK_SIZE_N"]))

    pre_act = pre_activation_buffer(S, N // 2 if gate else N, C, save_pre_activation and gate and act_fn is not None)
    with device_context(A.device):
        bias_stride_e, bias_stride_n = bias_strides(bias)
        compile_time_only_triton_wrap(int_weight_only_matmul_batched_kernel)[grid](
            A,
            a_scale,
            B,
            batched_weight_descriptor(B),
            Bs,
            b_zero,
            b_scale2,
            b_perm,
            C,
            bias,
            pre_act,
            expert_ids,
            scatter_idx,
            S,
            N,
            K,
            A.stride(0),
            A.stride(1),
            global_scale_stride(a_scale),
            B.stride(0),
            B.stride(2),
            B.stride(1),
            Bs.stride(0),
            Bs.stride(1),
            Bs.stride(2),
            *(b_zero.stride() if b_zero is not None else (0, 0, 0)),
            global_scale_stride(b_scale2),
            b_perm.stride(0) if b_perm is not None else 0,
            C.stride(0),
            C.stride(1),
            bias_stride_e,
            bias_stride_n,
            *pre_activation_strides(pre_act),
            expert_ids.stride(0),
            routed_rows_per_row(A, expert_ids),
            num_experts,
            SCALE_GROUP_K=K // Bs.shape[2],
            INT_BITS=bits,
            PAIRED_GLU=gate,
            ACT_FN=act_fn,
            SWIGLU_ALPHA=swiglu_alpha,
            SWIGLU_LIMIT=swiglu_limit,
            SIMULATE_UNFUSED=simulate_unfused,
            INTERMEDIATE_DTYPE=tl_dtype(output_dtype),
            **pdl_launch_kwargs(),
        )

    return with_pre_activation([C], pre_act)


def matmul_batched(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor | None = None,
    Bs: torch.Tensor | None = None,
    *,
    expert_ids: torch.Tensor,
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
    scatter_idx: torch.Tensor | None = None,
    a_global_scale: torch.Tensor | None = None,
    b_global_scale: torch.Tensor | None = None,
    b_scale_exceptions: torch.Tensor | None = None,
    b_scale_exception_offsets: torch.Tensor | None = None,
    output_global_scale: torch.Tensor | None = None,
    b_zero: torch.Tensor | None = None,
    b_perm: torch.Tensor | None = None,
    a_pre_quant_scale: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Batched matmul dispatcher (W8A8 FP8, W4A8/W4A4 FP4, or full-precision). Routes one
    program per routed row (``expert_ids`` gives its expert).

    ``As`` marks ``A`` as already quantized (framework-precomputed scales, or a requantized
    intermediate handed to the down projection); a per-tensor scalar ``As`` is instead the static
    (calibrated) activation scale for block-scale FP8 weights — the op quantizes raw ``A`` against
    it; ``None`` = raw ``A``, quantized dynamically by the op in ``activation_format`` (``None`` =
    the weights' own format — fp8/E4M3 offline for bd/tensor, inline for MX; ``"bf16"`` = weight-only;
    ``"mxfp4"`` = packed E2M1 activations). ``Bs`` ``None`` = unquantized BF16/FP16 weights.
    ``quantize_output`` requantizes the output into ``activation_format`` — the return is then
    ``(C, Cs)``. ``gate``/``act_fn``/``swiglu_alpha``/``swiglu_limit`` fuse the gate|up GLU into the
    epilogue; ``act_fn=None`` with ``gate`` skips it, returning the raw interleaved gate|up
    output for a host-side activation.
    ``As``/``Bs`` are each a bare block-scale tensor; the two-level NVFP4
    second-level scales ride the separate ``a_global_scale``/``b_global_scale`` (fp32 per-tensor,
    weights per-expert ``(E,)``; from ``nvfp4_quantize_two_level``), and the op folds ``g_a · g_b``
    onto the accumulator. The activation global ``g_a`` is CALIBRATED (the checkpoint's
    ``input_scale``): ``a_global_scale=g_a`` with a raw ``A`` has the op quantize ``A / g_a`` per
    block, and rides a pre-quantized ``As`` the same way. Under an NVFP4 requant the
    fused requant normalizes the GLU intermediate by the PROVIDED ``output_global_scale`` (the next
    proj's calibrated ``input_scale``) before the block quant and returns ``[C, Cs]``; the down
    consumes it as ``As=Cs, a_global_scale=output_global_scale``. ``A`` holds either one row per routed row
    or one row per token (the gate_up reading the unexpanded activations with no copy): program ``s``
    reads row ``s // top_k``, ``top_k = len(expert_ids) // len(A)``, and writes row ``scatter_idx[s]``
    of ``C`` (None = row ``s``).

    Routes by what the weight tensors themselves say (there is no ``block_size``
    parameter — the quantization block is derived from the scale shape,
    ``weight_block_size``):
    - ``Bs`` None → ``full_precision_matmul_batched`` (plain dot, no scales anywhere).
    - MX weights — ``int8`` (packed E2M1) or ``float8_e4m3fn`` (E4M3) with UE8M0
      group-32 ``Bs`` → ``mx_dynamic_matmul_batched``.
    - one scale per expert (``Bs`` ``(E,)``/``(E, 1, 1)``) or per output row (``(E, N, 1)``) →
      ``w8a8_tensor_dynamic_fp8_matmul_batched``.
    - block scales (``Bs`` ``(E, N/bn, K/bk)``) → ``w8a8_block_dynamic_fp8_matmul_batched``.
    - uint32 integer weights → ``int_weight_only_matmul_batched`` (weight-only), ``b_zero`` their zero points
      (``None``: symmetric), ``b_perm`` ``(E, K)`` their act-order K orders (``None``: natural).
    - CSF-compressed NVFP4 weight scales (``prepare_nvfp4_csf_scales``): ``Bs`` is the fixed
      stream, ``b_scale_exceptions``/``b_scale_exception_offsets`` its exceptions and expert
      offsets; the op decodes them before the GEMM (only the routed experts when routing allows).

    ``activation_scale_ub`` caps the dynamic per-token amax for row-wise FP8;
    it requires raw activations and applies before conversion to E4M3.
    """
    save_pre_activation = needs_pre_activation(A, gate, act_fn)
    if b_scale_exceptions is not None:
        Bs = csf_weight_scales(
            Bs,
            b_scale_exceptions,
            b_scale_exception_offsets,
            routed_expert_start(expert_ids, B.shape[0]),
        )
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
    if B.dtype == FP8_DTYPE and Bs is not None and not is_mx(B, Bs) and activation_format == "bf16":
        assert As is None and not quantize_output, "weight-only takes raw activations without requantization"
        out = block_fp8_weight_only_matmul_batched(
            A,
            B,
            Bs,
            expert_ids,
            gate,
            act_fn,
            swiglu_alpha,
            swiglu_limit,
            simulate_unfused,
            output_dtype,
            scatter_idx,
            bias=bias,
            save_pre_activation=save_pre_activation,
        )
        return out[0]
    # a calibrated (static) scale on a raw A (see `tensor_wide_act_operands`): block-scale weights
    # have a dedicated static kernel, per-tensor ones read the same As on the tensor-wide arm
    static_act = (
        B.dtype not in INT_WEIGHT_DTYPES
        and not is_mx(B, Bs)
        and As is not None
        and As.ndim <= 1
        and As.numel() in (1, B.shape[0])
        and A.dtype != FP8_DTYPE
    )
    if static_act:
        assert Bs is not None, "a calibrated (static) activation scale needs FP8 weight scales"
    if static_act and weight_block_size(B, Bs) is not None:
        out = w8a8_block_static_fp8_matmul_batched(
            A,
            B,
            As,
            Bs,
            expert_ids,
            weight_block_size(B, Bs),
            gate,
            act_fn,
            swiglu_alpha,
            swiglu_limit,
            simulate_unfused,
            activation_format,
            quantize_output,
            output_dtype,
            scatter_idx,
            bias=bias,
            save_pre_activation=save_pre_activation,
        )
        return dispatcher_outputs(out, save_pre_activation)

    if Bs is None:
        assert As is None, "the full-precision path (Bs=None) takes no activation scales"
        out = full_precision_matmul_batched(
            A,
            B,
            expert_ids,
            gate,
            act_fn,
            swiglu_alpha,
            swiglu_limit,
            simulate_unfused,
            activation_format,
            quantize_output,
            output_dtype,
            scatter_idx,
            bias=bias,
            save_pre_activation=save_pre_activation,
        )
    elif B.dtype in INT_WEIGHT_DTYPES:  # packed integer weights
        out = int_weight_only_matmul_batched(
            A,
            B,
            Bs,
            expert_ids,
            gate,
            act_fn,
            swiglu_alpha,
            swiglu_limit,
            simulate_unfused,
            output_dtype,
            scatter_idx,
            b_zero=b_zero,
            bias=bias,
            b_perm=b_perm,
            a_pre_quant_scale=a_pre_quant_scale,
            a_scale=As,
            b_scale2=b_global_scale,
            save_pre_activation=save_pre_activation,
        )
    elif is_mx(B, Bs) and activation_format == "bf16":  # weight-only: raw bf16 acts, MX weight upcast in-MMA
        assert As is None and a_global_scale is None and not quantize_output, (
            "weight-only (activation_format='bf16') takes a raw activation, no As/global/requant"
        )
        assert output_global_scale is None, "weight-only has no requant epilogue for output_global_scale to normalize"
        out = mx_weight_only_matmul_batched(
            A,
            B,
            Bs,
            expert_ids,
            gate,
            act_fn,
            swiglu_alpha,
            swiglu_limit,
            simulate_unfused,
            output_dtype,
            scatter_idx,
            b_global_scale=b_global_scale,
            bias=bias,
            save_pre_activation=save_pre_activation,
        )
    elif is_mx(B, Bs):
        out = mx_dynamic_matmul_batched(
            A,
            B,
            As,
            Bs,
            expert_ids,
            gate,
            act_fn,
            swiglu_alpha,
            swiglu_limit,
            simulate_unfused,
            activation_format,
            quantize_output,
            output_dtype,
            scatter_idx,
            a_global_scale,
            b_global_scale,
            output_global_scale,
            bias=bias,
            a_pre_quant_scale=a_pre_quant_scale,
            save_pre_activation=save_pre_activation,
        )
    elif (block_size := weight_block_size(B, Bs)) is None:
        assert activation_format in (None, "fp8") and not quantize_output, (
            "tensor-wide supports neither packed activations nor a fused requant"
        )
        out = w8a8_tensor_dynamic_fp8_matmul_batched(
            A,
            B,
            As,
            Bs,
            expert_ids,
            gate,
            act_fn,
            swiglu_alpha,
            swiglu_limit,
            simulate_unfused,
            output_dtype,
            scatter_idx,
            bias=bias,
            activation_scale_ub=activation_scale_ub,
            save_pre_activation=save_pre_activation,
        )
    else:
        out = w8a8_block_dynamic_fp8_matmul_batched(
            A,
            B,
            As,
            Bs,
            expert_ids,
            block_size,
            gate,
            act_fn,
            swiglu_alpha,
            swiglu_limit,
            simulate_unfused,
            activation_format,
            quantize_output,
            output_dtype,
            scatter_idx,
            bias=bias,
            save_pre_activation=save_pre_activation,
        )
    return dispatcher_outputs(out, save_pre_activation)
