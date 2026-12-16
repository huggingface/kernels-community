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

"""Config pruners and tuning constants shared by several kernel families."""

import torch
import triton

from ..compat import (
    FP8_DTYPE,
    get_active_device_type,
    is_nvidia,
    is_sm10x,
    is_sm90,
    is_triton_greater_or_equal,
    sm_shared_memory_limit,
)
from ..mma import MMA_N_ATOM_WIDTH


# sm_10x caps a single scaled MMA (dot_scaled) at N=256; Triton miscompiles wider ones
# into a sticky illegal-address device trap. Plain-dot MMAs have NO such cap: a forced
# width-512 GATE sweep on the tensor grouped kernel (2026-07-14) ran bit-exact wherever
# it fit shared memory and failed only as benign launch-time smem overflows.
SM10X_SCALED_MMA_MAX_N = 256

# Storage dtypes of packed FP4 (two E2M1 values a byte).
FP4_STORAGE = (torch.int8, torch.uint8)

TMEM_COLUMNS = 512  # sm_10x tensor memory per CTA: 128 lanes x 512 fp32 columns

# Branch axes that RELOCATE the tile optimum (compute unit / operand orientation): the
# tuner's guaranteed max-tile anchors group by these (``path_anchor_axes`` — a declaration,
# so the tuner itself stays independent of configuration details). Scheduling axes
# (WARP_SPEC, PACKED_SCHEDULE, memory modes) share the tile basin shape and stay out —
# per-basin anchors over the full branch cross starved a 100-trial budget (see
# _basin_anchor_indices).
PATH_ANCHOR_AXES = ("COMPUTE_MODE", "SWAP_AB", "PIPELINE")


def config_dim(c, all_args, name):
    """A tile dimension for config ``c`` — from its tuned meta, else the launch args.
    No default: a pruner reasoning about a dimension the kernel doesn't have is a wiring
    bug, and a made-up value would silently mis-prune."""
    v = c.kwargs.get(name, all_args.get(name))
    if v is None:
        raise ValueError(f"pruner needs {name} (autotune config meta or launch arg); none found")
    return v


def config_filter(ok, when=None, on_empty=None):
    """Adapt a per-config predicate to Triton's early-config-prune callback.

    ``when`` gates the filter for the launch. An empty result preserves the input
    grid by default. Correctness and resource checks can raise via ``on_empty``.
    """

    def prune(configs, named_args, **kwargs):
        all_args = {**named_args, **kwargs}
        if when is not None and not when(all_args):
            return configs
        kept = [c for c in configs if ok(c, all_args)]
        if kept:
            return kept
        return configs if on_empty is None else on_empty(configs, all_args)

    return prune


def compose_pruners(*pruners):
    """Chain ``early_config_prune`` callbacks left to right (each sees the previous
    survivors)."""

    def prune(configs, named_args, **kwargs):
        for p in pruners:
            configs = p(configs, named_args, **kwargs)
        return configs

    return prune


def block_within_dim_pruner(dim_arg: str, block_key: str = "BLOCK_SIZE_K", when=None, masked_tail=None):
    """Require a dividing tile for a loop with unmasked tail reads or writes.

    The launch and config predicates exempt masked tails. A batched BN=256
    tile at N=128 corrupted 40/64 rows.
    """

    def ok(c, args):
        block = c.kwargs.get(block_key, 0)
        return block == 0 or args[dim_arg] % block == 0 or (masked_tail is not None and masked_tail(c))

    def raise_no_dividing_block(configs, args):
        min_block = min(c.kwargs.get(block_key, 0) for c in configs)
        raise ValueError(
            f"{dim_arg}={args[dim_arg]} is not a multiple of any {block_key} in the "
            f"autotune grid; the unmasked tile would run past the row. Pad the problem "
            f"along {dim_arg} (smallest grid tile: {min_block})."
        )

    return config_filter(ok, when=when, on_empty=raise_no_dividing_block)


def activation_dtype(args):
    """The activation dtype a kernel multiplies: ``A``'s, or the quantized form of a raw ``A`` it quantizes on load
    (``ACT_QUANT``)."""
    act_quant = args.get("ACT_QUANT")
    if act_quant is None:
        return args["A"].dtype
    return torch.int8 if act_quant == "int8" else FP8_DTYPE


def int_scale_group_tile_pruner(divides_k: bool = True):
    """``early_config_prune`` for the integer weight-only kernels' K tile: whole scale groups (each group's scale
    broadcasts over its columns of the dequantized tile) or a whole number of tiles per group (a group wider than the
    tile, per-channel included), and a tile that divides K wherever the K-loop has no tail (``divides_k``: the 2D and
    grouped kernels) or a group spans tiles (a slid-back tail tile would straddle two groups). The batched loop slides
    its last tile back in bounds otherwise. ``SCALE_MODE="acc"``
    (``int_weight_only_compute``) needs one group over the tile and a bf16/fp16 MMA without a second-level scale."""

    def ok(c, args):
        # The packed scalar decode helpers support bf16/fp16 and INT8; FP8 operands only against INT4 weights
        # (int4_e4m3_scalar, the table lookup), on NVIDIA.
        if (
            activation_dtype(args) == torch.float8_e4m3fn
            and c.kwargs.get("COMPUTE_MODE") == "scalar"
            and not (args.get("INT_BITS") == 4 and is_nvidia())
        ):
            return False
        # INT32 partials must stay integral through the final K sum; the split-K workspace is FP32.
        if activation_dtype(args) == torch.int8 and c.kwargs.get("SPLIT_K", 1) != 1:
            return False
        bk, group = c.kwargs["BLOCK_SIZE_K"], args["SCALE_GROUP_K"]
        if c.kwargs.get("SCALE_MODE", "tile") == "acc" and not (
            # the scale on the step's fp32 partial: one group over the tile, a float MMA, no second-level scale
            bk <= group
            and activation_dtype(args) in (torch.bfloat16, torch.float16)
            and c.kwargs.get("COMPUTE_MODE", "dot") == "dot"
            and args.get("BsGlobal") is None
        ):
            return False
        if group > bk:
            return group % bk == 0 and args["K"] % bk == 0
        return bk % group == 0 and (not divides_k or args["K"] % bk == 0)

    def raise_no_tile(configs, args):
        raise ValueError(
            f"no K tile fits K={args['K']} with scale group {args['SCALE_GROUP_K']}: every remaining config "
            f"would skip or straddle part of K"
        )

    # correctness vetoes raise when they empty the grid (the fallback would drop the K tail)
    return config_filter(ok, on_empty=raise_no_tile)


def block_fits_dim_pruner(dim_arg: str, block_key: str = "BLOCK_SIZE_K"):
    """Keep tiles no larger than the dimension for a loop that slides its tail tile."""

    def ok(c, args):
        block = c.kwargs.get(block_key, 0)
        return block == 0 or block <= args[dim_arg]

    def raise_no_fitting_block(configs, args):
        min_block = min(c.kwargs.get(block_key, 0) for c in configs)
        raise ValueError(
            f"{dim_arg}={args[dim_arg]} is smaller than every {block_key} in the autotune "
            f"grid (smallest: {min_block}); the sliding tail tile has nowhere to sit."
        )

    return config_filter(ok, on_empty=raise_no_fitting_block)


def require_moe_dims_aligned(N: int, K: int, block_n: int, block_k: int) -> None:
    """Routed MoE (grouped/batched) GEMMs tile expert dims by the quant block — N-tiles store
    column-unmasked and K loads unmasked — so ``N`` and ``K`` must each be a multiple of the block.
    Non-aligned dims are a dense capability: use ``matmul_2d`` (its single GEMM masks the N/K tail).
    Raised early with a clear message rather than letting a tile run past the row."""
    if N % block_n != 0 or K % block_k != 0:
        raise ValueError(
            f"routed MoE GEMM needs N ({N}) and K ({K}) each a multiple of the quant block "
            f"(block_n={block_n}, block_k={block_k}); non-aligned dims are supported only by the "
            f"dense matmul_2d op."
        )


def warp_spec_compile_guard_pruner():
    """``early_config_prune`` dropping ``warp_specialize`` configs that can never compile: WS needs
    ``num_warps % 4 == 0`` (its async producer/consumer partitions) and enough M work — the MMA's M
    operand, which ``SWAP_AB`` moves to ``BLOCK_SIZE_N`` (so BM=1 decode can WS when swapped), so
    ``(BN if swapped else BM) >= 64``. ``dot_scaled`` + WS + TMA + gate all compile and win here
    (measured 1995 TFLOPS on a clean context) — the earlier "dot_scaled/gate never WS-compiles"
    verdicts were a ``num_warps=2`` / trap-contaminated-GPU misdiagnosis. Non-WS configs all stay —
    WS is purely a perf axis. CUDA-only."""

    def ok(c, args):
        if not c.kwargs.get("WARP_SPEC"):
            return True
        # The tile-loop WS candidates require Triton 3.8's partitioning passes.
        if c.kwargs.get("PIPELINE", "k_loop") != "k_loop" and not is_triton_greater_or_equal("3.8"):
            return False
        # Triton 3.6 compiles warp-specialized 4- and 8-warp configs that return WRONG results (every
        # admitted config, B200: 59/120 MX grouped with swizzled scales, 323/1536 tensor-wide FP8 grouped,
        # 22/80 NVFP4 grouped, the 2D MX swizzled-scale gate|up), with no tile or memory-mode pattern
        # separating them from the correct ones; no 16-warp WS config was wrong, and all are correct on
        # 3.7.1 and 3.9. Speed is all the tuner measures, so a wrong one can win: no 4/8-warp WS below 3.7.
        if not is_triton_greater_or_equal("3.7") and c.num_warps in (4, 8):
            return False
        # WS needs num_warps a multiple of 4 (its async producer/consumer partitions) and enough M
        # work — the MMA's M operand, which SWAP_AB moves to BLOCK_SIZE_N (so BM=1 decode can still
        # WS when swapped). dot_scaled + WS + TMA DOES compile here (measured 1995 on a clean
        # context) — the old "dot_scaled never WS-compiles" was a num_warps=2 misdiagnosis on a
        # trap-contaminated GPU. Callers needing dot_scaled+WS off (block-dynamic swap arm) fence it.
        # Triton 3.9 drops the M-work law: WS at 4/8/16 warps with a 16- or 32-row MMA M side runs correct (forced
        # drops on GPT-OSS, Qwen3, GLM-5 BF16, FP8 weight-only and Mistral, 2026-11-24); 2-warp WS still fails.
        mma_m = "BLOCK_SIZE_N" if c.kwargs.get("SWAP_AB") else "BLOCK_SIZE_M"
        enough_m = is_triton_greater_or_equal("3.9") or config_dim(c, args, mma_m) >= 64
        return enough_m and c.num_warps % 4 == 0

    return config_filter(ok, when=lambda args: get_active_device_type() == "cuda")


def mx_config_pruner(k_arg: str, n_arg: str | None = None, block_within_k: bool = True):
    """Compose the MX GEMM's dimension, dtype, scaled-MMA, and tuning guards.

    Apply correctness checks before advisory performance filters. Weight-only
    kernels can omit the K divisibility check when their loads handle the tail.
    """

    def scaled_mma_available(args):
        # dot_scaled rows exist for this launch iff the grid's smallest BK (64)
        # divides the contraction dim with at least two trips; off the 64 grid no
        # row survives the shape gates, so the software arms are the only correct
        # ones and their poison fences lift.
        return args[k_arg] % 64 == 0 and args[k_arg] > 64

    def mma_trap_ok(c, args):
        # MISCOMPILE gates only — every rule here names a config that runs and returns
        # wrong results or traps the device; the composed filter raises when they empty.
        if c.kwargs.get("COMPUTE_MODE") != "dot_scaled":
            return True
        # Swapped dot_scaled below BK=128 is a Triton sm_10x lowering bug — a STICKY
        # misaligned-address device trap — on the UE8M0 (group-32) scale family. Probed
        # per-arm 2026-07-15 (fresh processes): batched W4A4 swap BK=64 traps at K=2880
        # AND K=2944 alike (K-alignment is NOT the variable), swap BK=128 runs clean and
        # correct, no-swap BK=64 is compute-sanitizer-clean, and the grouped kernel (no
        # swap axis) is clean at BK=64 in every memory mode. The E4M3 (NVFP4 group-16)
        # variant does NOT trap: 40 raw-grid sweep configs + 6 forced fresh-process runs
        # at K∈{256,2048,2944} all bit-correct (2026-08-05) — and swap BN=64 GATE is the
        # native M=128 staging for gate decode, so it stays admitted. All probing on
        # B200 — re-chart on H100 or the target device before trusting the fence there.
        if (
            c.kwargs.get("SWAP_AB")
            and config_dim(c, args, "BLOCK_SIZE_K") < 128
            and getattr(args.get("Bs"), "dtype", None) != torch.float8_e4m3fn
        ):
            return False
        # Triton <= 3.8.0 mis-lowers native dot_scaled with UE8M0 scales at BM=128 / BN=64 /
        # BK=64 / 8 warps: wrong results at any K (fixed upstream after 3.8.0; bit-exact on 3.9 in fresh
        # processes, 2026-11-24). Admitted wherever BK=128 cannot divide K.
        if (
            not is_triton_greater_or_equal("3.9")
            and not c.kwargs.get("SWAP_AB")
            and c.kwargs.get("BLOCK_SIZE_M", args.get("BLOCK_SIZE_M")) == 128
            and config_dim(c, args, "BLOCK_SIZE_K") == 64
            and config_dim(c, args, "BLOCK_SIZE_N") == 64
            and c.num_warps == 8
            and getattr(args.get("Bs"), "dtype", None) != torch.float8_e4m3fn
        ):
            return False
        # Single-trip dot_scaled (BK >= contraction dim) trips the sm_10x
        # accumulator-init miscompile (uninitialized TMEM alloc must be mutable).
        # Bites only small K (e.g. a K=512 gate_up with BK=512): silently wrong results
        # the tuner would happily time and pick (surfaced as a 35% MXFP4 fused-MoE error).
        # Fixed in Triton 3.9 (K=512 MXFP4 gate|up at BK=512, bit-exact in fresh processes, 2026-11-24).
        if config_dim(c, args, "BLOCK_SIZE_K") >= args[k_arg] and not is_triton_greater_or_equal("3.9"):
            return False
        # tcgen05 microscaled-fp4 MMA silently no-ops at the GATE stacked N=2*BN=64 shape (BN<64):
        # the IR emits a correct tc_gen5_mma_scaled (128x64 acc, 64x2 scale) but it never writes the
        # accumulator, which reads back its zero-init → EXACTLY-ZERO output. N-independent (probed
        # zero at both non-aligned N=320 and aligned N=512; BN=64 / stacked N=128 is correct
        # everywhere), so this is a LATENT poison config: any packed-fp4 gate|up whose tuner crowned
        # BN=32 (favoured at small N) would silently return zeros — larger shapes pass only because
        # BN>=64 wins. (BN=32 is recoverable only by emitting gate/up as two separate BN dots
        # instead of one stacked 2*BN dot; not worth it — a sub-64 gated tile rarely wins over BN=64.)
        # Fixed in Triton 3.9 (BN=32 W4A8 and W4A4 gate|up bit-exact in fresh processes, 2026-11-24).
        if (
            not is_triton_greater_or_equal("3.9")
            and args.get("GATE")
            and config_dim(c, args, "BLOCK_SIZE_N") < 64
            and getattr(args.get("B"), "dtype", None) == torch.uint8
        ):
            return False
        # A gate|up tile overhanging N (the 2D kernel's non-aligned N: N=320 at BN=128) returns a
        # wrong GLU / requant on every M, warp, stage, memory-mode and WS variant (all 157 such
        # admitted configs, W4A4 gate requant N=K=320, B200 2026-10-20); a BN dividing N is correct.
        # Scaled-activation kernels only: the weight-only kernels wrap the N tail and mask it in the
        # epilogue, and their overhanging gate tiles are bit-identical (GPT-OSS N=2880 at BN=128,
        # grouped, B200) and the fastest batch tiles there (gate|up T=64: 292 -> 274us).
        if args.get("GATE") and acts_are_scaled(args) and args["N"] % config_dim(c, args, "BLOCK_SIZE_N"):
            return False
        # no-swap width cap: Triton miscompiles a scaled MMA wider than 256 into a sticky
        # illegal-address device trap; the stacked 2*BN extent under GATE counts in full
        rows = weight_rows(args, config_dim(c, args, "BLOCK_SIZE_N"))
        return c.kwargs.get("SWAP_AB") or rows <= SM10X_SCALED_MMA_MAX_N

    def raise_all_mma_trapped(configs, args):
        raise ValueError(
            f"every autotune config hits an sm_10x scaled-MMA miscompile for "
            f"{k_arg}={args[k_arg]} (GATE={bool(args.get('GATE'))}); no correct config "
            f"exists in this grid — extend the grid (a no-swap BK strictly inside the "
            f"contraction dim) rather than lifting the fence: the pruned configs return "
            f"wrong results or trap the device."
        )

    def mma_poison_ok(c, args):
        # CORRECT-but-can't-win fences (advisory: emptying re-admits correct configs)
        if c.kwargs.get("COMPUTE_MODE") != "dot_scaled":
            return True
        # no-swap BK<128 rows are CORRECT but admitted only where BK=128 can't divide the
        # contraction dim (e.g. gpt-oss K=2880). "The BK>=128 basin owns the shape" is a
        # basin claim, not an A/B — the fence only trims trial-budget dilution, so lifting
        # it costs tune time, not results.
        if not c.kwargs.get("SWAP_AB") and config_dim(c, args, "BLOCK_SIZE_K") < 128 and args[k_arg] % 128 == 0:
            return False
        # swapped rows < 128 run the bf16-upcast fallback (the native microscaled MMA
        # gates on the M operand being exactly 128) — correct, never wins, TPE poison
        rows = weight_rows(args, config_dim(c, args, "BLOCK_SIZE_N"))
        return not c.kwargs.get("SWAP_AB") or rows >= 128

    def dot_arm_ok(c, args):
        # B200 MXFP8 grouped gate, S=4096: removing software dot from the 100-trial grid cut 297 to 95 us.
        return c.kwargs.get("COMPUTE_MODE") != "dot"

    def acts_are_scaled(args):
        # The dot-arm poison verdict holds only where dot_scaled can reach the NATIVE
        # microscaled MMA, which needs both operands microscaled — i.e. the kernel carries an
        # activation-scale operand. The weight-only (W4A16/W8A16) kernels have no ``As``: their
        # activations are raw bf16/fp16, so no native low-precision MMA exists, both arms upcast,
        # and their "dot" (weight upcast + plain tl.dot) genuinely competes. Keyed on the operand,
        # not A's dtype — the MX-dynamic inline-quant arm takes a raw bf16 A and still reaches the
        # native MMA.
        return "As" in args

    def nvfp4_native_ok(c, args):
        # mxf4nvf4 (E4M3 scales) has NO fallback below the native staging — the decompose
        # path materializes the scale through an integer-only DenseElementsAttr and
        # PassManager fails outright (charted BM {16,32,64} x BK {128,256}, 2026-07-15;
        # warps/operand law 2026-08-12). Triton 3.9 compiles some of these (the BM=16 grouped
        # NVFP4 down) and returns wrong output (0.95 relative error), so this is a correctness
        # fence, not just a compile guard. Native staging needs the M operand >= 128 AND
        # num_warps in {4, 8} below Triton 3.9 (2 and 16 both fail across every BN/BK/stages cell;
        # 3.9 stages them: 120/120 forced GLM-5 NVFP4 grouped drops bit-exact, 2026-11-24) AND
        # both operands microscaled — the weight-only kernels (no ``As``: raw bf16 acts,
        # in-register inline quant) never stage it, so their E4M3-scale dot_scaled fails
        # at every tile (their dot/scalar arms compete instead). dot_scaled-only
        # (dot/scalar decode E4M3 scales in software at any M);
        # the MMA's M operand is BLOCK_SIZE_M, or the weight rows when SWAP_AB puts the
        # token in N.
        if c.kwargs.get("COMPUTE_MODE") != "dot_scaled":
            return True
        if args.get("SCALE_GROUP_K") == 32:
            # Mixed tensor-FP8 / group-32 E4M3 FP4 is not the group-16 FP4xFP4 MMA.
            return False
        if get_active_device_type() == "xpu":
            # NVFP4 dot_scaled silently returns incorrect results at K=32 on XPU:
            # https://github.com/intel/intel-xpu-backend-for-triton/issues/8881
            # Remove this workaround once the supported Triton-XPU versions include the fix.
            return False
        if not acts_are_scaled(args):
            return False
        if not 4 <= c.num_warps <= 8 and not is_triton_greater_or_equal("3.9"):
            return False
        if c.kwargs.get("SWAP_AB"):
            return weight_rows(args, config_dim(c, args, "BLOCK_SIZE_N")) >= 128
        return config_dim(c, args, "BLOCK_SIZE_M") >= 128

    def dot_scaled_act_dtype_ok(c, args):
        # `tl.dot_scaled` takes a bf16/fp16 lhs. A weight-only launch hands it the RAW
        # activation, so an fp32 one cannot reach the arm at all: every dot_scaled config dies
        # in "Unexpected dtype for bf16. Got fp32" and the tuner books the whole arm as compile
        # FAILURES rather than as a declared fence (87 of them on one grouped launch). A model
        # running in fp32 reaches this through the transformers integration. The dot and scalar
        # arms upcast the weight and take any float lhs, so they serve the launch — drop rather
        # than raise. Not arch-gated: the lhs dtype is the op's contract, not an sm_10x quirk.
        if c.kwargs.get("COMPUTE_MODE") != "dot_scaled" or acts_are_scaled(args):
            return True
        return getattr(args.get("A"), "dtype", None) != torch.float32

    def scales_are_e4m3(args):
        return getattr(args.get("Bs"), "dtype", None) == torch.float8_e4m3fn

    stages = [block_within_dim_pruner(k_arg)] if block_within_k else []
    if n_arg is not None:
        # BN | N is needed only on the mx-dynamic AFFINE arm: its weight-scale gather has no
        # column wrap. The swizzled arm masks its N-tail (grouped/batched: %-wrapped value load
        # + N_COLS store mask; 2D: swizzle-offset wrap), and the weight-only kernels (no
        # SWIZZLED_SCALES axis) clamp their scale pointers in-bounds and mask the tail in the
        # epilogue (N_COLS), so both keep non-dividing BN.
        stages.append(
            block_within_dim_pruner(n_arg, "BLOCK_SIZE_N", when=lambda args: not args.get("SWIZZLED_SCALES", True))
        )
    # trap gates run FIRST (on the full grid, raising when empty); the poison fences after
    # them are advisory, so an emptying poison fence falls back to trap-clean survivors —
    # never to a miscompile (the old single mixed filter fell back to the untouched grid,
    # re-admitting the single-trip/width traps it existed to remove).
    return compose_pruners(
        *stages,
        config_filter(dot_scaled_act_dtype_ok),
        config_filter(nvfp4_native_ok, when=scales_are_e4m3),
        config_filter(mma_trap_ok, when=lambda args: is_sm10x(), on_empty=raise_all_mma_trapped),
        config_filter(
            dot_arm_ok,
            when=lambda args: is_sm10x()
            and scaled_mma_available(args)
            and not (scales_are_e4m3(args) and args.get("SCALE_GROUP_K") == 32)
            and acts_are_scaled(args),
        ),
        config_filter(mma_poison_ok, when=lambda args: is_sm10x()),
    )


def fp8_dot_warp_pruner():
    """SILENTLY-WRONG fence: the fp8 ``tl.dot`` paths lose accuracy above ``num_warps=2`` at both
    ends of the M-tile range, on sm_90. Two clauses, one phenomenon.

    (1) The single-token swapped GEVM. ``swap_pad_rhs`` pads the lone token to the ``MMA_N_ATOM``
        rhs and the epilogue takes column 0 after the K-loop (``acc_init``'s ``[BN, MMA_N_ATOM]``
        accumulator). Above 2 warps that column comes back wrong.

    (2) Large M tiles, ``BLOCK_SIZE_M >= 64``, in the grouped and 2D kernels.

    Measured on H100 (sm_90), triton 3.6 AND 3.8, by forcing every admitted config against the
    torch oracle and scoring error in bf16-ULP units (the floor — what perfect bf16 output
    storage costs — is 0.49 mean / 1.00 max; the torch reference itself sits exactly there)::

        BLOCK_SIZE_M 16 / 32, any num_warps   0.49 mean / 1.0 max ULP   bit-optimal
        BLOCK_SIZE_M 64 / 128, num_warps 8    0.58 mean / 52.1 max ULP  WRONG   (grouped)
        BLOCK_SIZE_M 64 / 128, num_warps >2   280 of 578 configs WRONG          (2D)
        SWAP_AB + BLOCK_SIZE_M=1, num_warps >2                         WRONG   (batched)

    The tuner benches by SPEED, so these get crowned silently: block-static crowned a wrong one
    outright, while block-dynamic / tensor-dynamic (batched) and the grouped kernel carried
    30-90 wrong configs each behind a GREEN test, because the winner happened to be correct.

    In the grouped kernel ``BLOCK_SIZE_M >= 64`` is admitted only at ``num_warps=8``, so those two
    axes are confounded there and the data cannot separate them; the 2D kernel does separate them
    (BM=64 at num_warps=2 is clean), which is why the rule is written on num_warps.

    Scoped by a POSITIVE ``is_sm90()`` test, not by ``not is_sm10x()``: the latter is also true on
    XPU, ROCm and driverless build boxes, which do not run the NVIDIA codegen this was probed
    against, and restricting them on sm_90 evidence would be a guess. sm_10x is likewise untouched
    — it is where this repo's tuning and validation were done and its tcgen05 MMA lowers these
    paths differently. Other CUDA arches (sm_89, sm_120) are unmeasured and so unfenced; each
    needs its own probe. The sm_90 cost is real — the grouped kernel is the prefill path, where
    the large-M tiles are the throughput — and is accepted: the alternative is a crowned config
    that returns wrong results."""

    def ok(c, args):
        bm = c.kwargs.get("BLOCK_SIZE_M", 1)
        if c.num_warps <= 2:
            return True
        if bm >= 64:  # (2) large-M tile
            return False
        # (1) swapped single-token GEVM; native-M tiles need no pad/column-extract
        return not (c.kwargs.get("SWAP_AB") and bm < MMA_N_ATOM_WIDTH)

    def raise_all_wrong(configs, args):
        raise ValueError(
            "every autotune config is an fp8 tl.dot at num_warps>2 with a BLOCK_SIZE_M that "
            "returns WRONG results off sm_10x; no correct config exists in this grid — extend it "
            "with a num_warps=2 or a 16/32-row M tile rather than lifting the fence."
        )

    return config_filter(ok, when=lambda args: is_sm90(), on_empty=raise_all_wrong)


# Pointer/pointer warp counts that trap on the WEIGHT-ONLY kernel under Triton < 3.8. Charted
# 2026-08-26 and REPRODUCED on 3.7.1 by the 2026-09-17 two-version sweep, so these rows are real
# measurements of that compiler, not the mis-chart the descriptor rows turned out to be. Triton
# 3.8 fixes every one of them, which is why `warp_spec_memory_mode_pruner` only consults the
# table below that version.
_WEIGHT_ONLY_POINTER_TRAPS = {
    ("dot", "pointer"): {16},
    ("dot_scaled", "pointer"): {4, 8, 16},
}


def _ws_w8_prefill_tile(c, args) -> bool:
    """The weight-only ``dot`` prefill K loop at w8: 128x128 (BN x BK) host-descriptor tiles, stages 2/3, inline
    schedule, ungathered A; not the swapped down loop of MXFP8 (or of MXFP4 below Triton 3.9, GPT-OSS T=64 s2/s3)."""
    a, b = c.kwargs.get("A_MEMORY_MODE"), c.kwargs.get("B_MEMORY_MODE")
    return (
        c.kwargs.get("COMPUTE_MODE") == "dot"
        and a == b == "host_descriptor"
        and args.get("GatherIdx") is None
        and not c.kwargs.get("PACKED_SCHEDULE")
        and c.kwargs.get("PIPELINE", "k_loop") == "k_loop"
        and not (
            c.kwargs.get("SWAP_AB")
            and not args.get("GATE", False)
            and (
                args.get("WEIGHT_VALUES_PER_BYTE") == 1
                or "WEIGHT_VALUES_PER_BYTE" in args
                and not is_triton_greater_or_equal("3.9")
            )
        )
        and config_dim(c, args, "BLOCK_SIZE_N") == 128
        and config_dim(c, args, "BLOCK_SIZE_K") == 128
        and c.num_stages in (2, 3)
    )


def _ws_w8_pipeline_tile(c, args) -> bool:
    """The weight-only swapped output-tile pipelines at w8, stage 2, host descriptors, ungathered A: the
    BN=64 BK=256 gate tile, the INT packed flattened BN=128 BK=256 down tile, and the MX BN=128 BK=128 down tile (its
    gate|up tile fails to lower)."""
    a, b = c.kwargs.get("A_MEMORY_MODE"), c.kwargs.get("B_MEMORY_MODE")
    return (
        c.kwargs.get("PIPELINE") in ("tile_loop", "flattened")
        and c.kwargs.get("SWAP_AB")
        and a == b == "host_descriptor"
        and args.get("GatherIdx") is None
        and c.num_stages == 2
        and (
            config_dim(c, args, "BLOCK_SIZE_K") == 256
            and (
                args.get("GATE", False)
                and config_dim(c, args, "BLOCK_SIZE_N") == 64
                or (
                    args.get("INT_BITS") in (2, 4, 8)
                    and not args.get("GATE", False)
                    and config_dim(c, args, "BLOCK_SIZE_N") == 128
                    and c.kwargs.get("PACKED_SCHEDULE")
                    and c.kwargs.get("PIPELINE") == "flattened"
                )
            )
            or (
                "WEIGHT_VALUES_PER_BYTE" in args
                and not args.get("GATE", False)
                and config_dim(c, args, "BLOCK_SIZE_N") == 128
                and config_dim(c, args, "BLOCK_SIZE_K") == 128
            )
        )
    )


def _ws_w8_fp8_tile(c, args) -> bool:
    """An FP8-activation ``dot`` loop at w8 with host descriptors, pipelined across output tiles or with an ungathered
    A (Mistral-4 tensor-wide grouped gate|up tile_loop w8 s4 runs; DeepSeek-V3 block-dynamic gate|up T=8192 K loop
    5.7 -> 5.3 ms, bit-identical). A descriptor gather in the K loop fails every cell."""
    a, b = c.kwargs.get("A_MEMORY_MODE"), c.kwargs.get("B_MEMORY_MODE")
    return (
        getattr(args.get("A"), "dtype", None) == FP8_DTYPE
        and (c.kwargs.get("PIPELINE", "k_loop") != "k_loop" or args.get("GatherIdx") is None)
        and a == b == "host_descriptor"
    )


def warp_spec_memory_mode_pruner(weight_only: bool = False, gather_only: bool = False):
    """Filter warp-specialized memory modes that fail during lowering on sm_10x.

    B200 on Triton 3.8.0 recovered 80 pointer/pointer cases and regressed 96
    descriptor or mixed cases compared with 3.7.1. BM=128 admits one warpgroup
    with descriptors, plus the measured two-warpgroup exceptions.
    """

    def ok(c, args):
        k = c.kwargs
        if not k.get("WARP_SPEC"):
            return True
        a, b = k.get("A_MEMORY_MODE"), k.get("B_MEMORY_MODE")
        if gather_only and (args.get("GatherIdx") is None or k.get("A_MEMORY_MODE", "pointer") == "pointer"):
            return True
        # On B200 all nine weight-only warp-specialized BN=32 cases failed to lower.
        if weight_only and config_dim(c, args, "BLOCK_SIZE_N") == 32:
            return False

        descriptor = a != "pointer" or b != "pointer"
        if not is_triton_greater_or_equal("3.8"):
            traps = _WEIGHT_ONLY_POINTER_TRAPS.get((k.get("COMPUTE_MODE"), a), ()) if weight_only else ()
            return descriptor or c.num_warps not in traps
        if not descriptor:
            return True
        if config_dim(c, args, "BLOCK_SIZE_M") != 128 or c.num_warps not in (4, 8):
            return False
        if c.num_warps == 4:
            return True
        if weight_only:
            return _ws_w8_prefill_tile(c, args) or _ws_w8_pipeline_tile(c, args)
        return _ws_w8_fp8_tile(c, args)

    return config_filter(ok, when=lambda args: is_sm10x())


def swizzled_out_bm_pruner():
    """``early_config_prune`` pinning the SWIZZLE_32_4_4 requant OUTPUT arm (``SWIZZLED_OUT``) to
    ``BLOCK_SIZE_M == BLOCK_SIZE_N == 128`` — the output-side twin of
    ``swizzled_scales_bm_pruner``.

    ``_epilogue_requant_mx`` writes the group scales straight into the down proj's swizzled
    layout as ``q_s.reshape(1, 4, 32, REP_K_CS, 4)`` with ``REP_K_CS = (BN // group) // 4``.
    ``q_s`` is ``[BM, BN // group]``, so the reshape balances only at ``BM == 128``
    (``BM * (BN//group) == 128 * (BN//group)``); every other BM raises "reshape() cannot change
    total number of elements". BN is pinned with it because the descriptor's block shape is the
    tuned ``REP_K_CS``. The code comment there already said "BM/BN pinned 128" — this makes the
    config space agree, instead of handing the tuner configs that cannot compile.

    Measured 2026-08-26 on the gated fp4-requant cells: 288 dead compiles per tune, i.e. every
    non-128 config of the swizzled-out key (``SWIZZLED_OUT`` is in the tune key, so the key is
    entirely swizzled). Un-swizzled requant keeps every BM/BN — it stores Cs row-major."""

    def ok(c, args):
        # a swapped token tile (grouped MX) scatters its scales by row instead of the 128-row block store: only BN
        # is pinned
        return (c.kwargs.get("SWAP_AB") or config_dim(c, args, "BLOCK_SIZE_M") == 128) and config_dim(
            c, args, "BLOCK_SIZE_N"
        ) == 128

    return config_filter(ok, when=lambda args: args.get("SWIZZLED_OUT"))


def swizzled_scale_config_pruner(allow_gate_subblock=False):
    """Drop pre-swizzled-scale configs the SWIZZLE_32_4_4 descriptor load can't serve, gated on
    ``SWIZZLED_SCALES`` (the un-swizzled arm loads scales per group and takes any tile):

    - ``BLOCK_SIZE_K < 4 * SCALE_GROUP_K``: the un-swizzle reads whole 4-group K bands
      (``REP_K = (BK // SCALE_GROUP_K) // 4``), so a smaller BK collapses ``REP_K`` to 0 and the
      reshape traps — 128 for group-32 (MX), 64 for group-16 (NVFP4). BK must also tile whole
      bands (``BK % (4 * group) == 0``).
    - ``BLOCK_SIZE_N > 128`` not a whole-block multiple: the descriptor arm bulk-loads
      ``BN // 128`` swizzled blocks (each kernel's pre_hook sizes the box per config), a sub-128 BN
      reads a scalar slice of one block; a BN between is neither, and a multi-block BN whose
      last tile passes the 128-padded N extent zero-fills (see the fit bound below). BN=256 is
      a legal two-block load where it fits (the GATE tile has always read one) and wins at
      prefill — grouped down 665 -> 576us, dense 2D 703 -> 552us at M=49152, bit-identical; the
      scaled-MMA width cap is ``mx_config_pruner``'s.
    - under ``GATE``, ``BLOCK_SIZE_N != 128``: the gate|up scale is interleaved as whole 128-row
      block pairs [g0,u0,g1,u1,...], read as one 2*BN tile; a sub-128 BN can't index a block pair
      off the descriptor. ``allow_gate_subblock`` (batched decode) admits BN in (32, 64): its
      scale leaf pointer-GATHERs the sub-128 gate|up tile out of the interleaved buffer, which is
      the raw path's BN=32 gate|up tile without un-swizzling (the whole swizzled-vs-raw decode
      gap). Packed fp4 is admitted too: the historical sub-tile fp4->bf16 lowering trap
      (``xVals.size() % 4``) no longer reproduces — mxfp4 AND nvfp4 forced at BN∈{32,64},
      BK=128, scalar, K=2048 all run bit-correct (2026-08-05); a resurfacing trap is a loud
      compile failure (forgiven inf), never silent."""

    def ok(c, args):
        band = 4 * args["SCALE_GROUP_K"]  # one whole swizzled K band (4 scale groups)
        if config_dim(c, args, "BLOCK_SIZE_K") % band != 0:
            return False
        bn = config_dim(c, args, "BLOCK_SIZE_N")
        # A sub-128 BN gathers its scale slice with async copies; under WARP_SPEC, a slice of under one byte per
        # thread trips Triton's 4/8/16-byte cp.async assert (MXFP8 2D BN=32 BK=128 at 8 warps; 4 warps or BK=256 fit).
        scale_cols = config_dim(c, args, "BLOCK_SIZE_K") // args["SCALE_GROUP_K"]
        if c.kwargs.get("WARP_SPEC") and bn < 128 and bn * scale_cols < 32 * c.num_warps:
            return False
        if args.get("GATE"):
            return bn == 128 or (allow_gate_subblock and bn in (32, 64))
        if bn > 128:
            # BN=256 pipelines OOM smem at num_stages >= 5 (253 KB at s5, 304 KB at s6 for the
            # fp8 x fp4 and fp8 x fp8 dot_scaled tiles, BK=128; s4 fits) — below smem_pruner's
            # keep-side bound, so without this the TPE burns whole 200-trial budgets on dead
            # compiles (observed 2026-08-29).
            if c.num_stages >= 5:
                return False
            # A multi-block tile must FIT the swizzled grid: the bulk load reads BN // 128 whole
            # blocks with no row mask, and the grid is padded to 128 rows — a tile whose blocks
            # pass the padded extent TMA-zero-fills the scales: silent garbage, never a trap
            # (mxfp4_swizzled N=128 forced at BN=256 fails parity on triton 3.7.1 and 3.8 alike;
            # the BN=256 prefill wins were measured at N % 256 == 0 shapes).
            n = args.get("N")
            if n is not None and triton.cdiv(n, bn) * bn > triton.cdiv(n, 128) * 128:
                return False
        return bn <= 128 or bn % 128 == 0

    def raise_no_swizzled_tile(configs, args):
        raise ValueError(
            "no autotune config can serve pre-swizzled scales for this launch (the "
            "SWIZZLE_32_4_4 read needs BLOCK_SIZE_K % 128 == 0 and a <=128-row or 128-multiple N "
            f"tile; N={args.get('N')}, K={args.get('K')}, GATE={bool(args.get('GATE'))}) — say "
            "which dim is short rather than guessing: pass affine (row-major) scales for it."
        )

    return config_filter(ok, when=lambda args: args.get("SWIZZLED_SCALES"), on_empty=raise_no_swizzled_tile)


def descriptor_support_pruner():
    """Fence descriptor strides and gather support. Triton splits logical tiles into
    legal physical TMA boxes; the logical tile may exceed 256 elements per dimension.
    Pointer configs pass untouched."""

    def ok(c, args):
        if c.kwargs.get("B_MEMORY_MODE", "pointer") != "pointer":
            # A TMA descriptor needs a unit-stride innermost dim; a transposed operand
            # (column-major view, as a backward pass hands in) has none, so only the
            # pointer arm can serve it. The kernel itself is stride-general.
            b = args.get("B")
            if b is not None and getattr(b, "ndim", 0) == 2 and b.stride(-1) != 1:
                return False
            if "BDescriptor" in args and args["BDescriptor"] is None:
                return False
        if c.kwargs.get("A_MEMORY_MODE", "pointer") != "pointer":
            # an A layout no descriptor can back (see `maybe_descriptor`) leaves the pointer arm
            if "ADescriptor" in args and args["ADescriptor"] is None:
                return False
            # descriptor A, both arms tuner-routed per the tokens-per-expert key:
            # contiguous boxes (no gather) win at dense routing (-7.1/-7.4%) and lose at
            # skew; tma gather4 (gathered rows, 1-row box, sm_100 only) is MONOTONIC in
            # tokens/expert — 2x loss at 32/expert, parity at 1024, -5.3/-4.7% at 4096
            # (32k tokens, 2026-07-16). Only the arch is fenced.
            if args.get("GatherIdx") is not None:
                if not is_sm10x():
                    return False
                a = args["A"]
                # B200, Triton 3.8/3.9: descriptor_gather rejects rows below 32 physical bytes.
                cols = config_dim(c, args, "BLOCK_SIZE_K") // (2 if a.dtype == torch.uint8 else 1)
                if cols * a.element_size() < 32:
                    return False
                if (
                    a.dtype == torch.uint8 and args["B"].dtype == FP8_DTYPE
                    and c.kwargs.get("COMPUTE_MODE") == "dot_scaled"
                ):
                    mma_rows = (
                        weight_rows(args, config_dim(c, args, "BLOCK_SIZE_N")) if c.kwargs.get("SWAP_AB")
                        else config_dim(c, args, "BLOCK_SIZE_M")
                    )
                    # B200, Triton 3.8/3.9: async_tma_gather rejects the native mixed MMA's FP4-padded tile.
                    return mma_rows < 128 or not tcgen05_dot(mma_rows, c.num_warps)
        return True

    def no_compatible_descriptor(configs, args):
        raise ValueError("no GEMM config supports the operand descriptor strides and gather layout")

    return config_filter(ok, on_empty=no_compatible_descriptor)


def gate_stacked_tmem_trap_pruner():
    """Miscompile gate: drop GATE configs at exactly ``BLOCK_SIZE_N == 256, BLOCK_SIZE_M == 64``
    — the stacked gate|up accumulator (``2*BN = 512`` columns) exceeds sm_100 tensor memory, and
    at BM=64 Triton's resource checker misses the overflow, so the config runs and TRAPS the
    device (sticky CUDA 716 "misaligned address"; one such trial poisons the whole tune and
    every launch after it). Probed per-arm in fresh processes (2026-08-10, B200, weight-only
    grouped, K=2880 and K=2048 alike — N-divisibility is NOT the variable): BM=64 traps in every
    memory mode, WS on and off, BK 64 and 128; BM=128 fails CLEANLY (OutOfResources: tensor
    memory 544 > 512) and self-prunes; BM=32 and BN<=128 run correct. The checker gap is the
    only reason this needs a fence at all — drop precisely the probed trap point and let every
    neighbor keep self-reporting.

    ON sm_90 the whole ``2*BN = 512`` stacked tile goes, not just the BM=64 point. The
    self-pruning above is a TENSOR-MEMORY overflow, and sm_90 has no tensor memory to overflow:
    nothing raises OutOfResources, so the config runs and returns garbage instead. Measured on
    H100, triton 3.8, nvfp4 gate|silu with fused requant through the 2D kernel — sampling the
    admitted grid, ``BLOCK_SIZE_N`` splits cleanly::

        BN 32 / 64 / 128   60 correct, 0 wrong
        BN 256             0 correct, 9 wrong   (BM=128; the crowned config varies per tune,
                                                 so the scenario test passes or fails by luck)

    The mechanism is the stacked accumulator width, which is format-independent, so this fences
    every GATE config at BN=256 rather than only the nvfp4 cell that exposed it. The BM=64 trap
    point stays fenced on every arch (it was probed on B200); the wider sm_90 clause is scoped by
    a positive arch test so XPU/ROCm, which never ran this codegen, keep their full grid."""

    def ok(c, args):
        if not args.get("GATE") or config_dim(c, args, "BLOCK_SIZE_N") != 256:
            return True
        if config_dim(c, args, "BLOCK_SIZE_M") == 64 and not is_triton_greater_or_equal("3.9"):
            # the probed sm_100 trap point — fenced on every arch below Triton 3.9, which runs it correct (GPT-OSS
            # K=2880, GLM-5 BF16, Qwen3 INT4, FP8 weight-only: 204/204 forced drops correct, no trap, 2026-11-24)
            return False
        return not is_sm90()  # sm_90 has no tensor memory, so nothing self-reports the overflow

    def raise_all_trap(configs, args):
        raise ValueError(
            "every config in the grid is the (GATE, BN=256, BM=64) tensor-memory trap point; "
            "falling back would run configs that trap the device (sticky CUDA 716)"
        )

    return config_filter(ok, on_empty=raise_all_trap)


def smem_pruner(
    k_dim="BLOCK_SIZE_K",
    full_stages: bool = False,
    pointer_ws_extra_stage: bool = False,
    ws_full_stages: bool = False,
    raw_a_staged: bool = False,
):
    """Filter GEMMs using the legacy CUDA operand-buffer estimate.

    Use kernel-specific formulas through ``exact_memory_pruner`` for byte-level
    accounting. The estimate also covers candidates without a verified formula.
    """

    def ok(c, args):
        a, b = args["A"], args["B"]
        bk = config_dim(c, args, k_dim)
        unquantized = a.element_size() >= 2 and b.element_size() >= 2
        # an output-tile pipeline keeps every stage live (no K-loop pipeliner clamp): 2D block-FP8
        # BM64xBN256 s6 needs 254084 B and BM128xBN256 s5 262276 B, both above that full-stage floor
        pipelined = c.kwargs.get("PIPELINE", "k_loop") != "k_loop"
        all_live = full_stages or pipelined or (ws_full_stages and c.kwargs.get("WARP_SPEC"))
        # Triton 3.9's K-loop pipeliner holds num_stages - 1 sets of two-byte operands too (GLM-5 BF16 grouped
        # T=8192: all 18 of 120 forced drops that fit have (s-1) sets <= 227 KB; all 91 with (s-1) sets over it fail
        # OutOfResources, 2026-11-24). Older Triton buffers all num_stages.
        full_unquantized = unquantized and not is_triton_greater_or_equal("3.9")
        stages = c.num_stages if full_unquantized or all_live else c.num_stages - 1
        if (
            pointer_ws_extra_stage
            and c.kwargs.get("WARP_SPEC")
            and (c.kwargs.get("A_MEMORY_MODE", "pointer") == c.kwargs.get("B_MEMORY_MODE", "pointer") == "pointer")
        ):
            stages += 1
        packed = 2 if b.dtype == torch.uint8 else 1
        bm = config_dim(c, args, "BLOCK_SIZE_M")
        rows = weight_rows(args, config_dim(c, args, "BLOCK_SIZE_N"))
        if unquantized:
            # sampled minima of the fixed allocations beside the operand buffers
            # (the barrier terms vary by tens of bytes with warps; minima only ever
            # err toward keeping a config)
            fixed = (
                16
                + (28 if c.kwargs.get("WARP_SPEC") else 0)
                + (32 if c.kwargs.get("B_MEMORY_MODE", "pointer") != "pointer" else 0)
            )
            # an integer weight is uint32 words of 32 // bits K values: bits / 8 bytes per K per row
            b_bytes_per_k = 4 * b.shape[-1] / args["K"] if b.dtype == torch.uint32 else b.element_size()
            need = fixed + stages * bk * (a.element_size() * bm + b_bytes_per_k * rows)
        elif c.kwargs.get("COMPUTE_MODE") == "dot_scaled":
            # KEEP-SIDE bound = HALF of one buffer set: operands stored PACKED (fp4 = 2
            # values/byte) plus both group scale tiles (BK/group cols; group 32 UE8M0, 16
            # E4M3). Requested-stages models over-estimate — the pipeliner CLAMPS stages
            # (an s3 request can compile with an s2 footprint) and the 2D nvfp4 arm can
            # compile half a set — so any tighter bound drops configs the compiler would
            # have rescued. Proven est<=actual on 1,099 metadata.shared samples across the
            # family (see OPTIMIZATION_LOG: smem-keep-side-refit).
            group = 16 if getattr(args.get("Bs"), "dtype", None) == torch.float8_e4m3fn else 32
            # A's smem bytes follow its LAUNCH dtype: packed E2M1 (int8/uint8) = 2 values/byte,
            # E4M3 = 1 B/value, raw bf16/fp16 (weight-only) = element_size B/value
            a_dtype = a.dtype
            if a_dtype in FP4_STORAGE:
                a_bytes = (bk // 2) * bm
            else:
                a_bytes = bk * bm * a.element_size()
            # HALF a set: the sampled lower envelope. The 2D kernel's nvfp4 arm can compile an
            # s2 request into half a buffer set (sub-tile pipelining: BN=64/128/256 x BK=512
            # all landed at set/2 + <=8 B), so the full set is not a lower bound; the half set
            # is, over all 1099 samples (largest remaining margin 68 B on a 4 KB decode tile,
            # covered by the halving). A config whose HALF set exceeds the limit cannot compile
            # in any observed form — everything else is kept and self-reports as a benign inf.
            b_bytes = (bk // packed) * rows
            need = (a_bytes + b_bytes + (bk // group) * bm + (bk // group) * rows) // 2
        else:
            # Other dot/scalar pipelines retain their raw-operand lower bound (A at its launch width
            # with ``raw_a_staged``).
            a_width = a.element_size() if raw_a_staged and not c.kwargs.get("WARP_SPEC") else 1
            need = stages * (bk * bm * a_width + (bk // packed) * rows)
        return need <= sm_shared_memory_limit()

    return config_filter(ok, when=lambda args: get_active_device_type() == "cuda")


# ── shared and tensor memory models for sm_10x ──────────────────────────────
# The formulas follow each kernel's TTGIR operand rings, barriers and layout conversions. The allocator can reuse
# storage between conversions and stages with disjoint lifetimes. The tests compare modeled sizes with the compiler
# after shared-memory allocation.


def tcgen05_dot(m_rows: int, num_warps: int) -> bool:
    """Whether Triton lowers a dot with ``m_rows`` rows on its MMA M side to tcgen05 (an asynchronous MMA with a
    tensor-memory accumulator): M >= 64 in one or two warpgroups. Every other shape is a synchronous ``mma.sync``."""
    return is_sm10x() and m_rows >= 64 and num_warps in (4, 8)


def exact_memory_pruner(smem, tmem=None, fallback=None):
    """Filter by allocation bytes and optional tensor-memory columns.

    A model returns None when it does not cover a candidate.
    """

    def prune(configs, named_args, **kwargs):
        args = {**named_args, **kwargs}
        if not is_nvidia():
            return configs if fallback is None else fallback(configs, named_args, **kwargs)
        limit = sm_shared_memory_limit()
        sizes = [(c, smem(c, args)) for c in configs]
        compatibility = None
        if fallback is not None and any(size is None for _, size in sizes):
            compatibility = {id(c) for c in fallback(configs, named_args, **kwargs)}
        kept = [
            c for c, size in sizes
            if (size <= limit if size is not None else compatibility is None or id(c) in compatibility)
        ]
        if tmem is not None:
            kept = [c for c in kept if tmem(c, args) <= TMEM_COLUMNS]
        if not kept:
            raise ValueError("no GEMM config fits shared and tensor memory")
        return kept

    return prune


def k_bytes(t, bk: int) -> int:
    """Bytes one row of a ``bk``-wide K tile of ``t`` takes in shared memory: packed FP4 (int8/uint8 storage) holds
    two values per byte, everything else its element size."""
    return bk // 2 if t.dtype in FP4_STORAGE else bk * t.element_size()


def token_row_stages(row_bytes: int, num_warps: int, stages: int) -> int:
    """The contiguous token row can be copied asynchronously at four bytes per thread."""
    return stages - 1 if row_bytes >= 4 * 32 * num_warps else 0


def weight_rows(args, bn: int) -> int:
    """Weight rows one tile reads: ``bn``, or the stacked gate|up ``2 * bn`` under GATE."""
    return (2 if args.get("GATE") else 1) * bn


def epilogue_store_scratch(c, args):
    """Quarter-tile layout exchange for the persistent output store."""
    bm = config_dim(c, args, "BLOCK_SIZE_M")
    bn = config_dim(c, args, "BLOCK_SIZE_N")
    out = args["C"]
    cols = weight_rows(args, bn) if args.get("PreAct") is not None else bn * out.shape[-1] // args["N"]
    return bm * cols * out.element_size() // 4


def vectorizable_rows(tensor, alignment=16):
    return (
        tensor.stride(-1) == 1 and tensor.data_ptr() % 16 == 0
        and all(stride > 0 and stride * tensor.element_size() % alignment == 0 for stride in tensor.stride()[:-1])
    )


def tma_operands(c) -> tuple[bool, bool]:
    """Whether A and B arrive by TMA (any non-pointer memory mode)."""
    k = c.kwargs
    return k.get("A_MEMORY_MODE", "pointer") != "pointer", k.get("B_MEMORY_MODE", "pointer") != "pointer"


def mbarrier_bytes(a_sets: int, tma_a: bool, b_sets: int, tma_b: bool, tc: bool) -> int:
    """mbarriers: one (8 B) per buffered set of each TMA operand, and a tcgen05 MMA's pair."""
    return 8 * (a_sets * tma_a + b_sets * tma_b) + (16 if tc else 0)


def shared_memory_end(size, buffers, *, alignment=16):
    """End of consecutive, simultaneously live buffers with the same alignment."""
    for buffer in buffers:
        size = triton.cdiv(size, alignment) * alignment + buffer
    return size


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


def warp_shared_memory_end(size, state, barriers):
    """Place the word-aligned warp IDs and 16-byte-aligned barrier arrays."""
    buffers = [(width, 16) for width in barriers]
    buffers.append((state, 4))
    for width, alignment in sorted(buffers, key=lambda buffer: -buffer[0]):
        size = triton.cdiv(size, alignment) * alignment + width
    return size


def warp_mma_descriptor_smem(stages, operands, subtiles=1):
    """Independent ready and empty queues for the two descriptor operands."""
    captures = 132 + 104 * (subtiles - 1)
    barriers = (8 * stages,) * (4 * subtiles)
    return shared_memory_end(stages * operands + captures, barriers) + 4


def sliced_mma_reduction_smem(m, n, slices, warps):
    """Shared layout exchange for the FP32 partials across reduction warps."""
    per_warp = 512 if is_triton_greater_or_equal("3.9") else 256
    return min(4 * m * n * slices, per_warp * warps)


def persistent_store_smem(loop_bytes, store_bytes, transfer_barriers):
    """Shared bytes for a persistent warp-MMA epilogue with four worker warps."""
    # Triton 3.9 keeps the descriptor queues' ready and empty barriers live at the store.
    if is_triton_greater_or_equal("3.9"):
        return shared_memory_end(max(loop_bytes, store_bytes), transfer_barriers) + 4
    return max(shared_memory_end(loop_bytes, transfer_barriers), store_bytes) + 4


def swizzled_scale_tma(rows, groups):
    """The descriptor holds complete 128-row blocks and four-group bands."""
    return rows % 128 == 0 and groups >= 4 and groups % 4 == 0


def affine_scales_stream(scales, rows: int, k_bytes: int, warps: int) -> bool:
    """Whether a row-major (affine) scale tile of ``rows x k_bytes`` is pipelined with its operand: the loads are
    asynchronous copies only when the row stride is specialized divisible by 16 and each thread moves >= 4 bytes."""
    return scales is not None and scales.stride(-2) % 16 == 0 and rows * k_bytes >= 4 * 32 * warps


def mx_affine_smem(c, args, bm, rows, bk, sb, operands):
    """Live rings and reused conversion scratch for the affine MX scaled dot."""
    sets, warps = c.num_stages - 1, c.num_warps
    a_scale, b_scale = bm * sb, rows * sb
    fp4 = args["B"].dtype in FP4_STORAGE
    packed_a = args["A"].dtype in FP4_STORAGE
    older_lowering = not is_triton_greater_or_equal("3.9")
    narrow_scales = rows == 32 and bk == 128 and sb == 4 and warps == 8
    warp_mma = warps not in (4, 8)
    short_b_scales = (
        warps == 16 and args["Bs"].dtype == torch.uint8 and sb <= 8 and b_scale <= 256
        and (fp4 or not older_lowering)
    )
    a_ring = affine_scales_stream(args.get("As"), bm, sb, warps)
    b_ring = affine_scales_stream(args["Bs"], rows, sb, warps) or (
        narrow_scales and (fp4 or not older_lowering or bm >= 128) or short_b_scales
    ) and args["Bs"].stride(-2) % 16 == 0
    tma_a, tma_b = tma_operands(c)
    size = sets * (operands + a_ring * a_scale + b_ring * b_scale)
    a_tile = bm * k_bytes(args["A"], bk)
    synchronous_a = warp_mma and not tma_a and a_tile < 128 * warps
    if synchronous_a:
        # A sub-warp-vector operand is copied synchronously.
        size -= (sets - 1) * a_tile
    a_copy = a_scale if not a_ring and a_scale >= 32 * warps else 0
    b_copy = b_scale if not b_ring and b_scale >= (32 * warps if warp_mma else 128) else 0
    transfer = (8 * sets,) if tma_a or tma_b else ()

    if bm >= 128 and not warp_mma:
        scratch = max(a_copy, b_copy)
        # The native MMA completion barrier shares the scale conversion slot.
        if scratch:
            return shared_memory_end(size + scratch, transfer)
        return shared_memory_end(size, transfer + (8,))

    if bm == 64 and not warp_mma:
        if older_lowering:
            a_copy = a_copy * (2 if a_scale <= 256 else 1) if warps == 8 else 0
            scratch = max(a_copy, 2 * b_copy)
        else:
            a_copy = 4 * bk if packed_a else min(4 * bk, 256 * warps)
            scratch = max(a_copy, 2 * b_copy)
        if packed_a:
            transfer = (8 * sets,) * (tma_a + tma_b)
        return shared_memory_end(size + 2 * rows * bk + scratch, sorted((16, *transfer), reverse=True))

    if older_lowering and not fp4 and narrow_scales:
        b_copy = 0  # the warp MMA can shuffle the four scales directly
    if packed_a or older_lowering:
        transfer = (8 * sets,) * (tma_a + tma_b)
    if packed_a and synchronous_a:
        # The scale exchange can reuse the synchronous FP4 activation tile.
        b_copy = max(0, b_copy - a_tile)
    return shared_memory_end(size + max(a_copy, b_copy), transfer)


def tcgen05_accumulator_columns(rows: int, columns: int, buffers: int = 1) -> int:
    """Tensor-memory columns for FP32 accumulators in 128-row blocks."""
    if rows == 64 and columns > 256:
        # The layout interleaves columns across both 64-row halves.
        columns //= 2
    return max(32, triton.cdiv(rows, 128) * columns * buffers)


def allocated_tmem_columns(columns: int) -> int:
    """Round up to the CUDA allocator's supported tensor-memory allocation sizes."""
    return next((size for size in (0, 32, 64, 128, 256, 512, 576) if columns <= size), columns)


def accumulator_buffers(c) -> int:
    """Accumulator copies in tensor memory: the persistent output-tile pipelines double-buffer it."""
    return 1 if c.kwargs.get("PIPELINE", "k_loop") == "k_loop" else 2


def weight_only_grouped_tmem(c, args) -> int:
    """Tensor-memory columns of the grouped FP8/INT weight-only tcgen05 dot: the fp32 accumulator (``rows`` columns,
    one 128-lane block; swapped, BM columns per 128 weight rows), plus a swapped dot's decoded bf16 lhs (two values a
    column). Counted at full width: Triton's checker reports a BM=64 tile as half its columns, the gap behind
    ``gate_stacked_tmem_trap_pruner``. B200: the double-buffered swapped INT gate|up tile (BN=128, BK=256) needs
    2 x 256 + 256 = 768."""
    k = c.kwargs
    rows = weight_rows(args, k["BLOCK_SIZE_N"])
    swap = k.get("SWAP_AB")
    if not tcgen05_dot(rows if swap else k["BLOCK_SIZE_M"], c.num_warps) or k.get("COMPUTE_MODE") == "scalar":
        return 0
    if swap:
        return (accumulator_buffers(c) * k["BLOCK_SIZE_M"] + k["BLOCK_SIZE_K"] // 2) * triton.cdiv(rows, 128)
    return accumulator_buffers(c) * rows


def emulated_mma_v2_weight_smem(bm, rows, bk, warps, weight_bytes, *, ampere, contiguous_order):
    """Shared layout exchange for an emulated BF16/FP16 weight descriptor."""
    if warps == 2:
        return 1024 if bm >= 2 * rows else 2048
    if bk <= 16 * warps:
        return min(weight_bytes, 2048 * warps**2)
    limit = min(512 * warps**2, 64 * warps * rows)
    if rows <= 8 * warps and bm * rows >= 256 * warps:
        limit //= 2
    narrow_ampere = ampere and warps == 4 and bm >= 64
    if bm >= rows and (narrow_ampere and bk == 128 or contiguous_order and bm >= 128 and bk >= 32 * warps):
        limit //= 2
    return min(weight_bytes, limit)


def wgmma_store_smem(rows, cols, warps, width):
    if width == 4:
        return 4 * min(rows, 16 * warps) * cols
    return width * min(rows, 64) * min(cols, 256)


def mma_v2_store_smem(bm, mma_cols, store_cols, warps, width, *, chained=False):
    # Triton's MMA v2 warp layout balances 16x8 instruction tiles. For
    # chained dots, AccelerateMatmul puts the warps on the longer axis.
    mma_m, mma_n = 16, 8
    if chained:
        if bm >= mma_cols:
            mma_m *= warps
        else:
            mma_n *= warps
    else:
        while mma_m * mma_n < 16 * 8 * warps:
            if bm // mma_m >= mma_cols // mma_n:
                mma_m *= 2
            else:
                mma_n *= 2

    values_per_lane = min(16 // width, bm * store_cols // (32 * warps))
    n_lanes = min(32, store_cols // values_per_lane)
    n_warps = min(warps, store_cols // (n_lanes * values_per_lane))
    blocked_n = n_lanes * values_per_lane * n_warps
    blocked_m = min(bm, 32 // n_lanes * (warps // n_warps))

    # The exchange repeats register-local rows and columns common to both layouts.
    # MMA's second group of eight rows is also register-local.
    split_gate = store_cols != mma_cols
    rows = min(bm, max(mma_m, blocked_m))
    if blocked_m <= 8:
        rows //= 2
    cols = max(mma_n // (2 if split_gate else 1), blocked_n)
    # The bank layout retains one additional repetition for vectorization.
    retain_rep = (split_gate and (blocked_n < 256 or mma_m == blocked_m)) if width == 2 else not split_gate
    return min(bm * store_cols, rows * cols * (2 if retain_rep else 1)) * width


def _grouped_fp8_ada_smem(c, args, bm, rows, bk):
    """Shared operand tiles and epilogue exchange for Ada's emulated descriptors."""
    warps = c.num_warps
    tma_a, tma_b = tma_operands(c)
    raw_a = args["A"].element_size() != 1
    b = rows * bk
    offset_a = args["A"].data_ptr() % 16 != 0
    offset_b = args["B"].data_ptr() % 16 != 0
    # Ada's ordered schedule pipelines the already quantized activation.
    ordered_ws = c.kwargs.get("WARP_SPEC") and not c.kwargs.get("PACKED_SCHEDULE")
    packed_ws = c.kwargs.get("WARP_SPEC") and c.kwargs.get("PACKED_SCHEDULE") and warps < 16
    a = bm * bk * (1 if ordered_ws else args["A"].element_size())

    if tma_b:
        # The emulated descriptor converts a slice of the weight tile into
        # the warp MMA layout. Narrow warpgroups reuse the exchange across rows.
        if warps == 2:
            copy_limit = min(16384, max(8192, 128 * rows)) if bm == 128 else 16384
        else:
            copy_limit = b if warps == 4 and rows == 512 else 8192 * warps
            if warps == 4 and (packed_ws and offset_a and rows >= 256 or ordered_ws and not tma_a and rows >= 128):
                copy_limit = max(copy_limit, 128 * bk)
        b = min(b, copy_limit)
    elif not (packed_ws or offset_b):
        b *= c.num_stages - 1

    if not (tma_a or packed_ws or offset_a):
        a *= c.num_stages - 1
    loop = max(a, b) if raw_a and (packed_ws or offset_a and tma_b and not ordered_ws) else a + b

    width = args["C"].element_size()
    if args.get("GATE"):
        store_cols = rows if args.get("ACT_FN") is None else rows // 2
        store = mma_v2_store_smem(bm, rows, store_cols, warps, width)
        preact = args.get("PreAct")
        if preact is not None:
            store = max(store, mma_v2_store_smem(bm, rows, rows, warps, preact.element_size()))
    else:
        store = width * min(bm * rows, 2048 * warps) if warps == 16 else 0
    return max(loop, store)


def _grouped_fp8_sm12x_smem(c, args, a, b):
    """The grouped MMA v2 loop stages both dot operands on SM12x."""
    stages = c.num_stages
    tma_a, tma_b = tma_operands(c)
    async_a, async_b = (args[name].data_ptr() % 16 == 0 for name in ("A", "B"))
    a_sets = stages - 1 if tma_a or async_a else 1
    b_sets = stages - 1 if tma_b or async_b else 1
    if not c.kwargs.get("WARP_SPEC"):
        return shared_memory_end(a_sets * a + b_sets * b, (8 * (stages - 1),) if tma_a or tma_b else ())
    if tma_a and tma_b:
        # Two operand rings, ready/empty arrays and the packed partition captures.
        return shared_memory_end(stages * (a + b) + 132, (8 * stages,) * 4) + 4
    if tma_a or tma_b:
        loop = (stages if tma_a else a_sets) * a + (stages if tma_b else b_sets) * b
        return shared_memory_end(loop, (8 * stages,) * 2) + 4
    # The aligned raw-activation loop reuses the operand exchange for the
    # sequential FP8 conversions. An unaligned input keeps a separate tile.
    return a if args["A"].element_size() > 1 and async_a and async_b else a + b


def fp8_dot_smem(c, args, pointer_ws_extra_set: bool = False) -> int | None:
    """The FP8 ``tl.dot`` K loops (per-tensor / row-wise grouped and block-dynamic 2D). Buffered sets: the weight
    tile ``num_stages`` deep on tcgen05, else ``num_stages - 1``; A the same when FP8, ``num_stages - 1`` when a raw
    bf16 tile the loop quantizes. A 16-warp specialized pointer loop is not pipelined: one FP8 A tile, plus one weight
    tile only beside an FP8 A. ``pointer_ws_extra_set``: a tcgen05 warp-specialized pointer/pointer loop holds
    ``num_stages + 1`` sets (the block-dynamic kernel). UE8M0 block scales at BM >= 128 run the native scaled MMA,
    which keeps both tiles ``num_stages - 1`` deep. The persistent output-tile pipelines (``PIPELINE``
    ``"tile_loop"``/``"flattened"``) also stage a quarter of the output tile for the epilogue (fp32 and gate|up wide
    when the halves are stored unfused)."""
    grouped = not pointer_ws_extra_set
    hopper_grouped = grouped and is_sm90() and is_triton_greater_or_equal("3.8")
    consumer_grouped = (
        grouped and is_nvidia() and torch.cuda.get_device_capability()[0] == 12
        and is_triton_greater_or_equal("3.8")
    )
    ada_grouped = (
        grouped and is_nvidia() and torch.cuda.get_device_capability() == (8, 9)
        and is_triton_greater_or_equal("3.8")
    )
    if not (is_sm10x() or hopper_grouped or consumer_grouped or ada_grouped):
        return None

    k = c.kwargs
    rows = weight_rows(args, config_dim(c, args, "BLOCK_SIZE_N"))
    bm, bk, stages = config_dim(c, args, "BLOCK_SIZE_M"), k.get("BLOCK_SIZE_K", args.get("block_k")), c.num_stages
    a_es = args["A"].element_size()
    ws = k.get("WARP_SPEC")
    tma_a, tma_b = tma_operands(c)
    if ada_grouped:
        return _grouped_fp8_ada_smem(c, args, bm, rows, bk)
    if consumer_grouped:
        return _grouped_fp8_sm12x_smem(c, args, bm * bk * a_es, rows * bk)
    if hopper_grouped:
        # The Hopper legality guard leaves a warp MMA. The weight descriptor
        # and ungathered activation descriptor each own one ready array.
        sets = stages - 1
        b_sets = sets if tma_b or args["B"].data_ptr() % 16 == 0 else 1
        operands = sets * bm * bk * a_es + b_sets * rows * bk
        return shared_memory_end(operands, (8 * sets,) * (tma_a + tma_b))

    swap = k.get("SWAP_AB")
    tc = tcgen05_dot(rows if swap else bm, c.num_warps)
    native_scaled = tc and bm >= 128 and getattr(args.get("As"), "dtype", None) == torch.uint8
    b_sets = stages if tc and not native_scaled else stages - 1
    a_sets = b_sets if a_es == 1 else stages - 1

    if not pointer_ws_extra_set and not ws:
        buffers = a_sets * bm * bk * a_es + b_sets * rows * bk
        if tc:
            # A tcgen05 loop combines the descriptor copies' ready barriers.
            # The swapped raw-A dot also retains a separate quantized operand.
            barriers = (8 * b_sets, 16) if tma_a or tma_b else (16,)
            quantized = bm * bk if swap and a_es > 1 else 0
            return shared_memory_end(buffers + quantized, barriers)
        barriers = (8 * b_sets,) * (tma_a + tma_b)
        return shared_memory_end(buffers, barriers)

    if ws and not tc and not (tma_a or tma_b):
        if not pointer_ws_extra_set and a_es == 1:
            a_tile, b_tile = bm * bk, rows * bk
            # The synchronous MMA converts A and B to registers in turn, so
            # its two shared tiles normally occupy the same address range.
            # A narrow A at 16 warps leaves B asynchronous on Triton 3.9.
            if c.num_warps == 16 and a_tile < 4 * 32 * c.num_warps <= b_tile:
                return a_tile + (stages - 1) * b_tile
            return max(a_tile, b_tile)
        a_sets, b_sets = 1, (1 if a_es == 1 else 0)
    elif ws and tc and not (tma_a or tma_b) and pointer_ws_extra_set:
        a_sets = b_sets = stages + 1

    if not pointer_ws_extra_set and ws and tc and (tma_a or tma_b) and k.get("PIPELINE", "k_loop") == "k_loop":
        size = a_sets * bm * bk * a_es + b_sets * rows * bk
        # The load partition receives one i32 source row per token. When it
        # quantizes A, it receives the calibrated FP32 scales alongside them.
        gathered = args.get("GatherIdx") is not None
        if gathered:
            size += 4 * bm
        if a_es > 1:
            size += 4 * bm
        ready_empty = (8 * stages,) * 2
        if tma_a and tma_b:
            # Two rank-3 rings, three rank-2 barriers, two TMA descriptors,
            # a TMEM handle and three scalar arguments.
            size += 2 * (8 + 3 * 4) + 3 * (8 + 2 * 4) + 3 * 8 + 3 * 4
            if gathered:
                size += 8 + 4  # shared rank-1 row-index memdesc
            return shared_memory_end(size, ready_empty + (8, 8)) + 4
        mma = (16,) if a_es == 1 else ()
        worker_warps = 4 if tma_a and rows * bk < 8192 else 8
        return shared_memory_end(size, ready_empty + mma + (8, 8)) + worker_warps

    barriers = mbarrier_bytes(a_sets, tma_a, b_sets, tma_b, tc)
    epilogue = 0

    if k.get("PIPELINE", "k_loop") != "k_loop":
        epilogue = epilogue_store_scratch(c, args)
        if not pointer_ws_extra_set:
            # The output-tile loop holds two operand rings while the previous
            # tile converts its store layout. The gathered descriptor also
            # exchanges half of the i32 row indices through shared memory.
            size = a_sets * bm * bk * a_es + b_sets * rows * bk + epilogue
            if args.get("GatherIdx") is not None:
                size += 2 * bm
            barriers = (8 * a_sets, 8 * b_sets, 16, 16)
            schedule = () if k.get("PACKED_SCHEDULE") else (4 * args["NUM_EXPERTS_POW2"],) * 2
            return shared_memory_end(size, barriers + schedule) + 4

    return a_sets * bm * bk * a_es + b_sets * rows * bk + barriers + epilogue


def _grouped_fp8_swapped_smem(bm, rows, bk, a_ring, b_ring, stages, warps):
    """Gathered per-tensor FP8 weights, TMA B and warp-specialized swapped tcgen05."""
    # TTGIR stages the accumulator and gathered row indices to hand them between partitions.
    size = a_ring + b_ring + 4 * bm * rows + 4 * bm
    size = shared_memory_end(size, (8 * stages, 8 * stages))  # ready and empty weight slots
    # Captures reuse the A ring. On the smaller token tile the compiler assigns eight worker warps
    # and puts their state after the barriers. On the larger tile it places the state before them.
    if bm * bk == 16 * 128:
        return shared_memory_end(size, (8,) * 5) + 8
    size = shared_memory_end(size, (warps + 8,))
    return shared_memory_end(size, (8,) * 5)  # two barrier pairs and the dot wait barrier


def weight_only_grouped_smem(c, args, two_d: bool = False) -> int | None:
    """The grouped weight-only K loops (bf16/fp16 activations against weights decoded in registers: block-FP8, MX,
    INT). Buffered sets: A ``num_stages`` deep on an unswapped tcgen05 or WGMMA dot or a warp-specialized TMA load, else
    ``num_stages - 1``; raw weights ``num_stages`` deep under warp specialization with a TMA load, else
    ``num_stages - 1``; block-FP8 scale tiles ``num_stages - 1`` deep; one mbarrier per TMA-loaded set. The
    decoded weight tile is staged for unswapped tcgen05 and WGMMA dots, and for an
    ``mma.sync`` dot when an INT tile with its group scale applied (``SCALE_MODE="tile"``) needs a layout change:
    symmetric from BM=64 or up to 64 values a thread, with zero points from BM=64 and one weight row a thread.
    Measured fit verdicts: 48420 block-FP8 and 42608 INT compiled configs over 15 launches, none mispredicted.
    ``two_d``: the dense 2D kernels' loop differences (see ``weight_only_2d_smem``)."""
    hopper = is_sm90() and is_triton_greater_or_equal("3.8")
    if not (is_sm10x() or hopper):
        return None

    k = c.kwargs

    if k.get("COMPUTE_MODE") == "scalar":
        return None if hopper else 0

    rows = weight_rows(args, k["BLOCK_SIZE_N"])
    bm, bk, stages, warps = k["BLOCK_SIZE_M"], k["BLOCK_SIZE_K"], c.num_stages, c.num_warps
    a, b = args["A"], args["B"]
    wgmma = hopper and bm >= 64 and warps >= 4
    hopper_int4 = (
        wgmma and b.dtype == torch.uint32 and args.get("INT_BITS") == 4 and args.get("SCALE_GROUP_K") == 128
        and args["Bs"].dtype == torch.bfloat16 and bk <= 256
        and all(args.get(name) is None for name in ("Perm", "BsGlobal", "AsGlobal", "ACT_QUANT"))
        and (args.get("Bz") is None or args["Bz"].dtype == torch.uint8)
    )
    if hopper and not (
        a.dtype == args["C"].dtype == torch.bfloat16
        and (hopper_int4 or b.dtype == FP8_DTYPE and args["Bs"].dtype == torch.float32)
        and args["Bs"].is_contiguous()
        and vectorizable_rows(a, alignment=32) and vectorizable_rows(b, alignment=32)
        and args.get("PreAct") is None and args.get("RoutedIdx") is None
        and all(args.get(name) is None or args[name].dtype == torch.int32 for name in ("GatherIdx", "ScatterIdx"))
        and rows * bk >= 128 * warps
        and not k.get("SWAP_AB") and not k.get("WARP_SPEC") and k.get("K_SLICES", 1) == 1
        and k.get("SCALE_MODE", "tile") == "tile"
    ):
        return None
    int_words = b.dtype == torch.uint32
    # an integer weight is uint32 words of 32 // bits K values: bits / 8 bytes per K per row
    b_k = bk * 4 * b.shape[-1] // args["K"] if int_words else k_bytes(b, bk)
    swap, ws = k.get("SWAP_AB"), k.get("WARP_SPEC")
    tc = tcgen05_dot(rows if swap else bm, warps)
    tma_a, tma_b = tma_operands(c)
    a_sets = stages if ((tc or wgmma) and not swap) or (ws and tma_a) else stages - 1
    b_sets = stages if ws and tma_b else stages - 1
    block_scaled = "BLOCK_K" in args and args["Bs"].shape[-1] > 1
    unpipelined = ws and not tc and not tma_b and not int_words

    if two_d:  # the 2D loop stays pipelined behind a TMA-loaded A, and when swapped with "acc" block scales
        unpipelined = unpipelined and not tma_a and not (swap and k.get("SCALE_MODE") == "acc")

    if unpipelined:
        # a 16-warp specialized pointer loop over a cast decode is not pipelined: one A tile and one weight tile, of
        # which block scales stage at most 128 rows (an upper bound: 2-4x over at BK >= 128, all far below the limit;
        # a 2D swapped loop stages them all)
        a_sets = b_sets = 1

    weight_tiles = b_sets * (min(rows, 128) if unpipelined and block_scaled and not (two_d and swap) else rows) * b_k
    # B200: the gathered swapped FP8 path restages its accumulator across warp groups.
    if (
        not two_d
        and b.dtype == FP8_DTYPE
        and is_triton_greater_or_equal("3.8")
        and c.num_ctas == 1
        and k.get("PIPELINE", "k_loop") == "k_loop"
        and not k.get("PACKED_SCHEDULE")
        and swap and ws and tc and not tma_a and k.get("B_MEMORY_MODE") == "host_descriptor"
        and not block_scaled
        and not args.get("GATE")
        and args.get("GatherIdx") is not None
        and bm in (16, 32)
        and rows in (64, 128)
        and bk in (128, 256)
    ):
        return _grouped_fp8_swapped_smem(bm, rows, bk, a_sets * bm * bk * a.element_size(), weight_tiles, stages, warps)

    staged = (tc or wgmma) and not swap

    if two_d and not tc and int_words and bm < 64:
        # the 2D INT mma.sync loop stages the decoded tile for INT8 up to 64 values a thread, for INT4/INT2 only when
        # K is split and each thread holds one weight row
        staged = (
            rows * bk <= 64 * 32 * warps
            if args.get("INT_BITS") == 8
            else ((k.get("K_SLICES") or 1) > 1 and rows >= 32 * warps)
        )
    elif not (tc or wgmma) and int_words and k.get("SCALE_MODE", "tile") == "tile":
        if args.get("Bz") is None:
            staged = bm >= 64 or rows * bk <= 64 * 32 * warps
        else:
            staged = bm >= 64 and rows >= 32 * warps

    decoded = rows * bk * a.element_size() if staged else 0

    if staged and tc and int_words and args.get("Bz") is not None:
        # the zero-point decode's layout-conversion scratch (measured): 16 B a thread while a thread holds part of a
        # weight row, else the tile's group-scale columns when it spans more than one group
        groups = bk // args["SCALE_GROUP_K"]
        if rows < 32 * warps:
            decoded += 16 * 32 * warps
        elif groups > 1:
            decoded += rows * groups * args["Bs"].element_size()

    # block-FP8 scales spanning more than one K block stream with the weights: broadcast over the tile's rows
    # (``SCALE_MODE="tile"``) or one per scale block (``"act"``); ``"acc"`` applies one per row after the dot
    scales = 0

    if block_scaled and not unpipelined:
        k_blocks, mode = triton.cdiv(bk, args["BLOCK_K"]), k.get("SCALE_MODE", "tile")
        n_rows = rows if mode == "tile" else triton.cdiv(rows, args["BLOCK_N"]) if mode == "act" else 0
        scales = n_rows * k_blocks * args["Bs"].element_size()
        if mode == "acc":  # the per-row scale broadcast onto the accumulator, staged once
            decoded += rows * args["Bs"].element_size()
        if swap and mode == "act":  # the scaled activation tile is restaged as the swapped MMA's operand
            decoded += bm * bk * a.element_size()

    if hopper_int4 and two_d and bk == 2 * args["SCALE_GROUP_K"] and rows != 16 * warps:
        # When both BF16 group scales are register-contiguous, the dense loop
        # copies the four bytes as one vector. At 16 rows per warp each lane
        # holds only one scale. Byte zero points and the grouped scales stay in registers.
        scales = 2 * rows * args["Bs"].element_size()

    buffers = a_sets * bm * bk * a.element_size() + weight_tiles + (stages - 1) * scales + decoded
    if wgmma:
        ready = tuple(8 * sets for enabled, sets in ((tma_a, a_sets), (tma_b, b_sets)) if enabled)
        return shared_memory_end(buffers, ready)
    if b.dtype == FP8_DTYPE and not ws and k.get("SCALE_MODE", "tile") == "tile" and is_triton_greater_or_equal("3.8"):
        if tc and not swap:
            # The separately pipelined A and B copies have their own ready barriers.
            ready = tuple(8 * sets for enabled, sets in ((tma_a, a_sets), (tma_b, b_sets)) if enabled)
            return shared_memory_end(buffers, ready + (16,))
        if tc:
            # The two transfers share a ready array when the decoded weight stays in TMEM.
            ready = (8 * b_sets,) if tma_a or tma_b else ()
            return shared_memory_end(buffers, ready + (8,))
        ready_arrays = tma_a + tma_b
        if not swap and k.get("K_SLICES", 1) == 1:
            # The synchronous, unsliced dot combines its two ready arrays.
            ready_arrays = min(1, ready_arrays)
        ready = (8 * b_sets,) * ready_arrays
        return shared_memory_end(buffers, ready)

    return buffers + mbarrier_bytes(a_sets, tma_a, b_sets, tma_b, tc)


def block_fp8_scale_mode_pruner():
    """``early_config_prune`` admitting each FP8 weight-only ``SCALE_MODE`` only where its scale is
    constant over what it multiplies: ``"acc"`` needs every K step inside one scale block
    (``BLOCK_K % BLOCK_SIZE_K == 0``), ``"act"`` needs the N tile inside one scale block; where one block spans K
    (per-tensor, per-expert or per-channel scales) the launch's ``SCALE_POST`` decides, so only ``"tile"`` runs."""

    def ok(c, args):
        mode = c.kwargs.get("SCALE_MODE", "tile")
        if args["BLOCK_K"] >= args["K"]:
            # one scale over all of K: the kernel applies it once after the loop (SCALE_POST) whatever the tuned mode,
            # so the other modes would only re-run the same kernel
            return mode == "tile"
        if mode == "acc":
            # each step's partial is a separate dot read back out of the accumulator: a win on
            # decode tiles (2D N=8192 K=6144 on B200: M=1 13.0 -> 11.2 us; grouped gate|up T=64
            # 1857 -> 1477 us at BM=16), a loss once BM reaches tcgen05 sizes (M=256: 73 vs 47 us)
            return args["BLOCK_K"] % c.kwargs["BLOCK_SIZE_K"] == 0 and c.kwargs["BLOCK_SIZE_M"] <= 32
        if mode == "act":
            # the N tile (2*BN interleaved rows under GATE) inside one scale block; separately
            # scaled gate/up rows alternate scale blocks within the tile
            rows = weight_rows(args, c.kwargs["BLOCK_SIZE_N"])
            return not args.get("GATE_SCALES") and args["BLOCK_N"] % rows == 0
        return True

    return config_filter(ok)


def group_size_m_pruner():
    """``early_config_prune`` keeping a tuned ``GROUP_SIZE_M`` only below the M-tile count: a depth that groups every
    M-tile reorders nothing beyond the deepest such value, so those rows (every decode tile, where M fits one or a
    few tiles) would only duplicate configs and spend trials. The kernel's default (``None``) always stays."""

    def ok(c, args):
        group = c.kwargs.get("GROUP_SIZE_M")
        return group is None or group < triton.cdiv(args["M"], config_dim(c, args, "BLOCK_SIZE_M"))

    return config_filter(ok)


def k_slices_pruner(
    max_bm: int = 32, max_bn: int = 64, reduce_tile: str = "BLOCK_SIZE_K", out_tile: str = "BLOCK_SIZE_N"
):
    """``early_config_prune`` keeping ``K_SLICES > 1`` (the in-CTA K split of ``plain_dot``) to the tiles it serves:
    non-swapped, ``BLOCK_SIZE_M <= max_bm`` (from M=64 the tile already holds enough independent MMA chains: no gain
    measured), ``BLOCK_SIZE_N <= max_bn`` (every K-split winner measured was BN32; the wider tiles only dilute the
    trial budget: FP8 W8A16 M=32 crowned a 11% slower unsplit tile with them in the grid), no warp specialization, and
    a K slice of at least one 16-deep MMA step. ``reduce_tile``/``out_tile`` name the reduction and output tiles (the
    dgrad reduces over ``BLOCK_SIZE_N`` into ``BLOCK_SIZE_K`` columns)."""

    def ok(c, args):
        s = c.kwargs.get("K_SLICES", 1)
        if s == 1:
            return True
        bk = config_dim(c, args, reduce_tile)
        return (
            c.kwargs.get("COMPUTE_MODE", "dot") == "dot"
            and not c.kwargs.get("SWAP_AB")
            and not c.kwargs.get("WARP_SPEC")
            and c.kwargs.get("BLOCK_SIZE_M", 16) <= max_bm
            and config_dim(c, args, out_tile) <= max_bn
            and bk // s >= 16
        )

    return config_filter(ok)


def swap_max_m_pruner(m_arg: str, max_m: int):
    """Keep measured small-row swaps in one M tile, retaining BM1/2 candidates for M1."""

    def ok(c, args):
        if not c.kwargs.get("SWAP_AB"):
            return True
        m = args[m_arg]
        bm = c.kwargs["BLOCK_SIZE_M"]
        return m <= max_m and m <= bm <= triton.next_power_of_2(max(2, m))

    return config_filter(ok)


def int_split_k_pruner(
    m_arg: str, max_m: int, block_k_arg: str | None = None, dim: str = "K", tile: str = "BLOCK_SIZE_K"
):
    """``early_config_prune`` for a split-K axis: splits only in the decode band (``m_arg`` <= ``max_m``, where the
    launch allocates the partials) and only where the split divides the reduction tiles. Sub-16 dot tiles cover the
    launch's rows in one tile, keeping the counter grid within its allocation and avoiding repeated weight reads.
    ``block_k_arg`` names the launch arg holding the K tile when the configs do not tune one (block FP8);
    ``dim``/``tile`` name the reduction axis and its tile (the dgrad reduces over ``N`` in ``BLOCK_SIZE_N``)."""

    def ok(c, args):
        bm = c.kwargs.get("BLOCK_SIZE_M", 16)
        if bm < 16 and c.kwargs.get("COMPUTE_MODE", "dot") != "scalar" and bm != triton.next_power_of_2(args[m_arg]):
            return False
        split = c.kwargs.get("SPLIT_K", 1)
        if split == 1:
            return True
        k_tiles = args[dim] // (args[block_k_arg] if block_k_arg else c.kwargs[tile])
        return args[m_arg] <= max_m and k_tiles % split == 0 and k_tiles >= split

    return config_filter(ok)


def legacy_memory_pruner(smem, tmem=None, fallback=None):
    """Keep the original SM10x-only filter for forward kernels awaiting their model update."""

    def ok(c, args):
        return smem(c, args) <= sm_shared_memory_limit() and (tmem is None or tmem(c, args) <= TMEM_COLUMNS)

    exact = config_filter(ok, when=lambda args: is_sm10x())

    def prune(configs, named_args, **kwargs):
        if fallback is None or is_sm10x():
            return exact(configs, named_args, **kwargs)
        return fallback(configs, named_args, **kwargs)

    return prune
