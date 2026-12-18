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

"""FP8 (E4M3) activation quant: inline and offline block-dynamic, tensor-wide, calibrated static rows, and the
activation operands of the tensor-scale arms."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from ..autotune import bayesian_autotune
from ..formats import normalize_global_scale
from ..compat import (
    FP8_DTYPE,
    MX_SCALE_GROUP_K,
    compile_time_only_triton_wrap,
    device_context,
    pdl_launch_kwargs,
    FP8_MAX,
)
from .common import zero_fill, store_mx_act_scales, row_padded_empty
from .permute import permute_act_cols, permute_routed_rows


@triton.jit
def fp8_act_quant_inline(a_raw, TRANSPOSED: tl.constexpr = False, UE8M0: tl.constexpr = False):
    """Inline FP8 (E4M3) activation quant for the W8A8 block-scale path.

    Per-token amax → fp32 scale ``amax/448`` (floored at 1e-12 against zero rows)
    → cast values to FP8. Returns ``(a_fp8, a_s)`` with ``a_s`` shaped ``(M,)``;
    ``TRANSPOSED`` marks a ``(K, M)`` tile (the swapped descriptor arm), where the
    token axis is 0 instead of 1.

    ``UE8M0`` ceils each scale up to a power of two and returns the E8M0 exponent
    byte (uint8) instead of the fp32 scale — the group format the tcgen05
    ``dot_scaled`` MMA consumes. The ceil mirrors DeepGEMM's ``ceil_to_ue8m0``
    (add ``0x7FFFFF``, clear the mantissa) so our scales match its checkpoints.
    """
    if TRANSPOSED:
        a_s = tl.max(tl.abs(a_raw), axis=0) / 448.0
    else:
        a_s = tl.max(tl.abs(a_raw), axis=1) / 448.0
    denom = tl.maximum(a_s, 1e-12)
    if UE8M0:
        bits = (denom.to(tl.int32, bitcast=True) + 0x7FFFFF) & ~0x7FFFFF
        denom = bits.to(tl.float32, bitcast=True)
    if TRANSPOSED:
        a_fp8 = (a_raw / denom[None, :]).to(tl.float8e4nv)
    else:
        a_fp8 = (a_raw / denom[:, None]).to(tl.float8e4nv)
    if UE8M0:
        a_scale = ((bits >> 23) & 0xFF).to(tl.uint8)
    else:
        a_scale = a_s
    return a_fp8, a_scale


@bayesian_autotune(
    [triton.Config({"BLOCK_T": bt}, num_warps=w) for bt in (16, 32, 64, 128) for w in (1, 2, 4, 8)],
    ["K", "BLOCK_K", "t_bucket", "SWIZZLED"],
    n_trials=100,
)
@triton.jit
def _fp8_act_quant_block_dynamic_kernel(
    X,
    Y,
    S,
    Zero,  # int32 buffer this launch zeroes (the consuming GEMM's split-K counters); None to skip
    zero_numel,
    stride_x_t,
    stride_x_k,
    T,
    t_bucket,  # autotune key only (log2 token-count bucket); unused in body
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    UE8M0: tl.constexpr = False,
    SWIZZLED: tl.constexpr = False,
    PDL: tl.constexpr = False,
):
    """One-pass block-FP8 activation quant: rows → E4M3 + one ``amax/448`` scale per
    ``BLOCK_K`` span (fp32, or a UE8M0 exponent byte under ``UE8M0``). Grid
    ``(cdiv(T, BLOCK_T), K // BLOCK_K)`` — each program quantizes a ``[BLOCK_T, BLOCK_K]``
    tile (``BLOCK_T`` rows over one K-block, each row its own scale). The one-row-per-program
    form starved memory (128-byte transactions across ~T*K/BK tiny programs); the row tile
    gives the loads something to coalesce. The span equals the consumer's ``BLOCK_SIZE_K``,
    so results are bit-exact with the inline quant. Arbitrary input strides (no host-side
    copy); ``BLOCK_K`` is fixed by the scale layout, ``BLOCK_T`` and warps are tuned.

    ``SWIZZLED`` (UE8M0 only) stores each ``1 x BLOCK_K`` scale into its ``BLOCK_K // 32`` group-32
    slots of the SWIZZLE_32_4_4 layout: the same power-of-two scale repeated, so an MXFP8 GEMM
    reads exactly the block-FP8 operand."""
    if PDL:
        gdc_wait()
    pid_t = tl.program_id(0)
    kb = tl.program_id(1)
    if Zero is not None:
        if (pid_t == 0) & (kb == 0):
            zero_fill(Zero, zero_numel)
    rows = (pid_t * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
    offs = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    row_mask = rows < T
    x = tl.load(
        X + rows[:, None] * stride_x_t + offs[None, :] * stride_x_k,
        mask=row_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    y, s = fp8_act_quant_inline(x, UE8M0=UE8M0)
    tl.store(Y + rows[:, None] * K + offs[None, :], y, mask=row_mask[:, None])
    if PDL:
        gdc_launch_dependents()
    if SWIZZLED:
        store_mx_act_scales(
            None,
            S,
            rows,
            tl.broadcast_to(s[:, None], (BLOCK_T, BLOCK_K // 32)),
            row_mask,
            kb,
            T,
            K,
            32,
            BLOCK_K,
            True,
            "blocks",
        )
    else:
        tl.store(S + rows * (K // BLOCK_K) + kb, s, mask=row_mask)


def fp8_act_quant_block_dynamic(
    x: torch.Tensor,
    block_k: int,
    use_ue8m0: bool = False,
    row_multiple: int = 1,
    swizzled: bool = False,
    zero: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``(T, K)`` activations to block-FP8 once (E4M3 + per-``block_k`` scales)
    instead of inline per weight-tile — same rationale and layout as ``mxfp8_act_quant`` (a
    GEMM re-reads its activation once per N-tile). Bit-exact with the inline form. Scales are
    fp32 (``amax/448``) or, under ``use_ue8m0``, UE8M0 exponent bytes (power-of-two scales)
    for the tcgen05 ``dot_scaled`` path — the DeepGEMM-Blackwell format. ``row_multiple`` backs
    the E4M3 rows with storage rounded up to that many rows, as ``fp8_act_quant_tensor_wide``.
    ``swizzled`` (UE8M0 only) emits the scales as the group-32 SWIZZLE_32_4_4 operand of an MXFP8
    GEMM instead, each block scale repeated over its ``block_k // 32`` groups. ``zero`` (int32) is cleared by the same
    launch: the consuming GEMM's split-K counters, without a memset between the two PDL launches."""
    T, K = x.shape
    assert use_ue8m0 or not swizzled, "only power-of-two (UE8M0) block scales are MX group scales"
    y = row_padded_empty(T, K, row_multiple, FP8_DTYPE, x.device)
    s_dtype = torch.uint8 if use_ue8m0 else torch.float32
    if swizzled:
        cb = triton.cdiv(K // MX_SCALE_GROUP_K, 4)
        s = torch.empty(1, triton.cdiv(T, 128), cb, 2, 256, device=x.device, dtype=s_dtype)
    else:
        s = torch.empty(T, K // block_k, device=x.device, dtype=s_dtype)

    def grid(META):
        return (triton.cdiv(T, META["BLOCK_T"]), K // block_k)

    with device_context(x.device):
        compile_time_only_triton_wrap(_fp8_act_quant_block_dynamic_kernel)[grid](
            x,
            y,
            s,
            zero,
            0 if zero is None else zero.numel(),
            x.stride(0),
            x.stride(1),
            T,
            T.bit_length(),
            K=K,
            BLOCK_K=block_k,
            UE8M0=use_ue8m0,
            SWIZZLED=swizzled,
            **pdl_launch_kwargs(),
        )
    return y, s


@triton.jit
def _fp8_act_quant_kernel(
    x_ptr,
    y_ptr,
    s_ptr,
    stride_xm,
    blocks_per_row,
    BLOCK_SIZE: tl.constexpr,
    PADDED_BLOCK: tl.constexpr,
    AMAX_UPPER_BOUND: tl.constexpr = None,
    PDL: tl.constexpr = False,
):
    if PDL:
        gdc_wait()
    # ``tl.arange`` needs a power-of-2 length, so iterate over PADDED_BLOCK (the next
    # power of 2) and mask the tail — lets block_size be non-power-of-2 (e.g. a full
    # row K=14336 in tensor-mode). Masked lanes load 0, which can't affect ``amax``.
    pid = tl.program_id(axis=0)
    cols = tl.arange(0, PADDED_BLOCK)
    mask = cols < BLOCK_SIZE
    offs = pid * BLOCK_SIZE + cols
    # x's rows may sit apart (a row-strided view), so its offsets can pass int32; y and s are written dense
    x_offs = (pid // blocks_per_row).to(tl.int64) * stride_xm + (pid % blocks_per_row) * BLOCK_SIZE + cols
    x = tl.load(x_ptr + x_offs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x))
    if AMAX_UPPER_BOUND is not None:
        # the amax is capped, and the values past it saturate
        amax = tl.minimum(amax, AMAX_UPPER_BOUND)
        x = tl.clamp(x, -amax, amax)
    s = amax / 448.0  # float8_e4m3fn max
    y = (x / tl.maximum(s, 1e-12)).to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + offs, y, mask=mask)
    if PDL:
        gdc_launch_dependents()
    tl.store(s_ptr + pid, s)


def static_expert_act_operands(A, As, num_experts):
    """Activation operands of the per-expert STATIC arms: ``(A_q, As, as_stride)``.

    One calibrated scale for the whole matmul, or one per expert — a MoE calibrates each
    separately. ``as_stride`` 0 makes every expert read the one scale, 1 gives each its own.
    Per expert the kernel quantizes in register against the tile's own scale, because one token
    routes to several experts whose scales differ and so has no single pre-quantized form; one
    scale for all of them pre-quantizes once here instead.
    """
    As = As.reshape(-1).to(torch.float32)
    as_stride = int(As.numel() == num_experts)
    A_q = A if as_stride else (A.to(torch.float32) / As).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    return A_q, As, as_stride


# Host-side operand marshalling, NOT a custom op: it returns its inputs unchanged on the
# pre-quantized and per-expert branches, which `torch.library.custom_op` forbids (the output may
# not alias an input), and it hands back Python strides. The quant kernels it calls carry their
# own compile handling.
def tensor_wide_act_operands(
    A: torch.Tensor,
    As: torch.Tensor | None,
    num_experts: int | None = None,
    row_multiple: int = 1,
    activation_scale_ub: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Activation operands of the tensor-scale FP8 arms: ``(A, As, stride_m, stride_e)``.

    No ``As`` derives one scale per row here; a pre-quantized (E4M3) ``A`` brings its own. An
    ``As`` on a raw ``A`` is the CALIBRATED (static) scale that replaces them: one value, which
    ``A`` quantizes against here so every row reads the one entry, or — where the op routes —
    one per expert, which stays raw for the kernel to quantize each tile against its own expert
    — a gathered row serves several experts, so it has no single pre-quantized form until the
    routed rows are laid out (``quantize_routed_rows_per_expert``). ``num_experts`` ``None`` on
    the 2D op, whose rows belong to no expert. ``row_multiple`` pads the derived rows' storage
    (``fp8_act_quant_tensor_wide``). ``activation_scale_ub`` caps their dynamic amax.
    """
    if As is None:
        A, As = fp8_act_quant_tensor_wide(
            A, A.shape[-1], amax_upper_bound=activation_scale_ub, row_multiple=row_multiple
        )
        As = As.reshape(-1)
        return A, As, As.stride(0), 0
    if A.dtype == FP8_DTYPE:
        return A, As, As.stride(0), 0
    As = As.reshape(-1).float()
    assert As.numel() in (1, num_experts), (
        f"a calibrated activation scale is one value, or one per expert where the op routes; got {As.numel()}"
    )
    if As.numel() == 1:
        return quantize_rows_static(A, As), As, 0, 0
    return A, As, 0, 1


@triton.jit
def _static_row_scale(S, ExpertStart, row, stride_s, NUM_EXPERTS: tl.constexpr, PER_EXPERT: tl.constexpr):
    """This row's calibrated scale. ``PER_EXPERT`` resolves it from the routing itself — the
    rows are expert-sorted, so the count of expert ends at or below the row IS its expert,
    which costs one ``(NUM_EXPERTS,)`` compare and spares the host materializing a per-row
    vector (a gather or a repeat_interleave, either of which outweighs this whole kernel)."""
    if PER_EXPERT:
        ends = tl.load(ExpertStart + 1 + tl.arange(0, NUM_EXPERTS))
        # an EP-sentinel row past every expert takes the last scale; nothing reads its output
        s = tl.load(S + tl.minimum(tl.sum((ends <= row).to(tl.int32)), NUM_EXPERTS - 1))
    else:
        s = tl.load(S + row * stride_s)
    return s


@triton.jit
def _fp8_quant_static_kernel(
    X,
    Y,
    S,
    GatherIdx,
    ExpertStart,
    stride_x_m,
    stride_y_m,
    stride_s,
    K,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GATHER: tl.constexpr,
    PER_EXPERT: tl.constexpr,
):
    """One row tile against a PROVIDED scale: gather, divide in fp32, store E4M3. The fp32
    divide is the in-register static arm's arithmetic, so both forms of ``A`` round alike.
    ``stride_s`` 0 broadcasts one scale over every row; ``GATHER`` reads ``X`` through
    ``GatherIdx`` so the routed rows land laid out."""
    row = tl.program_id(0)
    src = tl.load(GatherIdx + row) if GATHER else row
    offs = tl.program_id(1) * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
    mask = offs < K
    x = tl.load(X + src.to(tl.int64) * stride_x_m + offs, mask=mask, other=0.0)
    y = (x.to(tl.float32) / _static_row_scale(S, ExpertStart, row, stride_s, NUM_EXPERTS, PER_EXPERT)).to(tl.float8e4nv)
    tl.store(Y + row * stride_y_m + offs, y, mask=mask)


def quantize_rows_static(A, scales, gather_idx=None, expert_start=None, num_experts=None):
    """``A`` as E4M3 against ``scales`` — one per row, one for all of them, or (with
    ``expert_start``) one per expert resolved from the routing. ``gather_idx`` lays the routed
    rows out in the same pass. One read and one write, where the torch spelling costs four."""
    assert A.stride(-1) == 1, "the static row quant reads K contiguous"
    rows = gather_idx.shape[0] if gather_idx is not None else A.shape[0]
    K = A.shape[-1]
    y = A.new_empty(rows, K, dtype=FP8_DTYPE)
    block_k = min(triton.next_power_of_2(K), 1024)
    with device_context(A.device):
        compile_time_only_triton_wrap(_fp8_quant_static_kernel)[(rows, triton.cdiv(K, block_k))](
            A,
            y,
            scales,
            gather_idx,
            expert_start,
            A.stride(0),
            y.stride(0),
            0 if scales.numel() == 1 else scales.stride(0),
            K,
            NUM_EXPERTS=num_experts or 1,
            BLOCK_SIZE_K=block_k,
            GATHER=gather_idx is not None,
            PER_EXPERT=expert_start is not None,
        )
    return y


def quantize_routed_rows_per_expert(A, As, gather_idx, expert_start, num_experts):
    """The routed rows as E4M3, each quantized against its own expert's calibrated scale.

    A per-expert scale otherwise hands the kernel raw rows to quantize per tile, which reads
    ``A`` at bf16 width through every N-tile and holds the tile at ``RAW_ACT_MAX_BN``. Laying
    the rows out once buys back both, at the rounding the in-register arm produces, because a
    row's expert is known once the rows are expert-sorted — ``gather_idx`` orders them, or the
    intermediate already is. ``As`` is untouched: the kernel dequantizes per expert whichever
    form ``A`` arrives in.

    Returns the laid-out rows; the caller's ``gather_idx`` is spent by that layout.
    """
    return quantize_rows_static(A, As, gather_idx, expert_start, num_experts)


def fp8_act_quant_tensor_wide(
    x: torch.Tensor,
    block_size: int = 128,
    amax_upper_bound: float | None = None,
    row_multiple: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3 + one ``amax / 448`` fp32 scale per ``block_size`` span (``block_size = K``: per
    token). ``x``'s rows may be strided (unit stride within a row). ``amax_upper_bound`` caps the amax (values
    past it saturate); ``None`` leaves it uncapped. ``row_multiple`` backs the E4M3 rows with storage rounded up
    to that many rows (left unwritten), so a TMA box over the padded extent reads in bounds."""
    assert x.stride(-1) == 1, f"x's rows must be contiguous, got strides {tuple(x.stride())}"
    assert x.shape[-1] % block_size == 0
    rows = x.view(-1, x.shape[-1])
    y = row_padded_empty(rows.shape[0], x.shape[-1], row_multiple, FP8_DTYPE, x.device).view(x.shape)
    grid = (triton.cdiv(x.numel(), block_size),)
    s = x.new_empty(*x.size()[:-1], x.size(-1) // block_size, dtype=torch.float32)

    with device_context(x.device):
        compile_time_only_triton_wrap(_fp8_act_quant_kernel)[grid](
            rows,
            y,
            s,
            rows.stride(0),
            x.shape[-1] // block_size,
            BLOCK_SIZE=block_size,
            PADDED_BLOCK=triton.next_power_of_2(block_size),
            AMAX_UPPER_BOUND=amax_upper_bound,
            **pdl_launch_kwargs(),
        )

    return y, s


def prepare_fp8_mx_inputs(
    A,
    input_scale,
    scale_dtype,
    group,
    num_experts=1,
    num_rows=None,
    gather_idx=None,
    expert_start=None,
    expert_ids=None,
    pre_quant_scale=None,
    storage_dtype=FP8_DTYPE,
):
    """Calibrated tensor-FP8 inputs for FP4/MX loops: quantized rows, unit group scales, and calibration.

    Constant unit group scales preserve ordinary FP8 quantization (one calibrated scale per tensor/expert),
    rather than re-quantizing each block as MXFP8. Routed quantization and the sorted copy share one pass.
    BF16 stores FP8-rounded inputs exactly, as well as every finite E2M1 x E4M3 weight-scale product.
    This lets the wide-K weight-upcast GEMM use the same real operands without unit group scales.
    """
    assert input_scale is not None and A.dtype in (torch.bfloat16, torch.float16, torch.float32), (
        "FP4 with ordinary FP8 activations requires raw inputs and a calibrated input_scale"
    )
    assert storage_dtype in (FP8_DTYPE, torch.bfloat16)
    calibration = normalize_global_scale(input_scale, num_experts)
    K = A.shape[-1]
    unit = None if storage_dtype == torch.bfloat16 else torch.empty((1, K // group), device=A.device, dtype=scale_dtype)
    if num_rows is None:
        values = permute_act_cols(
            A.reshape(-1, K),
            None,
            pre_quant_scale,
            quant_scale=calibration,
            unit_scale=unit,
            unit_group=group,
            storage_dtype=storage_dtype,
        )
    else:
        values = permute_routed_rows(
            A,
            None,
            num_rows,
            gather_idx,
            expert_start,
            expert_ids,
            num_experts=num_experts,
            quant_scale=calibration,
            unit_scale=unit,
            unit_group=group,
            pre_quant_scale=pre_quant_scale,
            storage_dtype=storage_dtype,
        )
    # One row, written by the preparation pass, broadcasts across tokens without a full scale grid.
    scales = None if storage_dtype == torch.bfloat16 else unit.expand(values.shape[0], K // group)
    return values.reshape(A.shape) if num_rows is None else values, scales, calibration
