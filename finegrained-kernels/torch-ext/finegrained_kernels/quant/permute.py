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

"""Activation passes of the act-order and AWQ recipes: K-order gather, input scales and calibrated quant in one
launch."""

import torch
import triton
import triton.language as tl

from ..formats import global_scale_stride
from ..compat import FP8_DTYPE, MX_SCALE_GROUP_K, compile_time_only_triton_wrap, device_context, is_sm10x
from .common import quantize_calibrated_act


@triton.jit
def _store_unit_scales(UnitScale, K, BLOCK_K: tl.constexpr, UNIT_GROUP: tl.constexpr):
    """Row-0 programs write their column span's unit group scales (UE8M0 127, else 1.0)."""
    if tl.program_id(0) == 0:
        group = tl.program_id(1) * (BLOCK_K // UNIT_GROUP) + tl.arange(0, BLOCK_K // UNIT_GROUP)
        tl.store(
            UnitScale + group, 127 if UnitScale.dtype.element_ty == tl.uint8 else 1.0, mask=group < K // UNIT_GROUP
        )


@triton.jit
def _permute_cols_kernel(
    X,
    Perm,
    Scale,
    QuantScale,
    UnitScale,
    Out,
    M,
    K,
    stride_x_m,
    stride_o_m,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    UNIT_GROUP: tl.constexpr,
):
    """Gather original input columns and optionally apply their AWQ scales in the same pass."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (rows < M)[:, None] & (cols < K)[None, :]
    src = cols if Perm is None else tl.load(Perm + cols, mask=cols < K, other=0)
    rows64 = rows[:, None].to(tl.int64)
    vals = tl.load(X + rows64 * stride_x_m + src[None, :], mask=mask, other=0)
    if Scale is not None:
        vals = (vals.to(tl.float32) * tl.load(Scale + src, mask=cols < K, other=0)[None, :]).to(X.dtype.element_ty)
    if QuantScale is not None:
        vals = quantize_calibrated_act(vals, tl.load(QuantScale), Out.dtype.element_ty)
    tl.store(Out + rows64 * stride_o_m + cols[None, :], vals, mask=mask)
    if UnitScale is not None:
        _store_unit_scales(UnitScale, K, BLOCK_K, UNIT_GROUP)


def _check_pre_quant_scale(pre_quant_scale: torch.Tensor, x: torch.Tensor, shapes: tuple) -> None:
    """AWQ input scales: contiguous, shaped as one of ``shapes``, on the activation's device and dtype."""
    assert pre_quant_scale.shape in shapes and pre_quant_scale.is_contiguous(), (
        f"pre_quant_scale must be contiguous, one of {shapes}"
    )
    assert pre_quant_scale.device == x.device and pre_quant_scale.dtype == x.dtype, (
        "pre_quant_scale must match the activation device and dtype"
    )


def permute_act_cols(
    x: torch.Tensor,
    perm: torch.Tensor | None,
    pre_quant_scale: torch.Tensor | None = None,
    quant_scale: torch.Tensor | None = None,
    quant_dtype: torch.dtype = FP8_DTYPE,
    unit_scale: torch.Tensor | None = None,
    unit_group: int = MX_SCALE_GROUP_K,
    storage_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """``x[..., perm]`` for an act-order weight's K order (``b_perm``), one launch: the activation the natural-order
    kernels (TMA arms included) then read. ``pre_quant_scale`` optionally multiplies the original columns
    before permutation, rounded in the activation dtype; ``perm=None`` only applies the transform."""
    K = x.shape[-1]
    if pre_quant_scale is not None:
        _check_pre_quant_scale(pre_quant_scale, x, ((K,),))
    x2 = x.reshape(-1, K)
    out = torch.empty_like(x2, dtype=(storage_dtype or quant_dtype) if quant_scale is not None else x.dtype)
    M = x2.shape[0]
    # one row per program; a long column span per program once rows are many (B200, K=12288: M=1 1.4 vs 2.3us at
    # 512 vs 4096 columns, M=2048 73.0 vs 46.7us)
    block_k = min(512 if M <= 64 else 4096, triton.next_power_of_2(K))
    with device_context(x.device):
        compile_time_only_triton_wrap(_permute_cols_kernel)[(M, triton.cdiv(K, block_k))](
            x2,
            perm,
            pre_quant_scale,
            quant_scale,
            unit_scale,
            out,
            M,
            K,
            x2.stride(0),
            out.stride(0),
            BLOCK_M=1,
            BLOCK_K=block_k,
            UNIT_GROUP=unit_group,
            num_warps=4,
        )
    return out.view(x.shape)


@triton.jit
def _permute_routed_rows_kernel(
    X,
    Perm,
    Scale,
    QuantScale,
    UnitScale,
    GatherIdx,
    ExpertStart,
    ExpertIds,
    Out,
    K,
    stride_x_m,
    stride_perm_e,
    stride_scale_e,
    stride_quant_e,
    num_experts,
    NUM_EXPERTS_POW2: tl.constexpr,
    BLOCK_K: tl.constexpr,
    UNIT_GROUP: tl.constexpr,
):
    """``Out[s, j] = X[src(s), Perm[e(s), j]]`` over one ``BLOCK_K`` column span of routed row ``s``: ``src`` from
    ``GatherIdx`` (None: ``s``), the expert from ``ExpertIds`` (batched) or the sorted ranges of ``ExpertStart``
    (grouped). An EP-sentinel row (off-rank expert) is left unwritten, as the GEMM leaves its output."""
    s = tl.program_id(0)
    if UnitScale is not None:
        _store_unit_scales(UnitScale, K, BLOCK_K, UNIT_GROUP)
    if ExpertIds is not None:
        e = tl.load(ExpertIds + s)
    else:
        ends = tl.load(
            ExpertStart + 1 + tl.arange(0, NUM_EXPERTS_POW2),
            mask=tl.arange(0, NUM_EXPERTS_POW2) < num_experts,
            other=2**31 - 1,
        )
        e = tl.sum((ends <= s).to(tl.int32))
    if (e >= 0) & (e < num_experts):
        src = s if GatherIdx is None else tl.load(GatherIdx + s)
        cols = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = cols < K
        idx = cols if Perm is None else tl.load(Perm + e.to(tl.int64) * stride_perm_e + cols, mask=mask, other=0)
        vals = tl.load(X + src.to(tl.int64) * stride_x_m + idx, mask=mask)
        if Scale is not None:
            scale = tl.load(Scale + e.to(tl.int64) * stride_scale_e + idx, mask=mask, other=0)
            vals = (vals.to(tl.float32) * scale).to(X.dtype.element_ty)
        if QuantScale is not None:
            denom = tl.load(QuantScale + e * stride_quant_e)
            vals = quantize_calibrated_act(vals, denom, Out.dtype.element_ty)
        tl.store(Out + s.to(tl.int64) * K + cols, vals, mask=mask)


def permute_routed_rows(
    x: torch.Tensor,
    perm: torch.Tensor | None,
    num_rows: int,
    gather_idx: torch.Tensor | None = None,
    expert_start: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    pre_quant_scale: torch.Tensor | None = None,
    num_experts: int | None = None,
    quant_scale: torch.Tensor | None = None,
    quant_dtype: torch.dtype = FP8_DTYPE,
    unit_scale: torch.Tensor | None = None,
    unit_group: int = MX_SCALE_GROUP_K,
    storage_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """The ``num_rows`` routed activation rows, each read from ``x`` (through ``gather_idx``) in its expert's
    act-order K order, ``perm`` ``(E, K)``: ``out[s] = x[gather_idx[s], perm[expert(s)]]`` with the expert from
    ``expert_ids`` (batched) or ``expert_start``'s sorted ranges (grouped). One launch; the routed GEMMs then read
    contiguous natural-order rows. ``pre_quant_scale`` additionally multiplies each original column by
    its shared or per-expert AWQ input scale, rounded in the activation dtype; ``perm=None`` retains K order."""
    K = x.shape[-1]
    out = x.new_empty(num_rows, K, dtype=(storage_dtype or quant_dtype) if quant_scale is not None else x.dtype)
    if num_experts is None:
        num_experts = perm.shape[0]
    stride_scale_e = 0
    if pre_quant_scale is not None:
        _check_pre_quant_scale(pre_quant_scale, x, ((K,), (1, K), (num_experts, K)))
        stride_scale_e = K if pre_quant_scale.numel() > K else 0
    block_k = min(512, triton.next_power_of_2(K))
    num_warps = 4
    if num_rows > 64 and is_sm10x():
        block_k = min(4096 if perm is not None else 2048, triton.next_power_of_2(K))
        num_warps = 2 if block_k > 2048 else 1
    with device_context(x.device):
        compile_time_only_triton_wrap(_permute_routed_rows_kernel)[(num_rows, triton.cdiv(K, block_k))](
            x,
            perm,
            pre_quant_scale,
            quant_scale,
            unit_scale,
            gather_idx,
            expert_start,
            expert_ids,
            out,
            K,
            x.stride(0),
            perm.stride(0) if perm is not None else 0,
            stride_scale_e,
            global_scale_stride(quant_scale),
            num_experts,
            NUM_EXPERTS_POW2=triton.next_power_of_2(num_experts),
            BLOCK_K=block_k,
            UNIT_GROUP=unit_group,
            num_warps=num_warps,
        )
    return out
