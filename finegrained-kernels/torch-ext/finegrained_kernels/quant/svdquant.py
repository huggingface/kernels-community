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

"""SVDQuant (ModelOpt ``NVFP4_SVD``) activations: the NVFP4 residual quant and the low-rank down projection."""

import torch
import triton
import triton.language as tl

from ..autotune import bayesian_autotune, path_autotune
from ..compat import NVFP4_SCALE_GROUP_K, compile_time_only_triton_wrap, device_context
from .common import store_mx_act_scales, _empty_act_scales
from .mx import mx_act_quant_inline, _launch_act_quant


def _svdquant_pruner(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    configs = [c for c in configs if args["K"] % c.kwargs["BLOCK_K"] == 0]
    # One K tile per split cannot amortize padded MMA setup for a rank-32 decode matvec.
    single_tile_decode = (
        args["M"] == 1
        and args["RANK"] == 32
        and args["Y"] is not None
        and args["K"] <= args["SPLIT_K"] * max((c.kwargs["BLOCK_K"] for c in configs), default=0)
    )
    return [
        c
        for c in configs
        if (c.kwargs["BLOCK_M"] > 1 or args["M"] <= 16)
        and not (c.kwargs["BLOCK_M"] == 1 and c.kwargs["SWAP_AB"])
        and (not single_tile_decode or c.kwargs["BLOCK_M"] == 1)
    ]


@bayesian_autotune(
    [
        triton.Config({"BLOCK_M": bm, "BLOCK_K": bk, "SWAP_AB": swap}, num_warps=w, num_stages=s)
        for bm in (1, 16, 32, 64, 128)
        for bk in (64, 128, 256, 512)
        for w in (4, 8)
        for s in (1, 3, 4)
        for swap in (False, True)
    ],
    ["K", "RANK", "m_bucket", "SPLIT_K", "SWIZZLED"],
    n_trials=100,
    prune_configs_by={"early_config_prune": _svdquant_pruner},
)
@triton.jit
def _svdquant_act_quant_kernel(
    X,
    PreQuantScale,
    GlobalScale,
    LoraA,
    Y,
    S,
    SOut,
    Down,
    Partials,
    M,
    m_bucket,
    stride_x_m,
    stride_x_k,
    stride_la_r,
    stride_la_k,
    K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    RANK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SWIZZLED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWAP_AB: tl.constexpr,
):
    """BF16 LoRA-down with optional fused NVFP4 quantization of the smoothed input."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    split = tl.program_id(1)
    rank = tl.arange(0, triton.next_power_of_2(RANK))
    if SWAP_AB:
        acc = tl.full((triton.next_power_of_2(RANK), BLOCK_M), 0, tl.float32)
    else:
        acc = tl.full((BLOCK_M, triton.next_power_of_2(RANK)), 0, tl.float32)
    if GlobalScale is not None and Y is not None:
        global_scale = tl.load(GlobalScale)
    for kb in range(split, K // BLOCK_K, SPLIT_K):
        cols = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        x = tl.load(X + rows[:, None] * stride_x_m + cols[None, :] * stride_x_k, mask=rows[:, None] < M, other=0)
        if PreQuantScale is not None:
            x = (x.to(tl.float32) * tl.load(PreQuantScale + cols)[None, :]).to(X.dtype.element_ty)
        w = tl.load(
            LoraA + rank[:, None] * stride_la_r + cols[None, :] * stride_la_k, mask=rank[:, None] < RANK, other=0
        )
        if BLOCK_M == 1:
            acc += tl.sum(x.to(tl.float32)[:, None, :] * w.to(tl.float32)[None, :, :], 2)
        elif SWAP_AB:
            acc = tl.dot(w, tl.trans(x), acc)
        else:
            acc = tl.dot(x, tl.trans(w), acc)
        if Y is not None:
            normalized = x.to(tl.float32)
            if GlobalScale is not None:
                normalized /= global_scale
            y, scales = mx_act_quant_inline(normalized, BLOCK_M, BLOCK_K, SCALE_GROUP_K, "nvfp4")
            packed_cols = kb * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
            tl.store(Y + rows[:, None] * (K // 2) + packed_cols[None, :], y, mask=rows[:, None] < M)
            store_mx_act_scales(S, SOut, rows, scales, rows < M, kb, M, K, SCALE_GROUP_K, BLOCK_K, SWIZZLED, "rows")
    if SWAP_AB:
        acc = tl.trans(acc)
    mask = (rows[:, None] < M) & (rank[None, :] < RANK)
    if SPLIT_K == 1:
        tl.store(Down + rows[:, None] * RANK + rank[None, :], acc, mask=mask)
    else:
        tl.store(Partials + (split * M + rows[:, None]) * RANK + rank[None, :], acc, mask=mask)


@triton.jit
def _svdquant_down_reduce_kernel(Partials, Down, M, RANK: tl.constexpr, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    splits = tl.arange(0, triton.next_power_of_2(SPLIT_K))
    parts = tl.load(
        Partials + splits[:, None] * M * RANK + offsets[None, :],
        mask=(splits[:, None] < SPLIT_K) & (offsets[None, :] < M * RANK),
        other=0,
    )
    tl.store(Down + offsets, tl.sum(parts, 0), mask=offsets < M * RANK)


@path_autotune(("fused", "separate"))
def svdquant_act_quant(x, lora_a, pre_quant_scale, global_scale, swizzled):
    """Quantized residual input and BF16 down projection from the same pre-quantized input: one pass that does both,
    or (path tuner, per M bucket) the NVFP4 quant as its own launch, whose tiles need not also suit the down MMA."""
    K, rank = x.shape[-1], lora_a.shape[0]
    x = x.reshape(-1, K)
    M = x.shape[0]
    separate_quant = (
        M > 1
        and svdquant_act_quant.paths.choose((K, rank, M.bit_length(), swizzled, pre_quant_scale is None)) == "separate"
    )
    if separate_quant:
        values, scales = _launch_act_quant(
            x,
            "nvfp4",
            NVFP4_SCALE_GROUP_K,
            torch.float8_e4m3fn,
            swizzled,
            global_scale,
            pre_quant_scale=pre_quant_scale,
        )
    else:
        values = torch.empty(M, K // 2, device=x.device, dtype=torch.int8)
        scales = _empty_act_scales(M, K // NVFP4_SCALE_GROUP_K, swizzled, torch.float8_e4m3fn, x.device)
    split_k = min(32, max(1, triton.cdiv(256, triton.cdiv(M, 32))))
    down = torch.empty(M, rank, device=x.device, dtype=x.dtype) if M > 1 or split_k == 1 else None
    partials = torch.empty(split_k, M, rank, device=x.device, dtype=torch.float32) if split_k > 1 else None
    with device_context(x.device):

        def grid(meta):
            return triton.cdiv(M, meta["BLOCK_M"]), split_k

        compile_time_only_triton_wrap(_svdquant_act_quant_kernel)[grid](
            x,
            pre_quant_scale,
            global_scale,
            lora_a,
            None if separate_quant else values,
            None if separate_quant or swizzled else scales,
            scales if swizzled and not separate_quant else None,
            down,
            partials,
            M,
            int(M).bit_length(),
            x.stride(0),
            x.stride(1),
            lora_a.stride(0),
            lora_a.stride(1),
            K=K,
            SCALE_GROUP_K=NVFP4_SCALE_GROUP_K,
            RANK=rank,
            SPLIT_K=split_k,
            SWIZZLED=swizzled,
        )
        if split_k > 1 and M > 1:
            compile_time_only_triton_wrap(_svdquant_down_reduce_kernel)[(triton.cdiv(M * rank, 128),)](
                partials,
                down,
                M,
                RANK=rank,
                SPLIT_K=split_k,
                BLOCK=128,
            )
    return values, scales, partials if M == 1 and split_k > 1 else down
