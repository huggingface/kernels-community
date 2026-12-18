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
"""finegrained-kernels arms: the fused and unfused MoE forwards, and the dequantize + BF16 GEMM reference arms."""

import torch

from common import (
    _MX_WEIGHTS,
    _activation_format,
    _can_preswizzle,
    _interleave_gate_up,
    _interleave_rows,
    _mark_static,
    _nvfp4_kwargs,
    _preswizzle_moe_scale,
    _static_act_kwargs,
)
import finegrained_kernels as fgm
from finegrained_kernels.loading.scales import dequant_block_fp8_weight, dequant_mx_weight
from finegrained_kernels.mma import dequantize_int_weight
from utils import INT_BITS

__all__ = ["_fg_dequant", "loadtime_dequant_arm", "moe_fused_arm", "moe_unfused_arm", "runtime_dequant_arm"]


def moe_fused_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, gu_g, dn_g, logits, guz=None, dnz=None):
    """``activation_format`` sets the activation precision; None follows the weight format
    (mxfp4/nvfp4 -> the all-fp4 W4A4 chain, bf16 weights -> unquantized). dsv4 deploys
    W4A8, so it pins activation_format="mxfp8". Under ``PRESWIZZLE`` the MX weight scales are
    pre-swizzled into SWIZZLE_32_4_4 so the forward takes the tcgen05 fast path."""
    fn = fgm.moe_fused_grouped if grouped else fgm.moe_fused_batched
    nvfp4_kw = _nvfp4_kwargs(cfg, hidden, gu, gus, gu_g)  # raw scales: before any preswizzle
    static_kw = _static_act_kwargs(cfg, hidden)
    gu, gus = _interleave_gate_up(gu, gus)  # our kernels read gate|up interleaved
    guz = _interleave_rows(guz)
    if _can_preswizzle(cfg):
        gus = _preswizzle_moe_scale(gus)  # fused gate GEMM reads the interleaved layout
        dns = _preswizzle_moe_scale(dns)
    # derived closure tensors: unmarked, cudagraph trees re-copy them every compiled call
    _mark_static(gu, gus, guz, dns)
    kw = dict(
        act_fn=cfg["act"],
        swiglu_alpha=cfg["swiglu_alpha"],
        swiglu_limit=cfg["swiglu_limit"],
        activation_format=_activation_format(cfg),
        activation_scale_ub=cfg.get("activation_scale_ub"),
        simulate_unfused=True,
        gate_up_proj_weight_global_scale=gu_g,
        down_proj_weight_global_scale=dn_g,
        gate_up_proj_weight_zero_point=guz,
        down_proj_weight_zero_point=dnz,
        **nvfp4_kw,
        **static_kw,
    )
    return lambda: fn(hidden, idx, w, gu, dn, gus, dns, **kw)


def moe_unfused_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, gu_g, dn_g, logits, guz=None, dnz=None):
    fn = fgm.moe.moe_unfused_grouped if grouped else fgm.moe.moe_unfused_batched
    nvfp4_kw = _nvfp4_kwargs(cfg, hidden, gu, gus, gu_g)  # raw scales: before any preswizzle
    static_kw = _static_act_kwargs(cfg, hidden)
    gu, gus = _interleave_gate_up(gu, gus)  # our kernels read gate|up interleaved
    guz = _interleave_rows(guz)
    if _can_preswizzle(cfg):
        # ONE checkpoint layout: gate_up scales are always the gate-interleaved artifact; the
        # unfused plain 2N GEMM reads it via the in-kernel INTERLEAVED_SCALES block remap.
        gus = _preswizzle_moe_scale(gus)
        dns = _preswizzle_moe_scale(dns)
    # derived closure tensors: unmarked, cudagraph trees re-copy them every compiled call
    _mark_static(gu, gus, guz, dns)
    kw = dict(
        act_fn=cfg["act"],
        swiglu_alpha=cfg["swiglu_alpha"],
        swiglu_limit=cfg["swiglu_limit"],
        activation_format=_activation_format(cfg),
        activation_scale_ub=cfg.get("activation_scale_ub"),
        gate_up_proj_weight_global_scale=gu_g,
        down_proj_weight_global_scale=dn_g,
        gate_up_proj_weight_zero_point=guz,
        down_proj_weight_zero_point=dnz,
        **nvfp4_kw,
        **static_kw,
    )
    return lambda: fn(hidden, idx, w, gu, dn, gus, dns, **kw)


def _fg_dequant(cfg, W, Ws, W_g, Wz, K, dtype, expert_start=None, gate=False):
    """The row's weight in the activation ``dtype`` (BF16 or FP16) through our own dequant kernels, the ones the
    weight-only ops stage before their prefill GEMM: FP8 (block / tensor / rowwise) and MX / NVFP4 skip expert planes
    with no routed rows when ``expert_start`` is given, NVFP4's per-expert global applied in the same pass; integer
    words are dequantized whole."""
    fmt = cfg["weights"]
    if fmt in INT_BITS:
        return dequantize_int_weight(W, Ws, K, Wz, dtype=dtype)
    if fmt in _MX_WEIGHTS:
        stacked = W.ndim == 3
        out = dequant_mx_weight(
            W if stacked else W[None], Ws if stacked else Ws[None], dtype, b_global_scale=W_g, expert_start=expert_start
        )
        return out if stacked else out[0]
    return dequant_block_fp8_weight(W, Ws, dtype, gate=gate, expert_start=expert_start)


def _bf16_moe_forward(cfg, grouped, hidden, idx, w):
    """Our fused BF16 MoE forward over interleaved gate|up weights handed in at call time: the GEMM both reference
    arms run (the same op and flags as the finegrained-kernels arm on a BF16 row)."""
    fn = fgm.moe_fused_grouped if grouped else fgm.moe_fused_batched
    kw = dict(
        act_fn=cfg["act"],
        swiglu_alpha=cfg["swiglu_alpha"],
        swiglu_limit=cfg["swiglu_limit"],
        activation_format=None,
        simulate_unfused=True,
    )
    return lambda gu16, dn16: fn(hidden, idx, w, gu16, dn16, None, None, **kw)


def runtime_dequant_arm(
    cfg, grouped, hidden, idx, w, gu, gus, dn, dns, gu_g=None, dn_g=None, _logits=None, guz=None, dnz=None, *_
):
    """Reference: dequantize the routed experts with our dequant kernels every call (straight into the interleaved
    gate|up layout), then our fused BF16 MoE. What a dequantize-at-runtime stack costs at its best."""
    E = cfg["E"]
    gu_i, gus_i = _interleave_gate_up(gu, gus)  # once: the layout our fused kernels read
    guz_i = _interleave_rows(guz)
    _mark_static(gu_i, gus_i, guz_i)
    forward = _bf16_moe_forward(cfg, grouped, hidden, idx, w)

    def run():
        counts = torch.histc(idx.reshape(-1).float(), bins=E, min=0, max=E - 1).to(torch.int32)
        expert_start = torch.cat([counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)])
        return forward(
            _fg_dequant(cfg, gu_i, gus_i, gu_g, guz_i, cfg["H"], hidden.dtype, expert_start, gate=True),
            _fg_dequant(cfg, dn, dns, dn_g, dnz, cfg["I"], hidden.dtype, expert_start),
        )

    return run


def loadtime_dequant_arm(
    cfg, grouped, hidden, idx, w, gu, gus, dn, dns, gu_g=None, dn_g=None, _logits=None, guz=None, dnz=None, *_
):
    """Reference: the weights dequantized once at load (outside the timed call), then our fused BF16 MoE."""
    gu_i, gus_i = _interleave_gate_up(gu, gus)
    gu16 = _fg_dequant(cfg, gu_i, gus_i, gu_g, _interleave_rows(guz), cfg["H"], hidden.dtype, gate=True)
    dn16 = _fg_dequant(cfg, dn, dns, dn_g, dnz, cfg["I"], hidden.dtype)
    _mark_static(gu16, dn16)
    forward = _bf16_moe_forward(cfg, grouped, hidden, idx, w)
    return lambda: forward(gu16, dn16)
