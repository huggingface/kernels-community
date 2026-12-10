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
"""humming arms (vllm-project/humming, behind vLLM's Humming linear and MoE backends)."""

import json
import os
import sys
import torch

from common import DEVICE, _activation_format, _dequant_weight, _interleave_rows, _mark_static, _static_act_kwargs
from utils import INT_BITS
from arms.vllm import _vllm_swigluoai

__all__ = ["_humming", "_humming_linear_arm", "humming_moe_arm"]

# vllm-project/humming: the JIT GEMM library behind vLLM's Humming linear and MoE backends (any
# <=8-bit weight against BF16/FP16/FP8 activations; FP4 activations are SM120+ only). Loaded from
# a source checkout named by HUMMING_SRC, never pip-installed into this venv; unset, or a failing
# import, drops the arm. Its MoE path runs the way vLLM's HummingIndexedExperts does: vLLM's
# moe_align_block_size, two indexed GEMMs, vLLM's activation op and moe_fused_mul_sum.
# Its JIT reads HUMMING_CACHE_DIR / HUMMING_TMP_DIR (default ~/.humming) and needs a CUDA 13
# toolkit for NVRTC/nvcc (CUDA_PATH may name it while CUDA_HOME stays at 12.9 for the other arms).
_humming = None
if os.environ.get("HUMMING_SRC"):
    sys.path.insert(0, os.environ["HUMMING_SRC"])
    try:
        from humming.config import GemmType as _HummingGemmType  # noqa: E402
        from humming.layer import HummingLayer as _HummingLayer  # noqa: E402
        from humming.schema import HummingWeightSchema as _HummingWeightSchema  # noqa: E402
        from humming.tune import get_heuristics_config as _humming_heuristics  # noqa: E402
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (  # noqa: E402
            moe_align_block_size as _vllm_moe_align,
        )
        from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import (  # noqa: E402
            moe_fused_mul_sum as _vllm_moe_mul_sum,
        )

        _humming = True
    except Exception as e:
        print(f"[bench] humming unavailable ({type(e).__name__}: {str(e)[:90]}); its arm is skipped")


_HUMMING_F8 = "float8e4m3"
_HUMMING_MX = {"group_size": 32, "scale_dtype": "float8e8m0"}


def _humming_configs(cfg):
    """The row's recipe in humming's own schema, ``(weight_config, input_config)``; None where it
    has no path on SM100 (NVFP4 and MXFP4 W4A4 need FP4 activations, SM120+ only)."""
    w, act = cfg["weights"], _activation_format(cfg)
    if w in INT_BITS:
        sign = "uint" if cfg["asymmetric"] else "int"
        wc = {"dtype": f"{sign}{INT_BITS[w]}", "group_size": cfg["group"], "has_zero_point": cfg["asymmetric"]}
    elif w in ("fp8_128x128", "fp8_128x128_ue8m0"):
        wc = {"dtype": _HUMMING_F8, "group_size": 128, "group_size_n": 128}
    elif w == "fp8_tensor":
        wc = {"dtype": _HUMMING_F8, "scale_type": "tensor"}
    elif w == "fp8_rowwise":
        wc = {"dtype": _HUMMING_F8}  # group 0: one scale per output channel
    elif w == "mxfp8" or (w == "mxfp4" and act in ("bf16", "mxfp8")):
        wc = {"dtype": _HUMMING_F8 if w == "mxfp8" else "float4e2m1", **_HUMMING_MX}
    else:
        return None
    if act == "bf16":
        return wc, None
    if cfg.get("static"):
        return wc, {"dtype": _HUMMING_F8, "quant_mode": "static_tensor"}
    if w == "fp8_rowwise":
        return wc, {"dtype": _HUMMING_F8}  # dynamic per token
    if w in ("mxfp8", "mxfp4"):
        return wc, {"dtype": _HUMMING_F8, **_HUMMING_MX}
    return wc, {"dtype": _HUMMING_F8, "group_size": 128}  # block FP8: dynamic 1x128 groups


def _humming_layer(cfg, dtype, n, k, slabs, experts=None, interleave=False, act_scale=None):
    """A transformed HummingLayer quantized by humming from the dequantized checkpoint. ``slabs``
    yields fp32 weight chunks (all experts in a few chunks, so the BF16 copy of a 256-expert
    stack is never materialized at once). Offline: nothing here is timed."""
    wc, ic = _humming_configs(cfg)
    layer = _HummingLayer(
        shape_n=n,
        shape_k=k,
        weight_config=dict(wc),
        input_config=dict(ic) if ic else None,
        num_experts=experts,
        torch_dtype=dtype,
    ).to(DEVICE)
    if experts is None:  # one dense matrix: humming's own quantization path
        layer.load_from_unquantized(next(iter(slabs)).to(dtype))
    else:
        parts = []
        for slab in slabs:
            slab = slab.to(dtype)
            parts.append(
                _HummingWeightSchema.quant_tensor(
                    _interleave_rows(slab) if interleave else slab, layer.weight_schema, dtype
                )
            )
            del slab
        layer.load_from_tensors({name: torch.cat([p[name] for p in parts]) for name in parts[0]})
        del parts
    if act_scale is not None:
        layer.input_scale.data.fill_(float(act_scale))
    layer.transform()
    _mark_static(*layer.parameters(), *layer.buffers())
    return layer


_HUMMING_MOE = {}  # one problem's prepared stack, shared by every routing bank and both regimes


def humming_moe_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, gu_g, dn_g, logits, guz=None, dnz=None):
    """vLLM's Humming MoE (HummingIndexedExperts) on humming's own quantization of the dequantized
    experts: moe_align_block_size + gate|up indexed GEMM + vLLM activation + down indexed GEMM +
    moe_fused_mul_sum, routing metadata built inside the timed call like every arm's own routing.
    Each GEMM takes its M tile from its own heuristics, and the two can disagree (measured w13
    M=136 vs w2 M=152 at 2048 routed rows), so the down GEMM gets its own alignment when they do;
    sharing the gate|up one (as vLLM does) returns garbage."""
    E, H, inter, top_k = cfg["E"], cfg["H"], cfg["I"], cfg["top_k"]
    swiglu = _vllm_swigluoai(cfg)
    static = _static_act_kwargs(cfg, hidden)
    act_scale = static["gate_up_proj_activation_scale"][0].item() if static else None
    key = (gu.data_ptr(), dn.data_ptr(), act_scale)
    if key not in _HUMMING_MOE:
        _HUMMING_MOE.clear()
        chunk = 16

        def slabs(W, Ws, W_g, Wz):
            for e in range(0, E, chunk):
                s = slice(e, e + chunk)
                yield _dequant_weight(cfg, W[s], Ws[s], None if W_g is None else W_g[s], None if Wz is None else Wz[s])

        l1 = _humming_layer(
            cfg, hidden.dtype, 2 * inter, H, slabs(gu, gus, gu_g, guz), E, interleave=swiglu, act_scale=act_scale
        )
        l2 = _humming_layer(cfg, hidden.dtype, H, inter, slabs(dn, dns, dn_g, dnz), E, act_scale=act_scale)
        _HUMMING_MOE[key] = (l1, l2)
    l1, l2 = _HUMMING_MOE[key]
    T = hidden.shape[0]
    routed = T * top_k
    tuning = [
        _humming_heuristics(layer_config=layer.humming_config, gemm_type=_HummingGemmType.INDEXED) for layer in (l1, l2)
    ]
    bs1, bs2 = (next(c["block_shape"][0] for lo, hi, c in tc if lo < routed <= hi) for tc in tuning)
    tc1, tc2 = (json.dumps(tc) for tc in tuning)
    compute = json.dumps({"gemm_type": _HummingGemmType.INDEXED.value})
    act = torch.ops._C.swigluoai_and_mul if swiglu else torch.ops._C.silu_and_mul
    tkw = w.to(torch.float32)
    _mark_static(tkw)

    def run():
        sid, eid, ntp = _vllm_moe_align(idx, bs1, E)
        meta = dict(sorted_ids=sid, expert_ids=eid, num_tokens_padded=ntp, compute_config=compute, valid_shape_m=routed)
        gate_up = l1(hidden, top_k=top_k, tuning_config=tc1, **meta)
        a = torch.empty(routed, inter, device=hidden.device, dtype=hidden.dtype)
        act(a, gate_up)
        if bs2 != bs1:
            sid, eid, ntp = _vllm_moe_align(idx, bs2, E)
            meta.update(sorted_ids=sid, expert_ids=eid, num_tokens_padded=ntp)
        down = l2(a, top_k=1, tuning_config=tc2, **meta)
        out = torch.empty_like(hidden)
        _vllm_moe_mul_sum(inputs=down.view(T, top_k, H), topk_weights=tkw, topk_ids=idx, expert_map=None, outputs=out)
        return out

    return run


def _humming_linear_arm(cfg, x, W, Ws, W_g, Wz, act_scale):
    """Humming's dense GEMM on its own quantization of the dequantized weight; activation quant
    (dynamic, or against the row's calibrated scale) runs inside its forward."""
    N, K = cfg["N"], cfg["K"]
    layer = _humming_layer(
        cfg,
        x.dtype,
        N,
        K,
        [_dequant_weight(cfg, W, Ws, W_g, Wz).reshape(N, K)],
        act_scale=None if act_scale is None else act_scale.item(),
    )
    return lambda: layer(x)
