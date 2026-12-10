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
"""PyTorch arms: ``torch.nn.functional.scaled_grouped_mm`` / ``scaled_mm`` and plain-torch baselines."""

import torch
from torch.nn.functional import ScalingType, scaled_mm

from common import _Experts, _activation_format, _glu, _interleave_gate_up, _mark_static, _nvfp4_kwargs
import finegrained_kernels as fgm
from finegrained_kernels.quant import fp8_act_quant_tensor_wide
from arms.fbgemm import _fbgemm_rowwise_grouped, _fbgemm_rowwise_quant
from arms.hf_transformers import grouped_mm_experts_forward

__all__ = ["dequantize_fp8_weight", "rowwise_moe_arm", "torch_arm", "torch_weight_only_arm"]


def _torch_preblock_weight_scale(ws):
    """Block-rearrange a WEIGHT scale ONCE (torchao's SWIZZLE_32_4_4 builder — the exact op+layout
    ``moe_torch_grouped`` feeds ``scaled_grouped_mm``), so the timed forward uses it as-is instead of
    re-running the rearrange every call. A real deployment blocks weight scales offline; leaving it in
    the loop added a per-call kernel to the torch baseline and inflated its latency. Bit-identical
    (same deterministic transform); the activation scale stays per-forward inside ``moe_torch_grouped``
    (it changes each call)."""
    from torchao.prototype.moe_training.kernels.mxfp8 import (  # optional dep: only this arm needs it
        triton_mx_block_rearrange_per_group_3d,
    )

    return triton_mx_block_rearrange_per_group_3d(ws.view(torch.uint8)).view(ws.dtype)  # keep dtype (E4M3=NVFP4)


def torch_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, gu_g, dn_g, *_):
    """torch / cuBLAS reference: ``moe_torch_grouped`` over the PUBLIC ``F.scaled_grouped_mm``
    (two scaled grouped GEMMs + host GLU + weighted reduce) — the quantized-path torch baseline
    (the ``transformers`` grouped_mm arm is the BF16 one). Runs BOTH regimes: it groups routed
    tokens by expert regardless of token count, so decode works too. Weight scales are pre-blocked
    ONCE (``_torch_preblock_weight_scale``) so the timed forward doesn't re-swizzle them each call;
    the per-expert NVFP4 global rides alongside."""
    nvfp4_kw = _nvfp4_kwargs(cfg, hidden, gu, gus, gu_g)
    gu, gus = _interleave_gate_up(gu, gus)  # moe_torch_grouped shares our interleaved convention
    kw = dict(
        act_fn=cfg["act"],
        swiglu_alpha=cfg["swiglu_alpha"],
        swiglu_limit=cfg["swiglu_limit"],
        activation_format=_activation_format(cfg),
        gate_up_proj_weight_global_scale=gu_g,
        down_proj_weight_global_scale=dn_g,
        **nvfp4_kw,
    )
    gus_b, dns_b = _torch_preblock_weight_scale(gus), _torch_preblock_weight_scale(dns)
    _mark_static(gu, gus_b, dns_b)
    return lambda: fgm.moe.moe_torch_grouped(hidden, idx, w, gu, dn, gus_b, dns_b, **kw)


def dequantize_fp8_weight(weight, scale, block):
    """Native dequantization of aligned blocks without materializing repeated scales."""
    if block is None:
        return (weight.float() * scale.float()).to(torch.bfloat16)
    n, k = weight.shape[-2:]
    shape = (*weight.shape[:-2], n // block[0], block[0], k // block[1], block[1])
    values = weight.float().reshape(shape) * scale.float()[..., :, None, :, None]
    return values.reshape(weight.shape).to(torch.bfloat16)


def torch_weight_only_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, *_):
    """Runtime dequantization: selected experts for decode, grouped BF16 GEMMs for prefill."""
    block = cfg["fp8_block"]
    if grouped:

        def run():
            experts = _Experts(cfg, dequantize_fp8_weight(gu, gus, block), dequantize_fp8_weight(dn, dns, block))
            return grouped_mm_experts_forward(experts, hidden, idx, w)
    else:

        def run():
            expert_ids = idx.flatten().long()
            gu_bf16 = dequantize_fp8_weight(gu[expert_ids], gus[expert_ids], block)
            dn_bf16 = dequantize_fp8_weight(dn[expert_ids], dns[expert_ids], block)
            selected = hidden.repeat_interleave(cfg["top_k"], dim=0)
            gate, up = torch.bmm(selected[:, None, :], gu_bf16.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            inter = _glu(gate, up, cfg).to(hidden.dtype)
            down = torch.bmm(inter[:, None, :], dn_bf16.transpose(1, 2)).squeeze(1)
            return (down.view(hidden.shape[0], cfg["top_k"], -1) * w[..., None]).sum(1).to(hidden.dtype)

    return run


def rowwise_moe_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, *_, fbgemm=False):
    """Native rowwise GEMMs, with sort/GLU/scatter included in the forward.

    Torch uses the shared Triton activation quantizer; FBGEMM uses its own per-row quantizer.
    Both consume the same FP8 weights and per-output-channel scales without dequantizing them.
    Torch 2.13's grouped rowwise kernel targets Hopper, so use its dense op per active expert.
    Slice bounds are prepared once for this benchmark's fixed routing; no host sync is timed.
    """
    gus, dns = gus.squeeze(-1).contiguous(), dns.squeeze(-1).contiguous()
    upper_bound = cfg["activation_scale_ub"]
    scale_ub = torch.tensor([upper_bound], device=hidden.device)
    _mark_static(gus, dns, scale_ub)
    slices = []
    if not fbgemm:
        start = 0
        for expert, count in enumerate(torch.bincount(idx.flatten().long(), minlength=cfg["E"]).tolist()):
            if count:
                slices.append((expert, start, start + count))
            start += count

    def mm(a, weight, scale, counts):
        if fbgemm:
            aq, a_scale = _fbgemm_rowwise_quant(a, scale_ub=scale_ub)
            return _fbgemm_rowwise_grouped(aq, weight, a_scale, scale, counts)
        aq, a_scale = fp8_act_quant_tensor_wide(a, a.shape[-1], amax_upper_bound=upper_bound)
        outputs = [
            scaled_mm(
                aq[start:end],
                weight[expert].t(),
                a_scale[start:end].reshape(-1, 1),
                ScalingType.RowWise,
                scale[expert].unsqueeze(0),
                ScalingType.RowWise,
                output_dtype=hidden.dtype,
                use_fast_accum=True,
            )
            for expert, start, end in slices
        ]
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)

    def run():
        experts, order = torch.sort(idx.reshape(-1))
        counts = (
            torch.histc(experts.float(), bins=cfg["E"], min=0, max=cfg["E"] - 1).to(torch.int64) if fbgemm else None
        )
        tokens = order // cfg["top_k"]
        gate_up = mm(hidden[tokens], gu, gus, counts)
        gate, up = gate_up.chunk(2, dim=-1)
        inter = _glu(gate, up, cfg).to(hidden.dtype)
        down = mm(inter, dn, dns, counts)
        weighted = down * w.reshape(-1)[order, None].to(down.dtype)
        return torch.zeros_like(hidden).index_add_(0, tokens, weighted)

    return run
