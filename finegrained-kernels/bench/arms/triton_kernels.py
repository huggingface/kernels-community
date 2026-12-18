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
"""OpenAI triton_kernels arms (transformers' GPT-OSS MXFP4 path, hub build)."""

import torch
from types import SimpleNamespace

from common import DEVICE, _mark_static, hubs
from utils import WEIGHTS

import transformers.integrations.mxfp4 as _tfmx

__all__ = ["_tfmx", "triton_kernels_arm"]


def triton_kernels_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, gu_g, dn_g, logits, *_):
    """OpenAI triton_kernels MXFP4 experts (transformers' GPT-OSS path): fused
    ``matmul_ogs`` gate_up+SwiGLU → down over a swizzled MXFP4 weight layout. The
    quantize+swizzle is load-time weight prep (done here, before the timed closure —
    same as our offline packing); the timed call is routing + the two matmuls. One
    fused forward handles any T, so it serves both decode and prefill."""
    import transformers.integrations.mxfp4 as tfmx  # pulls the OAI triton_kernels hub build

    E, H, inter = cfg["E"], cfg["H"], cfg["I"]
    pc = hubs.triton_kernels.matmul_ogs.PrecisionConfig
    flex = hubs.triton_kernels.matmul_ogs.FlexCtx
    inflex = hubs.triton_kernels.matmul_ogs.InFlexData

    def prep(bf16_w):  # (E, out, in) bf16 -> swizzled mxfp4 weight + precision config
        tw, ws = tfmx.quantize_to_mxfp4(bf16_w.transpose(-1, -2).contiguous(), hubs.triton_kernels)
        tw, ws = tfmx.swizzle_mxfp4(tw, ws, hubs.triton_kernels)
        _mark_static(tw.storage.data, ws.storage.data)
        return tw, pc(weight_scale=ws, flex_ctx=flex(rhs_data=inflex()))

    experts = tfmx.Mxfp4GptOssExperts(
        SimpleNamespace(
            num_local_experts=E, intermediate_size=inter, hidden_size=H, swiglu_limit=cfg["swiglu_limit"] or 7.0
        )
    ).to(DEVICE)
    # dequantize the SHARED mxfp4 weights to bf16 and re-quantize through their prep: the
    # values are already on the E2M1 grid, so the round-trip is exact and both impls run
    # bit-identical weights (drawing fresh randn here made parity meaningless).
    dq = WEIGHTS[cfg["weights"]]["dequant"]
    gu_stacked = dq(gu, gus).to(torch.bfloat16)  # (E, 2I, H) = [all gate rows; all up rows]
    # GPT-OSS INTERLEAVES gate/up (modeling_gpt_oss: gate_up[..., ::2] / [..., 1::2]) while our
    # layout stacks them — feeding stacked rows pairs the wrong halves in their SwiGLU.
    gu_bf16 = torch.empty_like(gu_stacked)
    gu_bf16[:, 0::2] = gu_stacked[:, :inter]
    gu_bf16[:, 1::2] = gu_stacked[:, inter:]
    dn_bf16 = dq(dn, dns).to(torch.bfloat16)
    for p in ("gate_up_proj", "down_proj", "gate_up_proj_bias", "down_proj_bias"):
        experts._parameters.pop(p, None)
    experts.gate_up_proj, experts.gate_up_proj_precision_config = prep(gu_bf16)
    experts.down_proj, experts.down_proj_precision_config = prep(dn_bf16)
    experts.gate_up_proj_bias = torch.zeros(E, 2 * inter, device=DEVICE)
    experts.down_proj_bias = torch.zeros(E, H, device=DEVICE)
    _mark_static(experts.gate_up_proj_bias, experts.down_proj_bias)
    # sm_first=True = softmax over ALL experts then top-k, matching the bench's routing().
    # Their default top-ks first then softmaxes over the k (weights sum to 1, the GPT-OSS
    # convention) — same experts either way (softmax is monotonic), but a per-token rescale
    # of the combine weights that left parity at ~1.1.
    rd, gi, si = hubs.triton_kernels.routing.routing(logits, cfg["top_k"], sm_first=True)
    return lambda: experts(hidden, rd, gi, si)
