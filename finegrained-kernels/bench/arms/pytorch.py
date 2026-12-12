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

from common import _activation_format, _interleave_gate_up, _mark_static, _nvfp4_kwargs
import finegrained_kernels as fgm

__all__ = ["torch_arm"]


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
