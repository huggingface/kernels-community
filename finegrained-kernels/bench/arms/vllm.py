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
"""vLLM arms: triton ``fused_moe``, Marlin MoE and linear, CUTLASS dense GEMMs."""

import os
import sys
import torch

from common import _FP4_RANGE, _HERE, _bf16_weight, _interleave_rows, _mark_static, _static_act_kwargs, _trtllm_fp4_pad

__all__ = [
    "_vllm_group_quant",
    "_vllm_linear_arm",
    "_vllm_scaled_mm",
    "_vllm_swigluoai",
    "_vllm_tensor_quant",
    "apply_fp8_marlin_linear",
    "fused_marlin_moe",
    "marlin_moe_arm",
    "marlin_weight_only_arm",
    "prepare_fp8_layer_for_marlin",
    "vllm_fused_experts",
    "vllm_moe_arm",
]

# imported by name elsewhere, so defined even where the import guards below fail
_vllm_group_quant = None
_vllm_scaled_mm = None
_vllm_tensor_quant = None
prepare_fp8_layer_for_marlin = None

# vLLM's triton fused-MoE kernel — its bf16 serving path (DeepGEMM/CUTLASS/FlashInfer are its
# quantized backends). The installed vLLM package is optional; the arm is enlisted only
# when it resolves. Tuned tile configs for the roster's shapes ship in bench/vllm_configs — vLLM has
# no B200 bf16 JSONs for them and would silently fall back to heuristic defaults (measured
# 12-23% slow at prefill).
os.environ.setdefault("VLLM_TUNED_CONFIG_FOLDER", os.path.join(_HERE, "vllm_configs"))
sys.path.insert(0, os.path.expanduser("~/vllm"))
try:
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts as vllm_fused_experts  # noqa: E402
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation as _VllmAct  # noqa: E402
    from vllm.model_executor.layers.fused_moe.config import fp8_w8a8_moe_quant_config as _vllm_fp8_qc  # noqa: E402
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (  # noqa: E402
        per_token_group_quant_fp8 as _vllm_group_quant,
    )
    from vllm._custom_ops import scaled_fp8_quant as _vllm_tensor_quant  # noqa: E402
    from vllm._custom_ops import cutlass_scaled_mm as _vllm_scaled_mm  # noqa: E402
    from vllm._custom_ops import cutlass_scaled_fp4_mm as _vllm_fp4_mm  # noqa: E402
    from vllm._custom_ops import scaled_fp4_quant as _vllm_fp4_quant  # noqa: E402
except ImportError:
    vllm_fused_experts = None

try:
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe  # noqa: E402
    from vllm.scalar_type import scalar_types  # noqa: E402
except ImportError:
    fused_marlin_moe = None

try:
    from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new  # noqa: E402
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (  # noqa: E402
        prepare_moe_mxfp4_layer_for_marlin,
    )
except ImportError:
    prepare_moe_mxfp4_layer_for_marlin = None

try:
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (  # noqa: E402
        apply_fp8_marlin_linear,
        prepare_fp8_layer_for_marlin,
        prepare_fp8_moe_layer_for_marlin,
    )
except ImportError:
    apply_fp8_marlin_linear = None


def marlin_weight_only_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, *_):
    layer = torch.nn.Module()
    layer.num_experts, layer.hidden_size = cfg["E"], cfg["H"]
    layer.intermediate_size_per_partition = cfg["I"]
    layer.weight_block_size, layer.orig_dtype = cfg["fp8_block"], hidden.dtype
    layer.w13_weight = torch.nn.Parameter(gu, requires_grad=False)
    gu, dn, gus, dns = prepare_fp8_moe_layer_for_marlin(layer, gu, dn, gus, dns)
    _mark_static(gu, dn, gus, dns, layer.workspace)
    return lambda: fused_marlin_moe(
        hidden,
        gu,
        dn,
        None,
        None,
        gus,
        dns,
        w,
        idx,
        scalar_types.float8_e4m3fn.id,
        workspace=layer.workspace,
    )


def vllm_moe_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, *_):
    """vLLM triton fused-MoE — the kernel its serving path runs for bf16, for
    block-fp8 W8A8 (the DeepSeek scheme; dynamic per-token-group act quant inside) and for
    per-tensor W8A8 against calibrated scales (the static scheme Mistral-4 ships),
    tuned tiles from bench/vllm_configs. UE8M0 weight scales ride as fp32 (same values —
    vLLM stores block scales fp32). Plain SwiGLU only: the functional API doesn't thread
    clamp_limit/alpha (vLLM's class-based serving path takes them from the quant config).
    MX/NVFP4 rows are out of reach here: the functional API refuses ocp_mx_scheme
    (emulation-only); vLLM's native paths are its class-based FlashInfer/CUTLASS/Marlin
    backends, each with its own weight interleaving."""
    tki = idx.to(torch.int32)
    tkw = w.to(torch.float32)
    act = _VllmAct.SILU
    if _vllm_swigluoai(cfg):
        # GPT-OSS's clamped SwiGLU is vLLM's swigluoai (alpha 1.702, limit 7 fixed), which reads
        # gate|up interleaved; bf16 rows only (no scale grid to reorder)
        assert cfg["weights"] == "bf16"
        act, gu = _VllmAct.SWIGLUOAI, _interleave_rows(gu)
        _mark_static(gu)
    qc = None
    if cfg["weights"] == "fp8_rowwise":
        qc = _vllm_fp8_qc(w1_scale=gus, w2_scale=dns, per_act_token_quant=True, per_out_ch_quant=True)
    elif cfg["fp8_block"] is not None:
        qc = _vllm_fp8_qc(w1_scale=gus.float(), w2_scale=dns.float(), block_shape=list(cfg["fp8_block"]))
    elif cfg.get("static"):
        # per-tensor W8A8 against CALIBRATED activation scales: no block_shape, no per-token
        # quant. vLLM takes ONE activation scale per projection, so the row's per-expert scales
        # collapse to their max — a scale only sets the quantization grid, and this row's are
        # one calibrated value held per expert anyway.
        a = _static_act_kwargs(cfg, hidden)
        qc = _vllm_fp8_qc(
            w1_scale=gus.reshape(cfg["E"]).float(),
            w2_scale=dns.reshape(cfg["E"]).float(),
            a1_scale=a["gate_up_proj_activation_scale"].max().reshape(1).float(),
            a2_scale=a["down_proj_activation_scale"].max().reshape(1).float(),
            per_act_token_quant=False,
            block_shape=None,
        )
    if qc is not None:
        _mark_static(qc.w1_scale, qc.w2_scale, qc.a1_scale, qc.a2_scale)
    return lambda: vllm_fused_experts(hidden, gu, dn, tkw, tki, activation=act, quant_config=qc)


def _vllm_swigluoai(cfg):
    """The row's activation is GPT-OSS's clamped SwiGLU, which vLLM implements as swigluoai."""
    return (cfg["swiglu_alpha"], cfg["swiglu_limit"]) == (1.702, 7.0)


def marlin_moe_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, *_):
    return _marlin_mxfp4_moe_arm(cfg, hidden, idx, w, gu, gus, dn, dns)


def _marlin_mxfp4_moe_arm(cfg, hidden, idx, w, gu, gus, dn, dns):
    """vLLM's MXFP4 Marlin MoE (its GPT-OSS backend on GPUs without the TRT-LLM kernels), prepared
    by vLLM's own prepare_moe_mxfp4_layer_for_marlin from the checkpoint's interleaved gate|up, with
    the GPT-OSS clamped SwiGLU as vLLM's swigluoai. Padded the way vLLM pads it for this backend
    (intermediate to 128, hidden to 256: mxfp4_round_up_hidden_size_and_intermediate_size); zero
    fp4 bytes and zero scale bytes decode to 0, so the padded lanes contribute nothing."""
    assert _vllm_swigluoai(cfg)
    H, inter = cfg["H"], cfg["I"]
    Hp, Ip = -(-H // 256) * 256, -(-inter // 128) * 128
    w13 = _interleave_rows(_trtllm_fp4_pad(gu.view(torch.uint8), 2 * Ip, Hp // 2, True))
    w13s = _interleave_rows(_trtllm_fp4_pad(gus.view(torch.uint8), 2 * Ip, Hp // 32, True))
    w2 = _trtllm_fp4_pad(dn.view(torch.uint8), Hp, Ip // 2, False)
    w2s = _trtllm_fp4_pad(dns.view(torch.uint8), Hp, Ip // 32, False)
    layer = torch.nn.Module()
    layer.params_dtype = hidden.dtype
    w13, w2, s13, s2, _, _ = prepare_moe_mxfp4_layer_for_marlin(layer, w13, w2, w13s, w2s, None, None)
    workspace = marlin_make_workspace_new(hidden.device, 4)
    _mark_static(w13, w2, s13, s2, workspace)

    def run():
        x = torch.nn.functional.pad(hidden, (0, Hp - H)) if Hp != H else hidden
        out = fused_marlin_moe(
            x,
            w13,
            w2,
            None,
            None,
            s13,
            s2,
            w,
            idx,
            scalar_types.float4_e2m1f.id,
            activation=_VllmAct.SWIGLUOAI,
            workspace=workspace,
        )
        return out[:, :H] if Hp != H else out

    return run


def _vllm_linear_arm(cfg, x, W, Ws, W_g, act_scale):
    """vLLM's dense CUTLASS GEMMs, as its linear methods call them: block FP8 (per-token-group act
    quant, column-major scales; fp32 block scales read as stored), per-tensor static FP8 against the
    calibrated scale, and NVFP4 W4A4 (its own quantizer and swizzled scales, alpha = 1 / globals)."""
    if cfg["weights"] == "nvfp4":
        w_gs = (_FP4_RANGE / _bf16_weight(cfg, W, Ws, W_g).float().abs().amax()).reshape(1)
        wq, wsf = _vllm_fp4_quant(_bf16_weight(cfg, W, Ws, W_g), w_gs)
        _mark_static(wq, wsf, w_gs)

        def run():
            a_gs = (_FP4_RANGE / x.float().abs().amax()).reshape(1)
            aq, asf = _vllm_fp4_quant(x, a_gs)
            return _vllm_fp4_mm(aq, wq, asf, wsf, 1.0 / (a_gs * w_gs), x.dtype)

        return run
    if cfg.get("static"):
        w_t, w_s = W.t(), Ws.reshape(1).float()
        _mark_static(w_t, w_s)

        def run():
            aq, a_s = _vllm_tensor_quant(x, act_scale)
            return _vllm_scaled_mm(aq, w_t, a_s, w_s, x.dtype)

        return run
    w_t, w_s = W.t(), Ws.float().t()
    _mark_static(w_t, w_s)

    def run():
        aq, a_s = _vllm_group_quant(x, cfg["block"][1], column_major_scales=True)
        return _vllm_scaled_mm(aq, w_t, a_s, w_s, x.dtype)

    return run
