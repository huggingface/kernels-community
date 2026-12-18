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

from common import (
    _FP4_RANGE,
    _HERE,
    _bf16_weight,
    _integer_values,
    _interleave_rows,
    _mark_static,
    _static_act_kwargs,
    _trtllm_fp4_pad,
)
from utils import INT_BITS

__all__ = [
    "_exllama_weight",
    "_marlin_type",
    "_marlin_weight",
    "_vllm_group_quant",
    "_vllm_linear_arm",
    "_vllm_scaled_mm",
    "_vllm_swigluoai",
    "_vllm_tensor_quant",
    "apply_fp8_marlin_linear",
    "apply_gptq_marlin_linear",
    "fused_marlin_moe",
    "gptq_gemm",
    "marlin_make_workspace_new",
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
marlin_make_workspace_new = None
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

# vLLM's production GPTQ/AWQ Marlin path; repacking is load-time work.
try:
    from vllm._custom_ops import gptq_marlin_repack
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        apply_gptq_marlin_linear,
        marlin_make_workspace_new,
        marlin_permute_scales,
        marlin_zero_points,
    )
except ImportError:
    apply_gptq_marlin_linear = None

# vLLM's ExLlama-derived GPTQ backend (its own ExllamaLinearKernel path).
try:
    from vllm._custom_ops import gptq_gemm, gptq_shuffle
except ImportError:
    gptq_gemm = None


def _gptq_words(weight, bits):
    q = _integer_values(weight, bits).t().contiguous()  # K, N
    k, n = q.shape
    vpw = 32 // bits
    shifts = bits * torch.arange(vpw, device=q.device, dtype=torch.int32)
    return (q.reshape(k // vpw, vpw, n) << shifts[None, :, None]).sum(1, dtype=torch.int32)


def _marlin_weight(cfg, weight, scale, zero):
    """Same values/scales/zero points in Marlin's layout; no CPU reference packer."""
    bits = INT_BITS[cfg["weights"]]
    gptq = _gptq_words(weight, bits)
    k, n = gptq.shape[0] * (32 // bits), gptq.shape[1]
    empty = torch.empty(0, device=weight.device, dtype=torch.int32)
    packed = gptq_marlin_repack(gptq, empty, k, n, bits)
    scales = marlin_permute_scales(scale.t().contiguous(), k, n, cfg["group"])
    zeros = empty if zero is None else marlin_zero_points(zero.t().int().contiguous(), k // cfg["group"], n, bits)
    return packed, scales, zeros


def _exllama_weight(cfg, weight, scale):
    """The serving backend's offline shuffle and GPTQ-v1 (zero minus one) metadata."""
    bits = INT_BITS[cfg["weights"]]
    assert not cfg["asymmetric"] and scale.dtype == torch.float16
    packed = _gptq_words(weight, bits)
    groups, n = scale.shape[-1], scale.shape[-2]
    vpw = 32 // bits
    zero = (1 << (bits - 1)) - 1
    word = sum(zero << (bits * j) for j in range(vpw))
    zeros = torch.full((groups, n // vpw), word, dtype=torch.int32, device=weight.device)
    empty = torch.empty(0, device=weight.device, dtype=torch.int32)
    gptq_shuffle(packed, empty, bits)
    return packed, zeros, scale.t().contiguous(), empty


def _marlin_type(cfg):
    assert cfg["weights"] in ("int4", "int8") and (not cfg["asymmetric"] or cfg["weights"] == "int4")
    return (
        scalar_types.uint4
        if cfg["asymmetric"]
        else scalar_types.uint4b8
        if cfg["weights"] == "int4"
        else scalar_types.uint8b128
    )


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


def marlin_moe_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, gu_g, dn_g, logits, guz, dnz):
    if cfg["weights"] == "mxfp4":
        return _marlin_mxfp4_moe_arm(cfg, hidden, idx, w, gu, gus, dn, dns)

    def pack(weight, scales, zeros):
        triples = [
            _marlin_weight(cfg, weight[e], scales[e], None if zeros is None else zeros[e]) for e in range(cfg["E"])
        ]
        return tuple(torch.stack(t) for t in zip(*triples))

    g, gs, gz = pack(gu, gus, guz)
    d, ds, dz = pack(dn, dns, dnz)
    workspace = marlin_make_workspace_new(hidden.device, 4)
    kind = _marlin_type(cfg).id
    _mark_static(g, gs, gz, d, ds, dz, workspace)
    return lambda: fused_marlin_moe(
        hidden, g, d, None, None, gs, ds, w, idx, kind, w1_zeros=gz, w2_zeros=dz, workspace=workspace
    )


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
