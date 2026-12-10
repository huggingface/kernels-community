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
"""FlashInfer arms: TRT-LLM routed MoE, CUTLASS fused MoE and dense GEMMs."""

import os
import torch

from common import (
    SMOKE,
    _FP4_RANGE,
    _activation_format,
    _bf16_weight,
    _integer_values,
    _mark_static,
    _nvfp4_input_globals,
    _trtllm_fp4_pad,
)
from arms.vllm import _vllm_group_quant, _vllm_tensor_quant

__all__ = [
    "_fi_cutlass_moe",
    "_fi_mm_fp4",
    "_flashinfer_linear_arm",
    "flashinfer_autotune",
    "flashinfer_cutlass_moe_arm",
    "flashinfer_int4_arm",
    "flashinfer_svdquant_linear",
    "trtllm_fp8_block_scale_routed_moe",
    "trtllm_moe_arm",
    "trtllm_mxint4_block_scale_routed_moe",
    "trtllm_per_tensor_arm",
]

# imported by name elsewhere, so defined even where the import guards below fail
flashinfer_autotune = None

# FlashInfer's CUTLASS fused MoE (the kernel vLLM's FlashInferExperts wraps)
try:
    from flashinfer.fused_moe import cutlass_fused_moe as _fi_cutlass_moe  # noqa: E402
    from flashinfer.fp4_quantization import block_scale_interleave as _fi_sf_interleave  # noqa: E402
except (ImportError, OSError):
    _fi_cutlass_moe = None
# FlashInfer's dense FP4/MXFP8 GEMMs (the linear rows' FlashInfer arm), CUTLASS backend
try:
    from flashinfer import fp4_quantize as _fi_fp4_quantize  # noqa: E402
    from flashinfer import mm_fp4 as _fi_mm_fp4  # noqa: E402
    from flashinfer import mm_mxfp8 as _fi_mm_mxfp8  # noqa: E402
    from flashinfer import mxfp8_quantize as _fi_mxfp8_quantize  # noqa: E402
except (ImportError, OSError):
    _fi_mm_fp4 = None


try:
    # the JIT'd module dlopens libcudart.so.12 by name — preload it into global scope
    # (torch keeps its copy private)
    import ctypes
    import glob  # noqa: E402

    _cudart = glob.glob(os.path.join(os.environ.get("CUDA_HOME", ""), "lib64/libcudart.so.12*")) or glob.glob(
        os.path.join(os.path.dirname(torch.__file__), "../nvidia/cuda_runtime/lib/libcudart.so.12*")
    )
    ctypes.CDLL(_cudart[0], mode=ctypes.RTLD_GLOBAL)
    from flashinfer.fused_moe import Fp8QuantizationType as _FiQuantType  # noqa: E402
    from flashinfer.fused_moe import WeightLayout as _FiWeightLayout  # noqa: E402
    from flashinfer.fused_moe import RoutingMethodType as _FiRouting  # noqa: E402
    from flashinfer.fused_moe import trtllm_fp8_block_scale_routed_moe  # noqa: E402
    from flashinfer.fused_moe import trtllm_fp8_per_tensor_scale_moe  # noqa: E402
    from flashinfer import mxfp8_quantize as _fi_mxfp8_quantize  # noqa: E402
    from flashinfer import reorder_rows_for_gated_act_gemm as _fi_reorder  # noqa: E402
    from flashinfer import shuffle_matrix_a as _fi_shuffle_a  # noqa: E402
    from flashinfer import shuffle_matrix_sf_a as _fi_shuffle_sf_a  # noqa: E402
    from flashinfer import fp4_quantize as _fi_fp4_quantize  # noqa: E402
    from flashinfer.fp4_quantization import block_scale_interleave as _fi_sf_interleave  # noqa: E402
    from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe  # noqa: E402
    from flashinfer.fused_moe.core import (  # noqa: E402
        _maybe_get_cached_w3_w1_permute_indices as _fi_w13_permute,
        get_w2_permute_indices_with_cache as _fi_w2_permute,
    )
except Exception:
    trtllm_fp8_block_scale_routed_moe = None


try:
    from flashinfer import autotune as flashinfer_autotune
    from flashinfer.fused_moe import trtllm_mxint4_block_scale_routed_moe
    from flashinfer.fused_moe.core import convert_to_block_layout
    from flashinfer.fused_moe.core import (
        _maybe_get_cached_w3_w1_permute_indices as _fi_w13_permute,
        get_w2_permute_indices_with_cache as _fi_w2_permute,
    )
    from flashinfer.fp4_quantization import block_scale_interleave as _fi_sf_interleave
except (ImportError, OSError):
    trtllm_mxint4_block_scale_routed_moe = None

try:
    from flashinfer import autotune as flashinfer_autotune
    from flashinfer.gemm import svdquant_linear as flashinfer_svdquant_linear
except (ImportError, OSError):
    flashinfer_svdquant_linear = None


def _trtllm_mxfp8_prep(gu, gus, dn, dns):
    """TRT-LLM MxFp8 weight prep, verbatim from flashinfer's passing reference tests
    (v0.6.15.post1): halves swapped to their [up; gate] convention, gate|up rows
    reordered for the fused gated GEMM (weights AND scales), then the epilogue-tile-128
    shuffles — ``shuffle_matrix_a`` on values, ``shuffle_matrix_sf_a`` on scale bytes."""
    E, I2, _ = gu.shape
    inter = I2 // 2
    gu_u8, gus_u8 = gu.view(torch.uint8), gus.view(torch.uint8)
    gu_ug = torch.cat([gu_u8[:, inter:], gu_u8[:, :inter]], dim=1).contiguous()
    gus_ug = torch.cat([gus_u8[:, inter:], gus_u8[:, :inter]], dim=1).contiguous()
    g1 = torch.stack([_fi_shuffle_a(_fi_reorder(gu_ug[i].reshape(I2, -1)), 128) for i in range(E)]).view(
        torch.float8_e4m3fn
    )
    g1s = torch.stack([_fi_shuffle_sf_a(_fi_reorder(gus_ug[i].reshape(I2, -1)), 128) for i in range(E)]).reshape(
        gus.shape[0], I2, -1
    )
    d1 = torch.stack([_fi_shuffle_a(dn.view(torch.uint8)[i], 128) for i in range(E)]).view(torch.float8_e4m3fn)
    d1s = torch.stack(
        [_fi_shuffle_sf_a(dns.view(torch.uint8)[i].reshape(dn.shape[1], -1), 128) for i in range(E)]
    ).reshape(dns.shape[0], dn.shape[1], -1)
    return g1, g1s, d1, d1s


def _trtllm_gated_scalars(cfg, num_experts, device):
    """Per-expert ``(alpha, beta, clamp_limit)`` for TRT-LLM's gated activation. Their form is
    ``x2*sigmoid(alpha*x2)*(x1+beta)`` with x1 clamped to [-limit, limit] and x2 to limit — the
    GPT-OSS/MiniMax SwiGLU our ``_glu`` computes, so a row with a clamp limit MUST pass these
    (dropping them silently computes plain SwiGLU and the arm answers a different function)."""
    if cfg["swiglu_alpha"] is None and cfg["swiglu_limit"] is None:
        return None, None, None

    def full(v):
        return torch.full((num_experts,), v, device=device, dtype=torch.float32)

    return (
        full(cfg["swiglu_alpha"]) if cfg["swiglu_alpha"] is not None else None,
        full(1.0) if cfg["swiglu_alpha"] is not None else None,
        full(cfg["swiglu_limit"]) if cfg["swiglu_limit"] is not None else None,
    )


def _trtllm_fp4_prep(w13_bytes, w13_scale_bytes, w2_bytes, w2_scale_bytes):
    """TRT-LLM fp4 weight prep, verbatim from FP4Moe.prepare_static_weights_for_kernel
    (flashinfer v0.6.15.post1): per-expert gated-activation row reorder fused into the
    epilogue-tile-128 permutation (weights AND scales), then block_scale_interleave on
    the scale bytes. Inputs are already-quantized bytes — the SAME checkpoint our arm
    reads, so the two stacks run identical weights."""
    cache = {}
    dev = w13_bytes.device
    w13, w13s, w2, w2s = [], [], [], []
    for i in range(w13_bytes.shape[0]):
        p = _fi_w13_permute(cache, w13_bytes[i], 128, is_gated_act_gemm=True)
        w13.append(w13_bytes[i][p.to(dev)].contiguous())
        p = _fi_w13_permute(cache, w13_scale_bytes[i], 128, num_elts_per_sf=16, is_gated_act_gemm=True)
        w13s.append(_fi_sf_interleave(w13_scale_bytes[i][p.to(dev)].contiguous()))
        p = _fi_w2_permute(cache, w2_bytes[i], 128)
        w2.append(w2_bytes[i][p.to(dev)].contiguous())
        p = _fi_w2_permute(cache, w2_scale_bytes[i], 128, num_elts_per_sf=16)
        w2s.append(_fi_sf_interleave(w2_scale_bytes[i][p.to(dev)].contiguous()))
    return (
        torch.stack(w13),
        torch.stack(w13s).view(torch.float8_e4m3fn),
        torch.stack(w2),
        torch.stack(w2s).view(torch.float8_e4m3fn),
    )


def _trtllm_fp4_arm(cfg, hidden, idx, packed, gu, gus, dn, dns, gu_g, dn_g):
    """FlashInfer TRT-LLM fp4 routed MoE: NVFP4xNVFP4 (W4A4), MXFP4xMXFP8 (W4A8) and
    MXFP4xBF16 (W4A16) all run this kernel, differing only in the activation quant inside
    the timed call and in the scalars. Their gate|up order is [up; gate] (halves swapped);
    hidden/intermediate are rounded up to 256 the way vLLM's TRT-LLM MoE path pads GPT-OSS,
    since the kernel has no config below that granularity."""
    E, H, inter = cfg["E"], cfg["H"], cfg["I"]  # gu/dn store PACKED fp4: last dim is half the logical K
    I2 = 2 * inter
    nvfp4 = cfg["weights"] == "nvfp4"
    group = 16 if nvfp4 else 32
    Hp, Ip = -(-H // 256) * 256, -(-inter // 256) * 256

    def swap(t):
        return torch.cat([t[:, inter:], t[:, :inter]], dim=1).contiguous()

    w13 = _trtllm_fp4_pad(swap(gu.view(torch.uint8).reshape(E, I2, H // 2)), 2 * Ip, Hp // 2, True)
    w13s = _trtllm_fp4_pad(swap(gus.view(torch.uint8).reshape(E, I2, H // group)), 2 * Ip, Hp // group, True)
    w2 = _trtllm_fp4_pad(dn.view(torch.uint8).reshape(E, H, inter // 2), Hp, Ip // 2, False)
    w2s = _trtllm_fp4_pad(dns.view(torch.uint8).reshape(E, H, inter // group), Hp, Ip // group, False)
    g1, g1s, d1, d1s = _trtllm_fp4_prep(w13, w13s, w2, w2s)

    ones = torch.ones(E, device=hidden.device, dtype=torch.float32)
    if nvfp4:
        # their globals are the reciprocal of ours (they scale INTO fp4, we scale out), so their
        # dequant scalars — c_global/(w_global*a_global) and its FC2 mirror — reduce to products
        act_g, inter_g = _nvfp4_input_globals(cfg, hidden, gu, gus, gu_g)
        hidden_g = (1.0 / act_g).float().reshape(())
        scale_gate1 = gu_g.float() * act_g
        scale_c1 = scale_gate1 / inter_g
        scale_c2 = dn_g.float() * inter_g
    else:
        hidden_g = None
        scale_c1 = scale_gate1 = scale_c2 = ones
    alpha, beta, limit = _trtllm_gated_scalars(cfg, E, hidden.device)
    act_format = _activation_format(cfg)
    _mark_static(g1, g1s, d1, d1s, hidden_g, scale_c1, scale_gate1, scale_c2, alpha, beta, limit)

    def run():
        x = torch.nn.functional.pad(hidden, (0, Hp - H)) if Hp != H else hidden
        # the activation quant is THEIR kernel, inside the timed call
        if nvfp4:
            hq, hsf = _fi_fp4_quantize(x, hidden_g, 16, False, False)
        elif act_format == "mxfp8":
            hq, hsf = _fi_mxfp8_quantize(x, False)
        else:
            hq, hsf = x, None
        if hsf is not None:
            hsf = hsf.view(torch.float8_e4m3fn).reshape(x.shape[0], -1)
        out = trtllm_fp4_block_scale_routed_moe(
            packed,
            None,
            hq,
            hsf,
            g1,
            g1s,
            None,
            alpha,
            beta,
            limit,
            d1,
            d1s,
            None,
            scale_c1,
            scale_gate1,
            scale_c2,
            num_experts=E,
            top_k=idx.shape[1],
            n_group=None,
            topk_group=None,
            intermediate_size=Ip,
            local_expert_offset=0,
            local_num_experts=E,
            routed_scaling_factor=None,
            routing_method_type=1,
            do_finalize=True,
        )
        out = out[0] if isinstance(out, (list, tuple)) else out
        return out[:, :H]

    return run


def trtllm_per_tensor_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, gu_g, dn_g, logits, *_):
    """TRT-LLM (FlashInfer) ``trtllm_fp8_per_tensor_scale_moe`` — the entry point their serving
    path uses for the W8A8 scheme Mistral-4 ships: one FP8 scale per expert on each weight, one
    calibrated activation scale. Their gate|up order is [up; gate], so the halves swap offline.

    The three per-expert scalars fold the dequant of each GEMM into the next stage's input
    scale, which is how TRT-LLM keeps the chain in FP8: gemm1's output carries ``a1 * w1``
    divided by the intermediate's own scale, and gemm2's carries ``a2 * w2`` out to BF16 —
    the fold vLLM's `TrtLlmFp8ExpertsMonolithic` builds. The bench's parity column is what says
    whether that folding matches ours — a wrong convention here is fast and silently wrong, so
    the row is only worth reading while parity holds."""
    E, inter = cfg["E"], cfg["I"]
    a1 = (hidden.float().abs().amax() / 448.0).clamp(min=1e-12)
    # TRT-LLM's own weight prep, as vLLM's `rotate_weights_for_fi_trtllm_fp8_per_tensor_moe`
    # does it: `reorder_rows_for_gated_act_gemm` interleaves the halves for their fused gated
    # act and `shuffle_matrix_a` lays the rows out for their GEMM. Their stack is [up; gate],
    # so the halves swap FIRST — their reorder interleaves, it does not reorder the halves, and
    # feeding it ours lands at rel 0.97 (cos 0.53): fast, and a different function.
    fp8 = torch.float8_e4m3fn
    gu_upgate = torch.cat([gu[:, inter:], gu[:, :inter]], dim=1).contiguous()
    w13 = torch.stack([_fi_shuffle_a(_fi_reorder(gu_upgate.view(torch.uint8)[i]), 128) for i in range(E)]).view(fp8)
    w2 = torch.stack([_fi_shuffle_a(dn.view(torch.uint8)[i], 128) for i in range(E)]).view(fp8)
    w1s = gus.reshape(E).float()
    w2s = dns.reshape(E).float()
    a2 = a1.expand(E).contiguous()  # the intermediate's calibrated scale (same fixture value)
    # the UP half is requantized for gemm2 (divide by the intermediate's scale); the GATE half is
    # dequantized so SiLU sees real magnitudes — the same scalar for both is what put parity at 1.0
    out1 = (a1 * w1s / a2).contiguous()
    out1_gate = (a1 * w1s).contiguous()
    out2 = (a2 * w2s).contiguous()
    _mark_static(w13, w2, out1, out1_gate, out2, a1)
    # Default = softmax over ALL experts then top-k, matching the bench's routing(). Their
    # Renormalize rescales the top-k weights to sum to 1 (rel 4.17, exactly 1/sum(w) off) —
    # same experts, a per-token rescale of the combine weights.

    def run():
        # the act quant is INSIDE the timed call and is the STACK'S OWN kernel, as on the
        # block-scale arm: a static scheme still quantizes the hidden every forward, and every
        # other arm here (ours, vLLM's) is charged for it
        hq, _ = _vllm_tensor_quant(hidden, scale=a1)
        return trtllm_fp8_per_tensor_scale_moe(
            logits,
            None,
            hq,
            w13,
            out1,
            out1_gate,
            w2,
            out2,
            E,
            cfg["top_k"],
            None,
            None,
            inter,
            0,
            E,
            None,
            False,
            routing_method_type=int(_FiRouting.Default),
        )

    return run


def trtllm_moe_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, gu_g=None, dn_g=None, logits=None, *_):
    """FlashInfer TRT-LLM fp8-block routed MoE (the DeepSeek format on SM100). Weight prep
    (offline): TRT-LLM's gate|up order is [up; gate] — the halves swap; UE8M0 scales ride
    as fp32 (same values). Routing rides packed ``(expert_id << 16) | bf16-weight`` ids;
    the activation quant (1x128, TRANSPOSED [K/128, T] scale layout) is inside the timed
    call and is the STACK'S OWN kernel (vLLM's per_token_group_quant_fp8 — what their
    TRT-LLM integration runs), so the bar is the integration end-to-end. Numerics caveat (oracle-checked 2026-08-06):
    ~4.8e-2 from the exact block format vs our 2.8e-3 — looser than vLLM-triton's 1.7e-2."""
    E, I2, H = gu.shape
    inter = I2 // 2
    packed = (idx.to(torch.int32) << 16) | (w.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF)
    if cfg["weights"] in ("mxfp4", "nvfp4"):
        return _trtllm_fp4_arm(cfg, hidden, idx, packed, gu, gus, dn, dns, gu_g, dn_g)
    if cfg["fp8_block"] is None:  # per-tensor W8A8: their per_tensor entry point, not the block one
        return trtllm_per_tensor_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, gu_g, dn_g, logits)
    if cfg["weights"] == "mxfp8":
        g1, g1s, dn_s, d1s = _trtllm_mxfp8_prep(gu, gus, dn, dns)
        alpha, beta, limit = _trtllm_gated_scalars(cfg, E, hidden.device)
        _mark_static(g1, g1s, dn_s, d1s, alpha, beta, limit)

        def run():
            hq, hsr = _fi_mxfp8_quantize(hidden, False)
            hs = hsr.view(torch.uint8).reshape(hidden.shape[0], -1)
            out = trtllm_fp8_block_scale_routed_moe(
                packed,
                None,
                hq,
                hs,
                g1,
                g1s.view(torch.uint8),
                dn_s,
                d1s.view(torch.uint8),
                num_experts=E,
                top_k=idx.shape[1],
                n_group=None,
                topk_group=None,
                intermediate_size=inter,
                local_expert_offset=0,
                local_num_experts=E,
                routed_scaling_factor=None,
                routing_method_type=1,
                use_shuffled_weight=True,
                weight_layout=_FiWeightLayout.MajorK,
                fp8_quantization_type=_FiQuantType.MxFp8,
                gemm1_alpha=alpha,
                gemm1_beta=beta,
                gemm1_clamp_limit=limit,
            )
            return out[0] if isinstance(out, (list, tuple)) else out

        return run
    g1 = torch.cat([gu[:, inter:], gu[:, :inter]], dim=1).contiguous()
    gus_f = gus.float()  # UE8M0 first: cat has no e8m0 kernel
    g1s = torch.cat([gus_f[:, inter // 128 :], gus_f[:, : inter // 128]], dim=1).contiguous()
    dns_f = dns.float().contiguous()
    _mark_static(g1, g1s, dns_f)

    def run():
        # the STACK's own act quant (vLLM's TRT-LLM integration runs this exact kernel) —
        # the arm is the integration end-to-end, never our kernels feeding theirs
        hq, hs = _vllm_group_quant(hidden, 128, column_major_scales=False)
        out = trtllm_fp8_block_scale_routed_moe(
            packed,
            None,
            hq,
            hs.t().contiguous(),
            g1,
            g1s,
            dn,
            dns_f,
            num_experts=E,
            top_k=idx.shape[1],
            n_group=None,
            topk_group=None,
            intermediate_size=inter,
            local_expert_offset=0,
            local_num_experts=E,
            routed_scaling_factor=None,
            routing_method_type=1,
        )
        return out[0] if isinstance(out, (list, tuple)) else out

    return run


def flashinfer_cutlass_moe_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, gu_g, dn_g, *_):
    """FlashInfer's CUTLASS NVFP4 fused MoE (W4A4), on the row's own packed weights and calibrated
    globals: gate|up swapped to their [up; gate], block scales in their interleaved layout, globals
    inverted to their scale-into-fp4 convention (alpha = act global * weight global per expert). The
    activation and intermediate quant run inside the kernel. Checked against an NVFP4 fake-quant
    reference: 0.232 vs BF16 on random data, the format's own error (6e-2 from the exact emulation)."""
    inter = cfg["I"]

    def swap(t):
        return torch.cat([t[:, inter:], t[:, :inter]], dim=1).contiguous()

    w1 = swap(gu.view(torch.uint8)).view(torch.long)
    w2 = dn.view(torch.uint8).contiguous().view(torch.long)

    def interleave(t):  # their 128x4 scale tiles, returned flat: (E, rows padded to 128, cols to 4)
        rows, cols = -(-t.shape[1] // 128) * 128, -(-t.shape[2] // 4) * 4
        return _fi_sf_interleave(t).reshape(t.shape[0], rows, cols).view(torch.int32)

    w1s = interleave(swap(gus.view(torch.uint8)))
    w2s = interleave(dns.view(torch.uint8).contiguous())
    act_g, inter_g = _nvfp4_input_globals(cfg, hidden, gu, gus, gu_g)
    scales = [
        (1.0 / act_g).reshape(()).float(),
        w1s,
        (act_g * gu_g.float()).reshape(-1),
        (1.0 / inter_g).reshape(()).float(),
        w2s,
        (inter_g * dn_g.float()).reshape(-1),
    ]
    tki, tkw = idx.to(torch.int32), w.to(torch.float32)
    _mark_static(w1, w2, *scales)

    def run():
        out = _fi_cutlass_moe(
            input=hidden,
            token_selected_experts=tki,
            token_final_scales=tkw,
            fc1_expert_weights=w1,
            fc2_expert_weights=w2,
            output_dtype=hidden.dtype,
            quant_scales=scales,
        )
        return out[0] if isinstance(out, (list, tuple)) else out

    return run


def flashinfer_int4_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, gu_g, dn_g, logits, guz, dnz):
    """TRT-LLM signed INT4: g128 is exactly four repeated g32 scales. No requantization.

    Only the symmetric BF16 row qualifies; AWQ's per-group zero points cannot be
    represented. Layout expansion/reordering happens once, outside the forward.
    """
    assert cfg["weights"] == "int4" and guz is None and dnz is None
    assert hidden.dtype == gus.dtype == torch.bfloat16 and cfg["group"] % 32 == 0
    cache = {}

    def pack(weight, scales, gated):
        weights_out, scales_out = [], []
        for e in range(cfg["E"]):
            q = (_integer_values(weight[e], 4) - 8) & 15
            q = (q[:, ::2] | (q[:, 1::2] << 4)).to(torch.uint8)
            scale = scales[e].repeat_interleave(cfg["group"] // 32, -1)
            if gated:
                # TRT-LLM takes [up; gate], while the shared checkpoint is [gate; up].
                half = q.shape[0] // 2
                q = torch.cat((q[half:], q[:half]))
                scale = torch.cat((scale[half:], scale[:half]))
                p = _fi_w13_permute(cache, q, 128)
                sp = _fi_w13_permute(cache, scale, 128, num_elts_per_sf=32)
            else:
                p = _fi_w2_permute(cache, q, 128)
                sp = _fi_w2_permute(cache, scale, 128, num_elts_per_sf=16)
            weights_out.append(convert_to_block_layout(q[p.to(q.device)].contiguous(), 128))
            scales_out.append(_fi_sf_interleave(scale[sp.to(scale.device)].contiguous()))
        return torch.stack(weights_out), torch.stack(scales_out).view(torch.bfloat16)

    g, gs = pack(gu, gus, True)
    d, ds = pack(dn, dns, False)
    _mark_static(g, gs, d, ds)

    def run():
        # Keep routing-weight conversion in the timed call: this backend consumes BF16
        # weights in its packed routing ids, while the shared router produces FP32 weights.
        packed = (idx << 16) | (w.to(torch.bfloat16).view(torch.int16).int() & 0xFFFF)
        return trtllm_mxint4_block_scale_routed_moe(
            packed,
            hidden,
            g,
            gs,
            None,
            None,
            None,
            d,
            ds,
            cfg["E"],
            cfg["top_k"],
            None,
            None,
            cfg["I"],
            0,
            cfg["E"],
            None,
            tune_max_num_tokens=hidden.shape[0],
        )[0]

    if not SMOKE:
        # Search with their tuner before timing/capture; smoke only checks the default tactic.
        with flashinfer_autotune(tune_mode=True):
            run()
    return run


def _flashinfer_linear_arm(cfg, x, W, Ws, W_g):
    """FlashInfer's mm_fp4 (NVFP4) / mm_mxfp8 on the CUTLASS backend, each quantizing the BF16 weight
    with FlashInfer's own quantizer (its trtllm backend wants a pre-shuffled weight)."""
    w_bf16 = _bf16_weight(cfg, W, Ws, W_g)
    if cfg["weights"] == "nvfp4":
        w_gs = (_FP4_RANGE / w_bf16.float().abs().amax()).reshape(1)
        wq, wsf = _fi_fp4_quantize(w_bf16, w_gs)
        wq, wsf = wq.t(), wsf.t()
        _mark_static(wq, wsf, w_gs)

        def run():
            a_gs = (_FP4_RANGE / x.float().abs().amax()).reshape(1)
            aq, asf = _fi_fp4_quantize(x, a_gs)
            return _fi_mm_fp4(aq, wq, asf, wsf, 1.0 / (a_gs * w_gs), x.dtype, backend="cutlass")

        return run
    wq, wsf = _fi_mxfp8_quantize(w_bf16, True)
    wq, wsf = wq.t(), wsf.t()
    _mark_static(wq, wsf)

    def run():
        aq, asf = _fi_mxfp8_quantize(x, True)
        return _fi_mm_mxfp8(aq, wq, asf, wsf, out_dtype=x.dtype, backend="cutlass")

    return run
