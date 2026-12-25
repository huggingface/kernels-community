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
"""Fused-vs-unfused MoE forward parity. The two forwards share the base ops, so this
file tests exactly what ``test_ops`` cannot: the fused epilogue math (GLU + intermediate
requant) against the host-side unfused path (``simulate_unfused`` rounds each fused step
through the activation dtype so they agree to reduce order), plus the moe orchestration
itself — ``weighted_reduce``, scheduling reuse across the two GEMMs, EP-sentinel
skipping at the reduce, and ``format`` forwarding. Op-level coverage (formats,
epilogues, requant, routing variants against an independent torch oracle) lives in
``test_ops.py``; the weight formats come from the shared ``WEIGHTS`` registry."""

import inspect
import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Union

import pytest
import torch

from utils import (  # type: ignore
    dequant_gate_up,
    DTYPE_TAG,
    DTYPE_TO_TOL,
    finegrained_kernels,
    int_fp8_global,
    int_group,
    internals,
    make_gate_up,
    prepare_csf,
    SUPPORTS_SWIZZLED_SCALES,
    TEST_DEVICE,
    WEIGHTS,
    INT_BITS,
    INT_GROUP,
    make_gptq_act_order,
    maybe_compile,
    quant_dequant_a,
    dq_grouped,
    is_sm10x,
    dq_int,
)

moe = internals.moe
scheduling = internals.scheduling
swizzle_mx_scales = finegrained_kernels.swizzle_mx_scales
fused_glu = internals.epilogue.fused_glu
fold_act_order_into_gate_up = finegrained_kernels.fold_act_order_into_gate_up
apply_glu = internals.epilogue.apply_glu


@dataclass(frozen=True)
class MoEProblem:
    """End-to-end fused-MoE shape: ``num_tokens`` routed ``num_top_k`` ways through
    ``num_experts`` experts, hidden ``hidden_dim``, per-gate ``intermediate_dim``.
    ``weights`` names a ``WEIGHTS`` registry row; ``activation_format`` is forwarded to both
    forwards — ``None`` follows the weight format, ``"bf16"`` is weight-only (bf16 acts)."""

    weights: str
    num_tokens: int = 4
    num_experts: int = 8
    hidden_dim: int = 512
    intermediate_dim: int = 256
    num_top_k: int = 8
    sentinel_fraction: float = 0.0
    negative_sentinels: bool = False  # off-rank routes as -1 rather than num_experts
    dtype: torch.dtype = torch.bfloat16
    ci: bool = field(default=True, compare=False)  # carries the kernels_ci mark
    # skipped on devices with less memory, e.g. the int32 offset-overflow guard's 3.2e9-element stack
    min_device_memory_gib: float = field(default=0.0, compare=False)
    activation_format: Optional[str] = None
    activation_scale_ub: Optional[float] = None
    compile: bool = False
    swiglu_alpha: Optional[float] = None
    swiglu_limit: Optional[float] = None
    act_fn: Union[str, Callable] = "silu"  # a callable runs on the host between the GEMMs
    swizzled: bool = False  # pre-swizzled (5D SWIZZLE_32_4_4) weight scales — the deployment layout
    csf_encoding: bool = False  # NVFP4 weight scales handed to the fused block as CSF streams
    input_globals: bool = False  # calibrated NVFP4 activation input_scale per projection
    expert_globals: bool = False  # the down's calibrated input_scale differs per expert
    static: bool = False  # calibrated (static) activation scale, one per expert
    post_expert_norm: Optional[str] = None  # a model's per-expert output norm, by name
    bias: bool = False  # a per-expert output bias on both projections (GPT-OSS ships them)
    zero_points: bool = False  # asymmetric integer weights: a zero point per weight scale group
    int_group: int | None = INT_GROUP  # None spans each projection's K (per-channel)
    pre_quant_scale: bool = False  # shared gate/up AWQ input scale, per-expert down input scale

    @property
    def id(self):
        if self.swiglu_alpha is not None and self.swiglu_limit is not None:
            act = "_swiglu"
        elif self.swiglu_alpha is not None:
            act = "_swiglu_alpha"
        elif self.swiglu_limit is not None:
            act = "_swiglu_limit"
        elif (act_name := getattr(self.act_fn, "__name__", self.act_fn)) != "silu":
            act = f"_{act_name}"
        else:
            act = ""
        fmt = "" if self.activation_format is None else f"_format_{self.activation_format}"
        return (
            f"{self.weights}_T{self.num_tokens}_E{self.num_experts}_H{self.hidden_dim}"
            f"_I{self.intermediate_dim}_top{self.num_top_k}_{DTYPE_TAG[self.dtype]}"
            f"{'_capped' if self.activation_scale_ub is not None else ''}{'_compile' if self.compile else ''}"
            f"{act}{fmt}{'_swizzled' if self.swizzled else ''}"
            f"{'_csf' if self.csf_encoding else ''}"
            f"{'_inputglobals' if self.input_globals else ''}"
            f"{'_expertglobals' if self.expert_globals else ''}"
            f"{'_static' if self.static else ''}"
            f"{'_' + self.post_expert_norm if self.post_expert_norm else ''}"
            f"{'_bias' if self.bias else ''}"
            f"{'_zp' if self.zero_points else ''}"
            f"{'_channel' if self.weights in INT_BITS and self.int_group is None else ''}"
            f"{'_prequantscale' if self.pre_quant_scale else ''}"
            f"{'_sentinel' if self.sentinel_fraction > 0 else ''}"
            f"{'_negative' if self.negative_sentinels else ''}"
        )


DEVICE_MEMORY_GIB = (
    torch.get_device_module(TEST_DEVICE).get_device_properties(0).total_memory / 2**30 if TEST_DEVICE else 0
)

MOE_PROBLEMS = [
    # ── one decode-size + one small-batch shape per weight family ──
    MoEProblem(weights="mxfp4", num_tokens=1),
    MoEProblem(weights="mxfp4"),
    MoEProblem(weights="mxfp4", dtype=torch.float16),
    MoEProblem(weights="mxfp8", num_tokens=1),
    MoEProblem(weights="mxfp8"),
    # UE8M0 scales stored as raw uint8 (e.g. MiniMax-M3-MXFP8 checkpoints) — must still
    # detect as MXFP8 and route to the MX path, not fall back to block-dynamic.
    MoEProblem(weights="mxfp8_u8"),
    MoEProblem(weights="fp8_128x128", num_tokens=1),
    MoEProblem(weights="fp8_128x128"),
    # calibrated (static) activation quant: the scales replace the runtime ones in both GEMMs of
    # both chains, and the intermediate stays bf16 — an epilogue requant has no calibrated scale
    # to emit. Each expert is its own quantized module, so each carries its own scale, and
    # ``num_top_k`` stays below ``num_experts`` so each calibrates on its own tokens.
    MoEProblem(weights="fp8_128x128", num_tokens=64, num_top_k=2, static=True),
    # per-TENSOR weights under the same scheme: what Mistral-4 carries (qscheme_act="TENSOR",
    # weight_block_size None, top-4). Ministral-3 is its dense counterpart, on the 2D op.
    MoEProblem(weights="fp8_tensor", num_tokens=64, num_top_k=4, static=True),
    # and at decode, where the batched op runs BLOCK_SIZE_M=1 and the tuner's swap arm reshapes
    # the single token — the gate|up span doubles there, which the prefill cell above never sees
    MoEProblem(weights="fp8_tensor", num_tokens=1, num_top_k=4, static=True),
    # past the row count where a per-expert scale stops reading raw rows per tile and lays them
    # out quantized instead (``quantize_routed_rows_per_expert``): 4096 routed rows, which the
    # 64-token cells above never reach, so only this one runs the kernel's pre-quantized arm
    MoEProblem(weights="fp8_tensor", num_tokens=1024, num_top_k=4, static=True),
    # dynamic per-token activations (tensor-wide, row-wise): the intermediate's whole-row scale is
    # beyond any gate_up epilogue tile, so the chain hands the down a bf16 intermediate to quantize
    MoEProblem(ci=False, weights="fp8_tensor", num_top_k=4),
    # row-wise weights (Llama 4 FP8 experts, top-1): decode, small batch, and a prefill batch
    # deep enough per expert for the grouped kernel's big tiles
    MoEProblem(ci=False, weights="fp8_rowwise", num_tokens=1, num_top_k=1),
    MoEProblem(weights="fp8_rowwise", num_top_k=1),
    MoEProblem(ci=False, weights="fp8_rowwise", num_top_k=1, activation_scale_ub=0.5, compile=True),
    MoEProblem(ci=False, weights="fp8_rowwise", num_tokens=1024, num_top_k=1),
    MoEProblem(weights="fp8_rowwise", num_top_k=4, static=True),
    # block-FP8 with UE8M0 (power-of-two) scales — the whole-model UE8M0 contract: acts,
    # weights, and the fused intermediate requant all power-of-two (DeepSeek-V4 attn / B200).
    MoEProblem(weights="fp8_128x128_ue8m0", num_tokens=1),
    MoEProblem(weights="fp8_128x128_ue8m0"),
    MoEProblem(weights="nvfp4"),
    # ── calibrated NVFP4 activation input_scale per projection (the checkpoint contract):
    # gate_up quantizes hidden against its global, the intermediate requant normalizes
    # against the down's, the down consumes it — asymmetric threading breaks parity hard ──
    MoEProblem(weights="nvfp4", input_globals=True),
    MoEProblem(weights="nvfp4", num_tokens=1, input_globals=True),
    MoEProblem(weights="nvfp4", input_globals=True, expert_globals=True, pre_quant_scale=True),
    MoEProblem(weights="nvfp4", activation_format="fp8", static=True, num_top_k=2, pre_quant_scale=True),
    MoEProblem(weights="mxfp4", activation_format="fp8", static=True, num_top_k=2, pre_quant_scale=True),
    # ── pre-swizzled weight scales (swizzle once at load — the deployment contract): the fused
    # grouped chain then runs scatter-free gate_up -> swizzled Cs -> down's 5D-As fast path, and
    # batched decode reads the descriptor scale load. Values unchanged, so parity holds as-is. ──
    MoEProblem(weights="mxfp8", swizzled=True),
    MoEProblem(weights="mxfp8", num_tokens=1, swizzled=True),
    MoEProblem(weights="mxfp4", swizzled=True),
    MoEProblem(weights="mxfp4", num_tokens=1, swizzled=True),
    MoEProblem(weights="nvfp4", swizzled=True),
    MoEProblem(weights="nvfp4", num_tokens=1, swizzled=True),
    MoEProblem(weights="nvfp4", csf_encoding=True),
    MoEProblem(weights="nvfp4", num_tokens=1, csf_encoding=True),
    # the full deployment stack for a calibrated NVFP4 checkpoint: pre-swizzled artifact +
    # per-projection input globals, at decode batch (the bench's GLM-NVFP4 decode cell)
    MoEProblem(weights="nvfp4", num_tokens=1, swizzled=True, input_globals=True),
    # ── input_scale per expert (the modelopt layout, once the gate|up stack's two calibrated
    # halves are merged into one global per expert at load): the requant epilogue normalizes each
    # row by its expert's down global and the down folds the same one back ──
    MoEProblem(weights="nvfp4", input_globals=True, expert_globals=True),
    MoEProblem(weights="nvfp4", num_tokens=1, input_globals=True, expert_globals=True),
    MoEProblem(weights="nvfp4", swizzled=True, input_globals=True, expert_globals=True),
    # ── a model's per-expert output norm, folded into the reduce: one cell per normalization
    # form (the form decides what the row's mean square is taken on) plus a decode shape ──
    MoEProblem(weights="mxfp8", post_expert_norm="input_scaled_rms_norm"),
    MoEProblem(weights="mxfp8", num_tokens=1, post_expert_norm="input_scaled_rms_norm"),
    MoEProblem(weights="nvfp4", input_globals=True, post_expert_norm="rms_norm"),
    MoEProblem(weights="mxfp4", post_expert_norm="centered_rms_norm"),
    # with EP sentinels: those rows are never written, so the fused reduce has to mask their
    # rsqrt the way it masks their values (0 * NaN is NaN)
    MoEProblem(weights="mxfp8", sentinel_fraction=0.25, post_expert_norm="rms_norm"),
    # ── full precision: scale-less BF16 weights resolve to format None and the fused
    # gate_up hands the down a bare (unscaled) intermediate ──
    # a caller-provided activation (the torch GLU itself) runs on the host between the GEMMs — the
    # path any activation outside ``get_supported_act_fns()`` takes
    MoEProblem(weights="mxfp8", act_fn=fused_glu),
    MoEProblem(weights="mxfp4", activation_format="bf16", act_fn=fused_glu),  # weight-only bf16 hand-off
    MoEProblem(weights="bf16", num_tokens=1),
    MoEProblem(weights="bf16"),
    # ── contraction dims on the 64 grid but off the 128 grid (gpt-oss H=I=2880): only
    # BK=64 divides, so the W4A4 chain runs the no-swap BK=64 dot_scaled rows, and the BF16
    # chain's descriptor-loaded BN=128/256 weight tiles overhang N ──
    MoEProblem(weights="mxfp4", hidden_dim=320, intermediate_dim=320),
    MoEProblem(weights="bf16", hidden_dim=320, intermediate_dim=320),
    # ── explicit format forwarding: W4A8 chain on mxfp4 weights (default is W4A4) ──
    MoEProblem(weights="mxfp4", activation_format="mxfp8"),
    # ── weight-only: bf16 activations and intermediate (no requantization) ──
    MoEProblem(weights="mxfp4", activation_format="bf16", num_tokens=1),
    MoEProblem(weights="mxfp4", activation_format="bf16"),
    MoEProblem(ci=False, weights="fp8_128x128", activation_format="bf16", num_tokens=1, bias=True),
    MoEProblem(weights="fp8_128x128", activation_format="bf16", num_tokens=5, bias=True),
    MoEProblem(weights="fp8_tensor", activation_format="bf16", num_tokens=5, num_top_k=2),
    # ── clamped/scaled SwiGLU (GPT-OSS / MiniMax-M3); glu is format-independent ──
    MoEProblem(weights="mxfp8", swiglu_alpha=1.702, swiglu_limit=7.0),
    # alpha / limit are independent glu branches — cover each alone
    MoEProblem(weights="mxfp8", swiglu_alpha=1.702),
    MoEProblem(weights="mxfp8", swiglu_limit=7.0),
    # ── GeGLU / ReGLU (activation orthogonal to format, one MXFP8 shape each) ──
    MoEProblem(weights="mxfp8", act_fn="gelu"),
    MoEProblem(weights="mxfp8", act_fn="relu"),
    # ── per-expert output bias on both projections, one cell per kernel family; block-FP8 also inside its
    # unstacked-gate decode band (<= 16 routed rows), and the GPT-OSS gate_up (weight-only MXFP4, clamped SwiGLU,
    # always unstacked) ──
    MoEProblem(weights="bf16", bias=True),
    MoEProblem(weights="fp8_128x128", bias=True),
    MoEProblem(weights="fp8_128x128", num_tokens=1, bias=True),
    MoEProblem(weights="fp8_tensor", num_top_k=4, static=True, bias=True),
    MoEProblem(ci=False, weights="fp8_rowwise", num_top_k=4, bias=True),
    MoEProblem(weights="mxfp8", bias=True),
    MoEProblem(weights="nvfp4", input_globals=True, bias=True),
    MoEProblem(
        weights="mxfp4", activation_format="bf16", swiglu_alpha=1.702, swiglu_limit=7.0, num_tokens=1, bias=True
    ),
    # ── int4 weight-only (W4A16), symmetric and with zero points: decode, batch, the GPT-OSS-style gate_up
    # (clamped SwiGLU + bias), and EP sentinels ──
    MoEProblem(ci=False, weights="int4", num_tokens=1),
    MoEProblem(ci=False, weights="int4"),
    MoEProblem(ci=False, weights="int4", zero_points=True, num_tokens=1),
    MoEProblem(weights="int4", zero_points=True, num_tokens=64, num_top_k=2),
    MoEProblem(ci=False, weights="int4", zero_points=True, swiglu_alpha=1.702, swiglu_limit=7.0, bias=True),
    MoEProblem(ci=False, weights="int4", num_tokens=8, sentinel_fraction=0.875),
    MoEProblem(ci=False, weights="int4", num_tokens=8, sentinel_fraction=0.875, negative_sentinels=True),
    MoEProblem(weights="int8", zero_points=True, num_tokens=4),
    MoEProblem(weights="int2", zero_points=True, num_tokens=64, num_top_k=2),
    MoEProblem(ci=False, weights="int4", int_group=None, zero_points=True),
    MoEProblem(weights="int4", pre_quant_scale=True, num_tokens=4, num_top_k=2),
    MoEProblem(weights="int4", activation_format="fp8", static=True, pre_quant_scale=True, num_tokens=32, num_top_k=2),
    MoEProblem(
        weights="int8",
        int_group=None,
        activation_format="int8",
        static=True,
        pre_quant_scale=True,
        num_tokens=32,
        num_top_k=2,
    ),
    # ── expert parallelism: non-local experts sentinel-masked ──
    MoEProblem(weights="mxfp8", num_tokens=8, sentinel_fraction=0.875),
    MoEProblem(weights="fp8_128x128", num_tokens=8, sentinel_fraction=0.875),
    MoEProblem(ci=False, weights="fp8_rowwise", num_tokens=8, sentinel_fraction=0.875),
    MoEProblem(weights="mxfp8", num_tokens=8, sentinel_fraction=0.875, negative_sentinels=True),
    # swizzled MX scales quantize the activations once per token into every routed row's tile, which a token
    # routed only to other ranks' experts must not write
    MoEProblem(weights="mxfp8", num_tokens=8, swizzled=True, sentinel_fraction=0.875),
    MoEProblem(weights="nvfp4", num_tokens=8, swizzled=True, sentinel_fraction=0.875),
    # int32 pointer-offset overflow guard for the fused paths: the last experts'
    # gate_up offsets exceed 2^31 elements (127 * 2*2048 * 6144 = 3.196e9); a regressed
    # int64 cast corrupts the high-routed tokens vs the torch reference. E is a power of
    # two (the fused-grouped scheduling kernels require it).
    MoEProblem(
        weights="fp8_128x128",
        num_tokens=512,
        num_experts=128,
        hidden_dim=6144,
        intermediate_dim=2048,
        num_top_k=4,
        min_device_memory_gib=40,
    ),
]

_MOE_PARAMS = [pytest.param(p, id=p.id, marks=pytest.mark.kernels_ci if p.ci else ()) for p in MOE_PROBLEMS]


def _make_moe_weights(problem: MoEProblem):
    """gate_up ``(E, 2I, H)`` and down ``(E, H, I)`` weights + block inv-scales + per-tensor globals
    (``None`` for single-level formats) for the format. ``swizzled`` swizzles once here (the
    deployment contract, not per call): the gate_up scale is the ONE gate-interleaved artifact
    (6D — the shape carries the layout) and every forward consumes it directly — fused kernels
    read block pairs, the unfused plain GEMM remaps its block index in-kernel."""
    row = WEIGHTS[problem.weights]
    make = row["make"]
    if problem.weights in INT_BITS:  # INT groups run along K per row: the stack quantizes as is
        gate_up, gate_up_s, gate_up_g = make(
            2 * problem.intermediate_dim,
            problem.hidden_dim,
            problem.num_experts,
            group=int_group(problem, problem.hidden_dim),
        )
    else:
        gate_up, gate_up_s, gate_up_g = make_gate_up(
            row, problem.intermediate_dim, problem.hidden_dim, problem.num_experts
        )
    down, down_s, down_g = make(
        problem.hidden_dim,
        problem.intermediate_dim,
        problem.num_experts,
        **({"group": int_group(problem, problem.intermediate_dim)} if problem.weights in INT_BITS else {}),
    )
    if problem.weights == "nvfp4" and problem.activation_format == "fp8":
        gate_up_s, down_s = gate_up_s[..., ::2].contiguous(), down_s[..., ::2].contiguous()
    if problem.weights in INT_BITS and problem.activation_format in ("fp8", "int8"):
        gate_up_s, down_s = gate_up_s.float(), down_s.float()
        if problem.activation_format == "fp8":
            gate_up_g = int_fp8_global(gate_up, gate_up_s, int_group(problem, problem.hidden_dim))
            down_g = int_fp8_global(down, down_s, int_group(problem, problem.intermediate_dim))
    if problem.swizzled:
        if not SUPPORTS_SWIZZLED_SCALES:
            pytest.skip("the SWIZZLE_32_4_4 scale layout is the tcgen05 fast path (CUDA-only)")
        gate_up_s = swizzle_mx_scales(gate_up_s)
        down_s = swizzle_mx_scales(down_s)
    if problem.csf_encoding:
        # E4M3 codes 24 apart (more than the 15 a CSF offset holds): an exception in every expert, of both projections
        gate_up_s[..., 0, :2] = gate_up_s.new_tensor([0.125, 1.0])
        down_s[..., 0, :2] = down_s.new_tensor([0.125, 1.0])
    return gate_up, gate_up_s, gate_up_g, down, down_s, down_g


def _make_moe_inputs(problem: MoEProblem):
    """Random ``(hidden, top_k_index, top_k_weights)`` for the fused-MoE problem shape."""
    hidden = torch.randn(problem.num_tokens, problem.hidden_dim, device=TEST_DEVICE, dtype=problem.dtype)
    top_k_index = torch.randint(
        0,
        problem.num_experts,
        (problem.num_tokens, problem.num_top_k),
        device=TEST_DEVICE,
        dtype=torch.int32,
    )
    if problem.sentinel_fraction > 0:
        # EP: mark a random subset of routed slots non-local with an out-of-range id
        # (num_experts, or -1), which the fused path must skip.
        flat = top_k_index.reshape(-1)
        n_sentinel = int(round(flat.numel() * problem.sentinel_fraction))
        idx = torch.randperm(flat.numel(), device=flat.device)[:n_sentinel]
        flat[idx] = -1 if problem.negative_sentinels else problem.num_experts
    top_k_weights = torch.rand(problem.num_tokens, problem.num_top_k, device=TEST_DEVICE, dtype=problem.dtype)
    return hidden, top_k_index, top_k_weights


def _input_globals(problem: MoEProblem, hidden):
    """The calibrated NVFP4 activation globals per projection, as a checkpoint provides them:
    the gate_up's is the hidden's own amax rule (one value — the hidden is quantized once, before
    routing), the down's a fixed plausible value (the intermediate's amax isn't known pre-run; any
    positive one is self-consistent) sitting above its calibrated amax/(6·448) for these shapes so
    the normalized values only SHRINK — real two-level math rather than a saturated regime. Both
    forwards get the same pair, so a one-sided thread breaks parity. ``expert_globals`` fans the
    down's out per expert (what modelopt writes): the gate_up requant normalizes each row by ITS
    expert's value and the down folds the same one back."""
    if not problem.input_globals:
        return None, None
    gate_up_in_g = (hidden.abs().amax() / (6.0 * 448.0)).clamp(min=1e-30).float().reshape(1)
    down_in_g = torch.full((1,), 1e3, device=hidden.device, dtype=torch.float32)
    if problem.expert_globals:
        fan = torch.linspace(0.5, 2.0, problem.num_experts, device=hidden.device, dtype=torch.float32)
        down_in_g = (down_in_g * fan).contiguous()
    return gate_up_in_g, down_in_g


def _static_scales(problem: MoEProblem, hidden, gate_up, gate_up_s, top_k_index):
    """The calibrated activation scales, derived the way a calibration pass derives them: ``amax /
    448`` of what each GEMM actually sees — the routed hidden states for gate_up, the GLU
    intermediate for down — one per expert, each being its own quantized module, over the tokens
    routed to it. ``None`` on a dynamic problem, which quantizes at runtime instead."""
    if not problem.static:
        return None, None
    if problem.weights in INT_BITS:
        weight = dq_int(gate_up, gate_up_s, group=int_group(problem, problem.hidden_dim))
    elif problem.weights == "nvfp4" and problem.activation_format == "fp8":
        weight = dq_grouped(gate_up, gate_up_s, 32)
    else:
        weight = dequant_gate_up(WEIGHTS[problem.weights], gate_up, gate_up_s).float()
    inter = fused_glu(
        torch.einsum("th,enh->etn", hidden.float(), weight),
        problem.act_fn,
        problem.swiglu_alpha,
        problem.swiglu_limit,
    )
    routed = torch.stack([(top_k_index == e).any(dim=1) for e in range(problem.num_experts)])

    def calibrate(seen):  # (E, T, C) over every token -> (E,) over the ones each expert sees
        max_quant = 127.0 if problem.activation_format == "int8" else 448.0
        return (seen.abs() * routed[..., None]).amax(dim=(1, 2)).div(max_quant).clamp(min=1e-12).float()

    scales = [calibrate(hidden.float().expand(problem.num_experts, -1, -1)), calibrate(inter)]
    return tuple(scale.contiguous() for scale in scales)


def _biases(problem: MoEProblem):
    """The per-expert output biases, ``(E, 2I)`` on gate_up (added before the GLU) and ``(E, H)`` on down, at the
    activation dtype as a checkpoint ships them; ``None`` on a problem without them."""
    if not problem.bias:
        return None, None
    gate_up_bias = torch.randn(
        problem.num_experts, 2 * problem.intermediate_dim, device=TEST_DEVICE, dtype=problem.dtype
    )
    down_bias = torch.randn(problem.num_experts, problem.hidden_dim, device=TEST_DEVICE, dtype=problem.dtype)
    return gate_up_bias, down_bias


def _zero_points(problem: MoEProblem):
    """The integer weights' zero points, one per scale group: ``(E, 2I, H // group)`` on gate_up and
    ``(E, H, I // group)`` on down; ``None`` on a problem without them. Asymmetric recipes (GPTQ ``sym=False``, AWQ)
    store an integer zero point ``z`` per group and decode ``(q - z) * scale``; symmetric ones use the fixed
    midpoint ``2 ** (bits - 1)``."""
    if not problem.zero_points:
        return None, None
    E, H, inter = problem.num_experts, problem.hidden_dim, problem.intermediate_dim
    high = 1 << INT_BITS[problem.weights]
    gate_up_zero = torch.randint(
        0, high, (E, 2 * inter, H // int_group(problem, H)), device=TEST_DEVICE, dtype=torch.uint8
    )
    down_zero = torch.randint(
        0, high, (E, H, inter // int_group(problem, inter)), device=TEST_DEVICE, dtype=torch.uint8
    )
    return gate_up_zero, down_zero


def _common_kwargs(problem: MoEProblem, hidden, top_k_index, gate_up, gate_up_s, gate_up_g, down_g):
    """The kwargs every forward takes: the per-expert biases, the weights' second-level globals and zero points,
    the calibrated activation globals and scales, the GLU knobs, and a model's per-expert output norm. The fused chain
    folds a named norm into its reduce while the unfused reference normalizes the routed rows in
    a pass of their own, so handing both the same weight is what makes that a parity check."""
    gate_up_in_g, down_in_g = _input_globals(problem, hidden)
    gate_up_act_s, down_act_s = _static_scales(problem, hidden, gate_up, gate_up_s, top_k_index)
    norm_weight = (
        torch.randn(problem.hidden_dim, device=TEST_DEVICE, dtype=problem.dtype) * 0.3
        if problem.post_expert_norm
        else None
    )
    gate_up_bias, down_bias = _biases(problem)
    gate_up_zero, down_zero = _zero_points(problem)
    gate_up_pre_scale = down_pre_scale = None
    if problem.pre_quant_scale:
        gate_up_pre_scale = torch.linspace(0.5, 1.5, problem.hidden_dim, device=hidden.device, dtype=hidden.dtype)
        down_pre_scale = torch.linspace(
            0.5, 1.5, problem.num_experts * problem.intermediate_dim, device=hidden.device, dtype=hidden.dtype
        ).view(problem.num_experts, problem.intermediate_dim)
    kwargs = dict(
        gate_up_proj_bias=gate_up_bias,
        down_proj_bias=down_bias,
        gate_up_proj_weight_global_scale=gate_up_g,
        down_proj_weight_global_scale=down_g,
        gate_up_proj_input_global_scale=gate_up_in_g,
        down_proj_input_global_scale=down_in_g,
        gate_up_proj_activation_scale=gate_up_act_s,
        down_proj_activation_scale=down_act_s,
        act_fn=problem.act_fn,
        swiglu_alpha=problem.swiglu_alpha,
        swiglu_limit=problem.swiglu_limit,
        activation_format=problem.activation_format,
        post_expert_norm=problem.post_expert_norm,
        post_expert_norm_weight=norm_weight,
    )
    if problem.weights in INT_BITS:
        kwargs.update(gate_up_proj_weight_zero_point=gate_up_zero, down_proj_weight_zero_point=down_zero)
    if problem.pre_quant_scale:
        kwargs.update(gate_up_proj_pre_quant_scale=gate_up_pre_scale, down_proj_pre_quant_scale=down_pre_scale)
    if problem.activation_scale_ub is not None:
        kwargs["activation_scale_ub"] = problem.activation_scale_ub
    return kwargs


def _fused_tolerance(problem: MoEProblem, ref):
    """``assert_close`` tolerances between two of our launches (or one against the unfused reference). Integer and FP8
    weight-only launches tune independently and can place the group scale differently (SCALE_MODE "tile" rounds each
    dequantized weight, "acc" scales the exact dot): one weight rounding plus the output's own, two output ulps at the
    largest output (a FP8 bias row reached 61184, where one bf16 ulp is 256 but 2^-8 of the max only 239)."""
    atol, rtol = DTYPE_TO_TOL[problem.dtype]
    weight_only = (
        problem.weights in INT_BITS
        and problem.activation_format in (None, "bf16")
        or problem.weights.startswith("fp8")
        and problem.activation_format == "bf16"
    )
    top = ref.float().abs().max().item()
    if weight_only and top > 0:
        atol = max(atol, 2 * torch.finfo(problem.dtype).eps * 2.0 ** math.floor(math.log2(top)))
    return dict(atol=atol, rtol=rtol)


def _assert_fused_correctness(out, ref, problem: MoEProblem):
    """Shape, dtype, and value checks against the unfused reference."""
    assert out.shape == (problem.num_tokens, problem.hidden_dim)
    assert out.dtype == problem.dtype
    torch.testing.assert_close(out, ref, **_fused_tolerance(problem, ref))


def _fused_scales(problem: MoEProblem, gate_up_s, down_s):
    """The fused block's ``(gate_up_proj_scale_inv, down_proj_scale_inv, kwargs)``: the dense
    scales, or under ``csf_encoding`` their CSF fixed streams with the exceptions as kwargs (the
    block decodes them itself; the unfused reference keeps the dense scales)."""
    if not problem.csf_encoding:
        return gate_up_s, down_s, {}
    gate_up_fixed, gate_up_exceptions, gate_up_offsets = prepare_csf(gate_up_s)
    down_fixed, down_exceptions, down_offsets = prepare_csf(down_s)
    return (
        gate_up_fixed,
        down_fixed,
        dict(
            gate_up_proj_scale_exceptions=gate_up_exceptions,
            gate_up_proj_scale_exception_offsets=gate_up_offsets,
            down_proj_scale_exceptions=down_exceptions,
            down_proj_scale_exception_offsets=down_offsets,
        ),
    )


def _run_pair(problem: MoEProblem, fused_fn, unfused_fn):
    if DEVICE_MEMORY_GIB < problem.min_device_memory_gib:
        pytest.skip(f"needs {problem.min_device_memory_gib:g} GiB of device memory")
    torch.manual_seed(0)
    gate_up, gate_up_s, gate_up_g, down, down_s, down_g = _make_moe_weights(problem)
    hidden, top_k_index, top_k_weights = _make_moe_inputs(problem)
    # The decoupled API takes pure block scales + the globals as separate args (nvfp4 weights are
    # two-level; other formats have a bare block scale + None global).
    common = _common_kwargs(problem, hidden, top_k_index, gate_up, gate_up_s, gate_up_g, down_g)
    ref = unfused_fn(hidden, top_k_index, top_k_weights, gate_up, down, gate_up_s, down_s, **common)
    fused_gate_up_s, fused_down_s, csf = _fused_scales(problem, gate_up_s, down_s)
    # The parity holds per GEMM kernel: the reference runs the Triton grouped GEMMs, whose tuned tiles the fused
    # chain shares on the `grouped` path. The `gluon` path matches the swapped tcgen05 tiles bit for bit but not an
    # mma.sync crown (an ulp in ~1e-5 of the outputs), so it has its own test (test_fused_gluon_path).
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(moe.moe_fused_grouped.paths, "forced", "grouped")
        out = maybe_compile(fused_fn, problem.compile)(
            hidden,
            top_k_index,
            top_k_weights,
            gate_up,
            down,
            fused_gate_up_s,
            fused_down_s,
            simulate_unfused=True,
            **common,
            **csf,
        )
    _assert_fused_correctness(out, ref, problem)
    if problem.activation_scale_ub is not None:
        # Check both clipping sites independently: fused and unfused share their quantizer.
        row = WEIGHTS[problem.weights]
        ids = top_k_index.flatten().long()
        aq = quant_dequant_a(hidden, problem.hidden_dim, activation_scale_ub=problem.activation_scale_ub)
        aq = aq.repeat_interleave(problem.num_top_k, dim=0)
        gu = torch.einsum("sk,snk->sn", aq, row["dequant"](gate_up, gate_up_s)[ids]).to(problem.dtype)
        inter = apply_glu(gu[:, 0::2], gu[:, 1::2])
        iq = quant_dequant_a(inter, problem.intermediate_dim, activation_scale_ub=problem.activation_scale_ub)
        rows = torch.einsum("sk,snk->sn", iq, row["dequant"](down, down_s)[ids]).to(problem.dtype)
        torch_ref = (rows.view(problem.num_tokens, problem.num_top_k, -1) * top_k_weights[..., None]).sum(1)
        _assert_fused_correctness(out, torch_ref, problem)


@pytest.mark.kernels_ci
@pytest.mark.skipif(TEST_DEVICE is None, reason="Accelerator not available")
@pytest.mark.parametrize("num_tokens", [300, 1025])
@pytest.mark.parametrize("sentinel_fraction", [0.5, 1.0])
@pytest.mark.parametrize("negative", [False, True], ids=["past_experts", "negative"])
def test_grouped_scheduling_defines_every_route(sentinel_fraction, negative, num_tokens):
    """Both maps are a permutation of the ``S`` routes: the local rows expert-sorted up to ``expert_start[E]``,
    the EP-sentinel routes (another rank's experts, any id outside ``[0, E)``) after them, so a consumer over
    all ``S`` rows reads real slots and tokens."""
    E, T, K = 8, num_tokens, 4
    g = torch.Generator(device=TEST_DEVICE).manual_seed(0)
    expert_ids = torch.randint(0, E, (T, K), device=TEST_DEVICE, generator=g)
    off_rank = torch.rand(T, K, device=TEST_DEVICE, generator=g) < sentinel_fraction
    expert_ids = torch.where(off_rank, -1 if negative else E, expert_ids)
    # the caching allocator hands these freed blocks to the `torch.empty` maps: an unwritten slot reads -1
    poison = [torch.full((T * K,), -1, device=TEST_DEVICE, dtype=torch.int32) for _ in range(2)]
    del poison
    expert_start, gather_idx, scatter_idx = scheduling.compute_grouped_scheduling(expert_ids, E, K)
    local = int((~off_rank).sum())
    assert int(expert_start[-1]) == local
    assert torch.equal(scatter_idx.long().sort().values, torch.arange(T * K, device=TEST_DEVICE))
    assert torch.equal(gather_idx.long(), scatter_idx.long() // K)
    routed = expert_ids.flatten()[scatter_idx.long()]
    assert not bool(scheduling.off_rank(routed[:local], E).any())
    assert bool(scheduling.off_rank(routed[local:], E).all())
    assert torch.equal(routed[:local].sort().values, routed[:local])


@pytest.mark.skipif(TEST_DEVICE is None, reason="Accelerator not available")
@pytest.mark.parametrize("problem", _MOE_PARAMS)
def test_fused_batched(problem):
    """Fused two-kernel MoE (gate_up + activation + requant + down + top-k reduce) via
    ``moe_fused_batched`` vs the unfused reference. ``simulate_unfused`` rounds each
    fused step through the activation dtype so the two agree to reduce order. NVFP4
    decode runs the software/swap arms (the native mxf4nvf4 M=128 staging is
    dot_scaled-only); the ops validate the pairing."""
    _run_pair(problem, moe.moe_fused_batched, moe.moe_unfused_batched)


@pytest.mark.skipif(TEST_DEVICE is None, reason="Accelerator not available")
@pytest.mark.parametrize("problem", _MOE_PARAMS)
def test_fused_grouped(problem):
    """Fused grouped MoE (gather gate_up + activation + requant + grouped down + top-k
    reduce) via ``moe_fused_grouped`` vs the same unfused reference, with
    ``simulate_unfused`` rounding each fused step through the activation dtype."""
    _run_pair(problem, moe.moe_fused_grouped, moe.moe_unfused_grouped)


_PRODUCTION_ARM_PROBLEMS = [
    MoEProblem(weights="mxfp8"),
    MoEProblem(weights="fp8_128x128"),
    MoEProblem(weights="nvfp4", input_globals=True),
    MoEProblem(weights="mxfp8", num_tokens=8, sentinel_fraction=0.875),
    MoEProblem(
        weights="mxfp4", activation_format="bf16", swiglu_alpha=1.702, swiglu_limit=7.0, num_tokens=1, bias=True
    ),
]


@pytest.mark.kernels_ci
@pytest.mark.skipif(TEST_DEVICE is None, reason="Accelerator not available")
@pytest.mark.parametrize(
    "fused_fn, unfused_fn",
    [
        (moe.moe_fused_grouped, moe.moe_unfused_grouped),
        (moe.moe_fused_batched, moe.moe_unfused_batched),
    ],
    ids=["grouped", "batched"],
)
@pytest.mark.parametrize("problem", _PRODUCTION_ARM_PROBLEMS, ids=lambda p: p.id)
def test_fused_production_arm(problem, fused_fn, unfused_fn):
    """The DEPLOYED fused forward (``simulate_unfused=False`` — fp32-accumulate epilogue,
    no per-step rounding) against the unfused reference at a loose tolerance. Every parity
    cell above flips the ``SIMULATE_UNFUSED`` kernel constexpr; this is the only value
    check the production arm itself gets end-to-end (including ``weighted_reduce``'s
    sentinel-skip path under EP)."""
    torch.manual_seed(0)
    gate_up, gate_up_s, gate_up_g, down, down_s, down_g = _make_moe_weights(problem)
    hidden, top_k_index, top_k_weights = _make_moe_inputs(problem)
    common = _common_kwargs(problem, hidden, top_k_index, gate_up, gate_up_s, gate_up_g, down_g)
    ref = unfused_fn(hidden, top_k_index, top_k_weights, gate_up, down, gate_up_s, down_s, **common)
    out = fused_fn(hidden, top_k_index, top_k_weights, gate_up, down, gate_up_s, down_s, **common)
    assert out.shape == ref.shape and out.dtype == ref.dtype
    denom = ref.float().norm().clamp(min=1e-6)
    rel = (out.float() - ref.float()).norm() / denom
    assert rel < 0.05, f"production fused arm diverges from unfused: rel={rel:.3e}"


_GLUON_PROBLEMS = [
    MoEProblem(weights="fp8_128x128", num_tokens=64, num_experts=16, num_top_k=4),
    MoEProblem(weights="fp8_128x128_ue8m0", num_tokens=64, num_experts=16, num_top_k=4),
    MoEProblem(weights="fp8_128x128_ue8m0", num_tokens=64, num_experts=16, num_top_k=4, sentinel_fraction=0.5),
    MoEProblem(weights="fp8_tensor", num_tokens=64, num_experts=16, num_top_k=4, static=True),
    MoEProblem(weights="fp8_rowwise", num_tokens=64, num_experts=16, num_top_k=4),
    MoEProblem(
        weights="mxfp4",
        activation_format="bf16",
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
        num_tokens=64,
        num_experts=16,
        num_top_k=4,
        bias=True,
    ),
]


@pytest.mark.kernels_ci
@pytest.mark.skipif(
    moe.mx_weight_only_matmul_grouped_gluon is None or not is_sm10x(),
    reason="the Gluon grouped kernels need Triton >= 3.9 on sm_10x",
)
@pytest.mark.parametrize("simulate_unfused", [False, True], ids=["fused", "simulate_unfused"])
@pytest.mark.parametrize("problem", _GLUON_PROBLEMS, ids=lambda p: p.id)
def test_fused_gluon_path(problem, simulate_unfused):
    """``moe_fused_grouped``'s ``gluon`` path (persistent Gluon GEMMs) against its Triton ``grouped`` path: the same
    chain and epilogue math (rounding included) on other GEMM kernels, so the tight tolerance holds (under EP too)."""
    torch.manual_seed(0)
    gate_up, gate_up_s, gate_up_g, down, down_s, down_g = _make_moe_weights(problem)
    hidden, top_k_index, top_k_weights = _make_moe_inputs(problem)
    common = _common_kwargs(problem, hidden, top_k_index, gate_up, gate_up_s, gate_up_g, down_g)
    common["simulate_unfused"] = simulate_unfused
    args = (hidden, top_k_index, top_k_weights, gate_up, down, gate_up_s, down_s)
    bound = inspect.signature(moe.moe_fused_grouped).bind(*args, **common)
    bound.apply_defaults()
    assert moe._gluon_grouped_offered(bound.arguments), "the block should be offered the gluon path"
    ref = moe.moe_fused_grouped.paths._run("grouped", args, common)
    out = moe.moe_fused_grouped.paths._run("gluon", args, common)
    _assert_fused_correctness(out, ref, problem)


_TORCH_BASELINE_PROBLEMS = [
    MoEProblem(weights="mxfp8", num_tokens=64),
    MoEProblem(weights="mxfp4", num_tokens=64),
    MoEProblem(weights="nvfp4", num_tokens=64),
    MoEProblem(weights="nvfp4", num_tokens=64, input_globals=True),
    MoEProblem(weights="mxfp8", num_tokens=64, sentinel_fraction=0.875),
]


@pytest.mark.kernels_ci
@pytest.mark.skipif(TEST_DEVICE is None, reason="accelerator (CUDA/XPU) required")
@pytest.mark.parametrize("problem", _TORCH_BASELINE_PROBLEMS, ids=lambda p: p.id)
def test_torch_grouped_baseline(problem):
    """``moe_torch_grouped`` (the cuBLAS ``scaled_grouped_mm`` baseline the bench compares
    against) vs the unfused reference — its correctness otherwise rides only the bench's
    unasserted parity print, and a wrong baseline silently distorts every figure. Weight
    scales go through torchao's rearrange (the baseline's own layout contract)."""
    pytest.importorskip("torchao")
    from torchao.prototype.moe_training.kernels.mxfp8 import (
        triton_mx_block_rearrange_per_group_3d,
    )

    torch.manual_seed(0)
    gate_up, gate_up_s, gate_up_g, down, down_s, down_g = _make_moe_weights(problem)
    hidden, top_k_index, top_k_weights = _make_moe_inputs(problem)
    common = _common_kwargs(problem, hidden, top_k_index, gate_up, gate_up_s, gate_up_g, down_g)
    ref = moe.moe_unfused_grouped(hidden, top_k_index, top_k_weights, gate_up, down, gate_up_s, down_s, **common)

    def preblock(ws):  # the baseline's own layout: torchao's rearrange, done once offline
        return triton_mx_block_rearrange_per_group_3d(ws.view(torch.uint8)).view(ws.dtype)

    out = moe.moe_torch_grouped(
        hidden,
        top_k_index,
        top_k_weights,
        gate_up,
        down,
        preblock(gate_up_s),
        preblock(down_s),
        **common,
    )
    assert out.shape == ref.shape
    denom = ref.float().norm().clamp(min=1e-6)
    rel = (out.float() - ref.float()).norm() / denom
    assert rel < 0.05, f"torch baseline diverges from unfused reference: rel={rel:.3e}"


def _run_compiled_across_shapes(fused_fn, weights):
    """TWO different problems through ONE ``torch.compile(fullgraph=True)`` function
    with no compiler reset in between: the recompile marks the weight shapes
    automatic-dynamic, and the family predicates must still return real bools — a lazy
    SymBool reaching ``is_x(gate) != is_x(down)`` builds a nested symbolic Eq that crashes
    dynamo's ``evaluate_expr`` (the gpt-oss compile failure). ``fullgraph`` so any graph
    break fails loud; the shape pair keeps both contraction dims on different grids. Each
    output is value-checked against the same forward run eager — finite-only would pass a
    compiled path that returns wrong-but-finite numbers (e.g. a decomposed opaque op)."""
    torch.compiler.reset()
    compiled = torch.compile(fused_fn, fullgraph=True)
    if weights in INT_BITS or weights.startswith("fp8"):
        second = MoEProblem(weights=weights, num_tokens=1, hidden_dim=640, intermediate_dim=384, int_group=None)
    else:
        second = MoEProblem(weights=weights, num_tokens=1, hidden_dim=320, intermediate_dim=320)
    for problem in (MoEProblem(weights=weights, num_tokens=1), second):
        torch.manual_seed(0)
        gate_up, gate_up_s, gate_up_g, down, down_s, down_g = _make_moe_weights(problem)
        hidden, top_k_index, top_k_weights = _make_moe_inputs(problem)
        kw = dict(gate_up_proj_weight_global_scale=gate_up_g, down_proj_weight_global_scale=down_g)
        out = compiled(hidden, top_k_index, top_k_weights, gate_up, down, gate_up_s, down_s, **kw)
        ref = fused_fn(hidden, top_k_index, top_k_weights, gate_up, down, gate_up_s, down_s, **kw)
        torch.testing.assert_close(out, ref, **_fused_tolerance(problem, ref), msg=problem.id)


@pytest.mark.kernels_ci
@pytest.mark.skipif(TEST_DEVICE is None, reason="accelerator (CUDA/XPU) required")
@pytest.mark.parametrize("weights", ["mxfp4", "int4", "fp8_128x128", "fp8_rowwise"])
def test_fused_batched_compiles_across_shapes(weights):
    """``moe_fused_batched`` through the shared two-shape compile check (see
    ``_run_compiled_across_shapes`` for the dynamo failure class it guards)."""
    _run_compiled_across_shapes(moe.moe_fused_batched, weights)


@pytest.mark.kernels_ci
@pytest.mark.skipif(TEST_DEVICE is None, reason="accelerator (CUDA/XPU) required")
@pytest.mark.parametrize("weights", ["mxfp4", "int4", "fp8_128x128", "fp8_rowwise"])
def test_fused_grouped_compiles_across_shapes(weights):
    """``moe_fused_grouped`` through the same two-shape compile check — the grouped chain
    additionally puts ``compute_grouped_scheduling`` (an opaque custom op) inside the
    graph, which the batched sibling never exercises."""
    _run_compiled_across_shapes(moe.moe_fused_grouped, weights)


@pytest.mark.skipif(TEST_DEVICE is None, reason="accelerator (CUDA/XPU) required")
@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 32])
@pytest.mark.parametrize("forward", [moe.moe_fused_grouped, moe.moe_fused_batched], ids=["grouped", "batched"])
def test_fused_int4_act_order(forward, num_tokens, fold):
    """The fused MoE chain on act-order GPTQ experts: gate|up gathers hidden's columns by its per-expert K order, and
    the down's order is either gathered at runtime too or folded into the gate|up output rows at load
    (``fold_act_order_into_gate_up``), in which case the down runs in natural order. Reference: the torch chain on
    the weights dequantized in natural K order."""

    torch.manual_seed(0)
    E, H, inter, top_k = 8, 512, 256, 2
    gu, gu_s, gu_z, gu_perm, gu_ref = make_gptq_act_order(2 * inter, H, E)
    dn, dn_s, dn_z, dn_perm, dn_ref = make_gptq_act_order(H, inter, E)
    hidden = torch.randn(num_tokens, H, device=TEST_DEVICE, dtype=torch.bfloat16)
    top_k_index = torch.stack([torch.randperm(E, device=TEST_DEVICE)[:top_k] for _ in range(num_tokens)]).int()
    top_k_weights = torch.rand(num_tokens, top_k, device=TEST_DEVICE, dtype=torch.bfloat16)
    down_perm = dn_perm
    if fold:
        gu, gu_s, gu_z, _ = fold_act_order_into_gate_up(gu, gu_s, gu_z, None, dn_perm)
        down_perm = None
    out = forward(
        hidden,
        top_k_index,
        top_k_weights,
        gu,
        dn,
        gu_s,
        dn_s,
        gate_up_proj_weight_zero_point=gu_z,
        down_proj_weight_zero_point=dn_z,
        gate_up_proj_weight_perm=gu_perm,
        down_proj_weight_perm=down_perm,
    )
    ref = torch.zeros(num_tokens, H, device=TEST_DEVICE)
    for t in range(num_tokens):
        for k in range(top_k):
            e = top_k_index[t, k].long()
            z = hidden[t].float() @ gu_ref[e].T
            h = apply_glu(z[0::2], z[1::2], "silu", None, None).to(torch.bfloat16).float()
            ref[t] += top_k_weights[t, k].float() * (h @ dn_ref[e].T)
    err = ((out.float() - ref).norm() / ref.norm()).item()
    assert err < 1e-2, f"{forward} T={num_tokens} fold={fold}: act-order MoE vs reference {err:.2e}"


@pytest.mark.kernels_ci
@pytest.mark.skipif(TEST_DEVICE is None, reason="accelerator required")
@pytest.mark.parametrize("forward", [moe.moe_fused_batched, moe.moe_fused_grouped])
@pytest.mark.parametrize("mismatch", ["width", "group", "zero", "full_precision"])
def test_fused_int_recipe_mismatch(forward, mismatch):
    """Integer fused blocks reject unsupported mixed recipes before launching either GEMM."""
    problem = MoEProblem(weights="int4")
    gu, gs, _, dn, ds, _ = _make_moe_weights(problem)
    hidden, ids, weights = _make_moe_inputs(problem)
    down_zero = None
    if mismatch == "width":
        dn, ds, _ = WEIGHTS["int2"]["make"](problem.hidden_dim, problem.intermediate_dim, problem.num_experts)
    elif mismatch == "group":
        ds = ds.repeat_interleave(2, dim=-1)
    elif mismatch == "zero":
        down_zero = torch.zeros_like(ds, dtype=torch.uint8)
    else:
        dn = torch.empty(
            problem.num_experts, problem.hidden_dim, problem.intermediate_dim, device=hidden.device, dtype=hidden.dtype
        )
        ds = None
    with pytest.raises(ValueError, match="same integer quantization recipe"):
        forward(hidden, ids, weights, gu, dn, gs, ds, down_proj_weight_zero_point=down_zero)
