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
"""finegrained-kernels bench — the local build against every third-party kernel that runs each
checkpoint format, and against transformers main (the integration finegrained-kernels replaces).

By default the finegrained-kernels arm feeds PRE-SWIZZLED (SWIZZLE_32_4_4) MX weight scales, so
its numbers reflect the tcgen05 fast path (pass ``--no-preswizzle`` for the affine path). Writes
``bench/bench_moe.csv`` (all 3 modes) + ``bench/bench_moe.png`` beside this file.

Rows, each a decode and a prefill panel in the figure (activation-quantized and weight-only
recipes get separate panels):
  quantized           moe_fused_*: MoE experts per checkpoint format, every arm at its best (fused
                      where it has a fused path; transformers@main runs its experts dispatch)
  unquantized (BF16)  the same roster in BF16
  linear quantized    matmul_2d: one qkv-proj-shaped linear per model in its deployment format

Rivals, one module per library under ``arms/`` (each quantizes/prepares with its own stack; parity is checked
against ours; bench/README.md lists every library's arms and formats):
  arms/deepgemm.py         DeepGEMM FP8 / FP4 / BF16 (transformers' integration)
  arms/vllm.py             vLLM fused_moe, Marlin, CUTLASS GEMMs
  arms/humming.py          humming (vLLM's Humming backend)
  arms/flashinfer.py       FlashInfer TRT-LLM routed MoE, CUTLASS fused MoE, mm_fp4 / mm_mxfp8
  arms/pytorch.py          torch.nn.functional.scaled_(grouped_)mm, runtime dequant + BF16 GEMM
  arms/hf_transformers.py  transformers@main (finegrained_fp8) and BF16 grouped_mm / batched_mm
  arms/triton_kernels.py   OpenAI triton_kernels (MXFP4)
  arms/sonicmoe.py, arms/megablocks.py, arms/fbgemm.py
  arms/finegrained.py      ours, plus the dequantize + BF16 GEMM reference arms
Every rival is import-guarded: a missing package skips its arm.

The FP8/FP4 TRT-LLM arms are FlashInfer's ``trtllm_*_routed_moe`` kernels — the backends vLLM's
serving path dispatches to on Blackwell for these quant modes (its own triton fused-MoE
covers bf16 and FP8). Weight prep and activation quant come from THEIR stack,
so each bar is that integration end-to-end.

Integer weight-only examples (synthetic tensors, actual checkpoint recipes/shapes):
  Qwen3-30B-A3B GPTQ INT4 symmetric and AWQ INT4 asymmetric MoE, group 128,
  BF16 runtime; Qwen2.5-7B GPTQ INT4/INT8 and AWQ INT4 QKV, group 128, FP16 runtime.
  vLLM Marlin covers all five; ExLlama (vLLM's adapted backend) covers FP16 GPTQ
  INT4/INT8 dense rows, including its reconstruction+cuBLAS prefill path. FlashInfer TRT-LLM MXINT4 covers symmetric
  BF16 MoE
  with the SAME quantized values, repeating g128 scales into g32; it cannot represent
  AWQ zero points. Packing is offline; routing conversion stays in the timed call.
  Normal runs tune FlashInfer tactics before timing; --smoke uses its default tactic.
  These are layer microbenchmarks, not downloaded-checkpoint accuracy or serving throughput.

ModelOpt NVFP4_SVD dense examples use Gemma-4-31B MLP up/down shapes and rank-32
BF16 corrections, compared against FlashInfer's complete SVDQuant linear. Smoothing,
activation quantization and both correction projections are timed; checkpoint-only factor
transforms are prepared offline. The tensors are synthetic, not loaded checkpoint weights.

Every (row, problem, regime, impl) cell runs in THREE modes:
  eager      do_bench on the plain call
  cudagraph  do_bench_cudagraph (decode's deployment mode)
  compile    torch.compile(mode="max-autotune", fullgraph=True), warmed, then do_bench

CUDA modes rotate banks (MoE: rerouted experts of one stack; dense: weight copies) whose active weights exceed twice L2.
Elapsed latency is normalized per invocation; cache eviction is never timed.

Regimes: decode T=1 and prefill T=8192 (routed through top_k experts; linear rows: M=T).

--smoke: fast everything-compiles pass — FINEGRAINED_AUTOTUNE_CONFIG=fast (unless one is already set)
and a 256-token prefill.

Run: python bench/bench_moe.py                         (all rows, single GPU)
     python bench/bench_moe.py --gpus 8                (8 GPUs take cases from one shared queue, a fresh process
     per case)
     python bench/bench_moe.py --gpus 5 --devices 3,4,5,6,7  (the same queue on GPUs 3-7)
     python bench/bench_moe.py --smoke                 (fast compile check)
     python bench/bench_moe.py --no-preswizzle         (affine MX scales instead of the fast path)
     python bench/bench_moe.py GPTQ AWQ --smoke         (integer weight-only examples)
     python bench/bench_moe.py gpt-oss                 (substring filter on row/problem names)
     python bench/bench_moe.py Llama-4                 (Llama4 rowwise FP8 routed experts + QKV linear)
     python bench/bench_moe.py --replot                (rebuild the figure from bench_moe.csv)
     python bench/bench_moe.py --mock                  (no GPU: random latencies, validates the figure layout)
     python bench/bench_moe.py --help
"""

import csv

import os
import random
import re
import statistics
import subprocess
import threading
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from textwrap import fill

import torch

from torch.nn.functional import ScalingType, SwizzleType, scaled_mm

from common import (
    ACCELERATOR,
    ARGS,
    DEVICE,
    DEVICE_MASK_ENV,
    FILTERS,
    GPUS,
    MOCK,
    ONLY_ARMS,
    PRESWIZZLE,
    REPLOT,
    SMOKE,
    TRUSTED,
    _HERE,
    _MX_WEIGHTS,
    _SHARD,
    _activation_format,
    _dequant_weight,
    _glu,
    _mark_static,
    _quantized_acts,
    _static_act_kwargs,
    hubs,
)
import finegrained_kernels as fgm
from finegrained_kernels.autotune.timing import active_experts, do_bench, free_device_bytes, rotation_count
from finegrained_kernels.quant import fp8_act_quant_tensor_wide
from finegrained_kernels.quant import nvfp4_act_quant
from kernels import get_kernel
from utils import INT_BITS, WEIGHTS, dq_grouped, dq_int, dq_nvfp4_two_level, make_weights
from arms.finegrained import _fg_dequant, loadtime_dequant_arm, moe_fused_arm, moe_unfused_arm, runtime_dequant_arm
from arms.pytorch import dequantize_fp8_weight, rowwise_moe_arm, torch_arm, torch_weight_only_arm
from arms.fbgemm import _fbgemm_rowwise, _fbgemm_rowwise_grouped, _fbgemm_rowwise_quant
from arms.hf_transformers import transformers_arm, transformers_main_arm
from arms.deepgemm import deepgemm_arm, deepgemm_bf16_arm, deepgemm_fp8_fp4_linear
from arms.sonicmoe import sonicmoe_arm
from arms.triton_kernels import _tfmx, triton_kernels_arm
from arms.megablocks import megablocks_arm
from arms.vllm import (
    _exllama_weight,
    _marlin_type,
    _marlin_weight,
    _vllm_linear_arm,
    _vllm_scaled_mm,
    _vllm_swigluoai,
    _vllm_tensor_quant,
    apply_fp8_marlin_linear,
    apply_gptq_marlin_linear,
    fused_marlin_moe,
    gptq_gemm,
    marlin_make_workspace_new,
    marlin_moe_arm,
    marlin_weight_only_arm,
    prepare_fp8_layer_for_marlin,
    vllm_fused_experts,
    vllm_moe_arm,
)
from arms.humming import _humming, _humming_linear_arm, humming_moe_arm
from arms.flashinfer import (
    _fi_cutlass_moe,
    _fi_mm_fp4,
    _flashinfer_linear_arm,
    flashinfer_autotune,
    flashinfer_cutlass_moe_arm,
    flashinfer_int4_arm,
    flashinfer_svdquant_linear,
    trtllm_fp8_block_scale_routed_moe,
    trtllm_moe_arm,
    trtllm_mxint4_block_scale_routed_moe,
    trtllm_per_tensor_arm,
)


def _torch_arm_enlisted(cfg):
    """Whether a MoE row runs the ``torch`` (``F.scaled_grouped_mm``) arm: same-family MX weights and
    quantized activations, the only forms scaled_grouped_mm expresses (see the MoE row's arm list)."""
    return _quantized_acts(cfg) and cfg["weights"] in _MX_WEIGHTS and cfg["activation_format"] is None


# kernels-community/nvfp4-gemm — the dense NVFP4 GEMM behind transformers' `NVFP4Linear`
# (upstream #47883). Linear-only: it never sees an MoE, because experts are fused 3-D
# parameters rather than nn.Linear. Benched here two ways — as a 2D GEMM against our
# matmul_2d (apples to apples), and looped per expert over the routed rows, which is what
# an MoE would cost if it were served by that integration.
try:
    from transformers.integrations.hub_kernels import lazy_load_kernel as _hub_kernel  # noqa: E402

    hubs.nvfp4_gemm = None  # loaded only by an NVFP4 dense task
except Exception:
    hubs.nvfp4_gemm = None


# FlashInfer TRT-LLM fused MoE (NVIDIA's Blackwell serving kernels) — installed --no-deps
# (its PyPI pin would downgrade torch; the JIT has no torch ABI coupling). JIT needs
# CUDA_HOME >= 12.8 at first compile; the built module is cached under ~/.cache/flashinfer.
# CUDA_HOME gates two baselines that BUILD at run time (DeepGEMM JITs with nvcc, TRT-LLM/
# flashinfer with ninja), and a bad one empties their cells silently — 68 blank cells before
# anyone notices at plot time. Check it up front and say so. The window is narrow: DeepGEMM
# refuses < 12.9 on SM100, and 13.0 fails TRT-LLM's ninja build + a DeepGEMM compiler assert,
# so 12.9 is what serves both (measured 2026-08-21, B200).
def _check_cuda_home():
    home = os.environ.get("CUDA_HOME", "")
    nvcc = os.path.join(home, "bin", "nvcc") if home else ""
    if not (nvcc and os.path.exists(nvcc)):
        print(
            f"[bench] WARNING: no nvcc at CUDA_HOME={home!r} — the deepgemm and trtllm arms "
            f"cannot build and their cells will be EMPTY. Set CUDA_HOME to a 12.9 toolkit."
        )
        return
    try:
        out = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=30).stdout
        ver = tuple(int(x) for x in out.split("release ")[1].split(",")[0].split("."))
    except Exception:
        return
    if ver < (12, 9):
        print(
            f"[bench] WARNING: nvcc {ver[0]}.{ver[1]} at {home} — DeepGEMM needs >= 12.9 on "
            f"SM100; its cells will be EMPTY."
        )
    elif ver >= (13, 0):
        print(
            f"[bench] WARNING: nvcc {ver[0]}.{ver[1]} at {home} — 13.x fails TRT-LLM's ninja "
            f"build and DeepGEMM's compiler assert; 12.9 serves both."
        )


if not (MOCK or REPLOT):
    _check_cuda_home()

DECODE_TOKENS = 1
BATCH_TOKENS = 64
PREFILL_TOKENS = 256 if SMOKE else 8192
# (regime, tokens, MoE through the grouped kernels). "batch" is serving decode at a batch of 64: a few
# routed rows per expert, where re-reading an expert's weights per row (the batched kernels) loses
# to tiling its rows together.
REGIMES = tuple(
    r
    for r in (("decode", DECODE_TOKENS, False), ("batch", BATCH_TOKENS, True), ("prefill", PREFILL_TOKENS, True))
    if ARGS.regimes is None or r[0] in ARGS.regimes.split(",")
)
REGIME_TOKENS = {"decode": DECODE_TOKENS, "batch": BATCH_TOKENS, "prefill": PREFILL_TOKENS}

# fixed left-to-right model order for every figure row (matched by base-model prefix,
# so GLM-5.2-NVFP4 and GLM-5.2 both land in the GLM-5.2 slot). Roughly most-baseline-
# support first, finegrained-kernels-only (GPT-OSS, GLM-NVFP4) last.
CANONICAL_MODEL_ORDER = [
    "DeepSeek-V4",
    "DeepSeek-V3",
    "MiniMax-M3",
    "GPT-OSS-120B",
    "GLM-5.2",
    "Mistral-4",
    "Llama-4-Scout",
    "Qwen3-30B-A3B",
    "Qwen2.5-7B",
    "Gemma-4-31B",
    "nemotron-diff",  # yury-kapoyko/nemotron-diff-vlm-8b-w4a8_awq (ModelOpt W4A8 AWQ)
    "unknown model",  # synthetic shapes with no published checkpoint
]

# Low-VRAM parts run the same recipes and baselines at /8 experts, /2 dims, INSTEAD OF the
# full roster rather than alongside it. Selected off the device, not a knob, so a small part
# can't silently be benched on the full roster (or vice versa).
#
# The threshold is set by the largest row's BUILD peak, not by its steady-state footprint:
# build() materializes the pre-quant weights in fp32, and the E256 H4096 I2048 gate_up grid
# alone is 256 * 2I * H * 4B = 17.2 GiB, with the quantize step live at roughly twice that
# before the fp32 copy is freed. 64 GiB keeps a margin over that peak and puts every 32/48 GiB
# part on the small roster while 80 GiB+ datacenter parts (where these kernels are tested)
# keep the full one.
FULL_ROSTER_MIN_VRAM = 64 * 1024**3
_TOTAL_VRAM = ACCELERATOR.get_device_properties(0).total_memory
SMALL_GEOMETRY = _TOTAL_VRAM < FULL_ROSTER_MIN_VRAM


FULL_MOE_PROBLEMS = {
    "deepseek-ai/DeepSeek-V4-Base FP8 block-dyn W8A8 ue8m0 (E256 H4096 I2048 top6)": dict(
        # config.json: fp8 e4m3, scale_fmt ue8m0, weight_block_size [128,128], dynamic acts.
        # Same expert geometry as the MXFP4 V4 row below — the difference is the deployed
        # format, so the two rows isolate W4A8 vs W8A8 on identical shapes. UE8M0 scales are
        # what DeepGEMM's SM100 experts kernel wants, so unlike the V3 fp32 row it gets a
        # deepgemm baseline. (Router is sqrtsoftplus upstream; the bench's shared softmax
        # top-k feeds every arm the same weights, so it does not affect the comparison.)
        E=256,
        H=4096,
        I=2048,
        top_k=6,
        weights="fp8_128x128_ue8m0",
        activation_format=None,
        baselines=("transformers@main", "deepgemm", "vllm", "trtllm", "humming"),
        fp8_block=[128, 128],
        block_size=(128, 128),
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
    ),
    "deepseek-ai/DeepSeek-V4 MXFP4 W4A8 (E256 H4096 I2048 top6)": dict(
        E=256,
        H=4096,
        I=2048,
        top_k=6,
        weights="mxfp4",
        activation_format="mxfp8",
        baselines=("transformers@main", "deepgemm", "trtllm", "humming"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
    ),
    "openai/GPT-OSS-120B MXFP4 W4A16 (E128 H2880 I2880 top4)": dict(
        # GPT-OSS deploys mxfp4 WEIGHTS with BF16 activations (W4A16) — transformers' matmul_ogs does
        # a bf16-act x mxfp4-weight matmul (fp4 weight upcast in-MMA). fgm runs the SAME format via the
        # dedicated weight-only kernels (activation_format="bf16": raw bf16 acts, mxfp4 weight upcast to bf16
        # per-group in-loop, plain bf16 dot). The triton_kernels baseline is the reference W4A16.
        E=128,
        H=2880,
        I=2880,
        top_k=4,
        weights="mxfp4",
        activation_format="bf16",
        baselines=("trtllm", "vllm_marlin", "humming"),
        fused_extra=("triton_kernels",),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
    ),
    "nvidia/GLM-5.2-NVFP4 W4A4 (E256 H6144 I2048 top8)": dict(
        E=256,
        H=6144,
        I=2048,
        top_k=8,
        weights="nvfp4",
        activation_format=None,
        baselines=("trtllm", "flashinfer_cutlass_moe"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
    ),
    "deepseek-ai/DeepSeek-V3 FP8 block-dyn W8A8 fp32 (E256 H7168 I2048 top8)": dict(
        # DeepSeek-V3 experts deploy fp32 block scales (software rescale). DeepGEMM's SM100
        # experts kernel requires UE8M0 and fails loud on fp32, so no deepgemm baseline here.
        E=256,
        H=7168,
        I=2048,
        top_k=8,
        weights="fp8_128x128",
        activation_format=None,
        baselines=("transformers@main", "vllm", "trtllm", "humming"),
        fp8_block=[128, 128],
        block_size=(128, 128),
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
    ),
    "mistralai/Mistral-4 FP8 per-tensor W8A8 static (E128 H4096 I2048 top4)": dict(
        # The only shipped STATIC scheme: its conversion script asserts qscheme_act == "TENSOR"
        # and writes weight_block_size None, so both levels are per tensor — per-expert weight
        # scales and a calibrated activation scale per expert in place of the runtime one.
        # vLLM and TRT-LLM's per-tensor entry point are the comparable arms (vLLM parity 4e-3).
        E=128,
        H=4096,
        I=2048,
        top_k=4,
        weights="fp8_tensor",
        activation_format=None,
        static=True,
        # trtllm rides their per_tensor entry point (`trtllm_fp8_per_tensor_scale_moe`), which
        # routes internally — it rejects the packed precomputed routing the block-scale arms
        # pass (it asserts routing_logits dim1 == num_experts), so it takes the logits and
        # Default routing to match the bench's.
        baselines=("vllm", "trtllm", "humming"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
    ),
    "MiniMaxAI/MiniMax-M3 MXFP8 (E128 H6144 I3072 top4)": dict(
        # No TRT-LLM arm: this row's activation is the clamped/scaled SwiGLU (alpha 1.702,
        # limit 7.0) and their fp8-block kernel answers a different function with those scalars
        # (see the gate in _run_task) — their fp4 kernel implements them, so GPT-OSS keeps its arm.
        # Re-checked on FlashInfer 0.6.18: its MXFP8 setup also rejects this shape.
        E=128,
        H=6144,
        I=3072,
        top_k=4,
        weights="mxfp8",
        activation_format=None,
        baselines=("transformers@main", "humming"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
    ),
    "meta-llama/Llama-4-Scout-17B-16E-Instruct FP8 rowwise (E16 H5120 I8192 top1)": dict(
        # hugging-quants/Llama-4-Scout-17B-16E-Instruct-fbgemm: one scale per weight row,
        # dynamic per-token activations. Compare routed experts only: sigmoid input routing
        # is prepared once for all arms; the router projection and shared expert are excluded.
        E=16,
        H=5120,
        I=8192,
        top_k=1,
        weights="fp8_rowwise",
        activation_format="fp8",
        baselines=("torch_rowwise", "fbgemm", "vllm", "humming"),
        fp8_block=None,
        block_size=(1, 5120),
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
        router_weight_on_input=True,
        weight_std=0.02,
        activation_scale_ub=1200.0,
    ),
    "unknown model FP8 W8A16 tensor (E128 H6144 I6144 top4)": dict(
        E=128,
        H=6144,
        I=6144,
        top_k=4,
        weights="fp8_tensor",
        activation_format="bf16",
        baselines=("finegrained-kernels-unfused", "torch_weight_only", "marlin", "humming"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
        weight_std=0.02,
    ),
    "unknown model FP8 W8A16 block128 (E128 H6144 I6144 top4)": dict(
        E=128,
        H=6144,
        I=6144,
        top_k=4,
        weights="fp8_128x128",
        activation_format="bf16",
        baselines=("finegrained-kernels-unfused", "torch_weight_only", "marlin", "humming"),
        fp8_block=[128, 128],
        block_size=(128, 128),
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
        weight_std=0.02,
    ),
    # Synthetic weights in published checkpoint recipes, not downloaded model weights. Both
    # Qwen3 rows run BF16 activations/scales; GPTQ's config defaults FP16, so this is the
    # equivalent --dtype bfloat16 serving setting. Router renormalization matches Qwen3.
    # https://huggingface.co/Qwen/Qwen3-30B-A3B-GPTQ-Int4/blob/main/config.json
    # https://huggingface.co/QuantTrio/Qwen3-30B-A3B-Thinking-2507-AWQ/blob/main/config.json
    "Qwen/Qwen3-30B-A3B-GPTQ-Int4 W4A16 g128 sym BF16 (E128 H2048 I768 top8)": dict(
        E=128,
        H=2048,
        I=768,
        top_k=8,
        weights="int4",
        activation_format="bf16",
        group=128,
        asymmetric=False,
        dtype=torch.bfloat16,
        renormalize=True,
        baselines=("vllm_marlin", "flashinfer_mxint4", "humming"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
    ),
    "QuantTrio/Qwen3-30B-A3B-Thinking-2507-AWQ W4A16 g128 asym BF16 (E128 H2048 I768 top8)": dict(
        E=128,
        H=2048,
        I=768,
        top_k=8,
        weights="int4",
        activation_format="bf16",
        group=128,
        asymmetric=True,
        dtype=torch.bfloat16,
        renormalize=True,
        baselines=("vllm_marlin", "humming"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
    ),
}
# BF16 reference roster: one shape per base model.
FULL_BF16_PROBLEMS = {
    "deepseek-ai/DeepSeek-V4 BF16 (E256 H4096 I2048 top6)": dict(
        E=256,
        H=4096,
        I=2048,
        top_k=6,
        weights="bf16",
        activation_format=None,
        baselines=("transformers", "sonicmoe", "vllm", "deepgemm_bf16"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
    ),
    "openai/GPT-OSS-120B BF16 (E128 H2880 I2880 top4)": dict(
        E=128,
        H=2880,
        I=2880,
        top_k=4,
        weights="bf16",
        activation_format=None,
        baselines=("transformers", "sonicmoe", "vllm", "deepgemm_bf16"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
    ),
    "zai-org/GLM-5.2 BF16 (E256 H6144 I2048 top8)": dict(
        E=256,
        H=6144,
        I=2048,
        top_k=8,
        weights="bf16",
        activation_format=None,
        baselines=("transformers", "sonicmoe", "vllm", "deepgemm_bf16"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
    ),
    "deepseek-ai/DeepSeek-V3 BF16 (E256 H7168 I2048 top8)": dict(
        E=256,
        H=7168,
        I=2048,
        top_k=8,
        weights="bf16",
        activation_format=None,
        baselines=("transformers", "sonicmoe", "vllm", "deepgemm_bf16"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
    ),
    "MiniMaxAI/MiniMax-M3 BF16 (E128 H6144 I3072 top4)": dict(
        E=128,
        H=6144,
        I=3072,
        top_k=4,
        weights="bf16",
        activation_format=None,
        baselines=("transformers", "sonicmoe", "vllm", "deepgemm_bf16"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
    ),
}
# Every row above at /8 experts and /2 dims: same weight format, same baselines,
# same activation. Only the geometry shrinks, so a low-VRAM part can cover most of the recipes.
SMALL_MOE_PROBLEMS = {
    "deepseek-ai/DeepSeek-V4-Base FP8 block-dyn W8A8 ue8m0 (E32 H2048 I1024 top6)": dict(
        E=32,
        H=2048,
        I=1024,
        top_k=6,
        weights="fp8_128x128_ue8m0",
        activation_format=None,
        baselines=("transformers@main", "deepgemm", "vllm", "trtllm", "humming"),
        fp8_block=[128, 128],
        block_size=(128, 128),
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
    ),
    "deepseek-ai/DeepSeek-V4 MXFP4 W4A8 (E32 H2048 I1024 top6)": dict(
        E=32,
        H=2048,
        I=1024,
        top_k=6,
        weights="mxfp4",
        activation_format="mxfp8",
        baselines=("transformers@main", "deepgemm", "trtllm", "humming"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
    ),
    # H/I stay at full size: 2880/2 = 1440 is not a multiple of any BLOCK_SIZE_K in the BF16
    # autotune grid, so halving them takes the row out of the kernel's legal K set entirely.
    # Only the expert count shrinks here.
    "openai/GPT-OSS-120B MXFP4 W4A16 (E16 H2880 I2880 top4)": dict(
        E=16,
        H=2880,
        I=2880,
        top_k=4,
        weights="mxfp4",
        activation_format="bf16",
        baselines=("trtllm", "humming"),
        fused_extra=("triton_kernels",),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
    ),
    # No NVFP4 row: the format's scales are the SWIZZLE_32_4_4 tcgen05 layout, so it is a
    # CUDA-only path — a small-geometry stand-in would only ever record a crash. GLM-5.2 stays
    # covered here through its BF16 row.
    "deepseek-ai/DeepSeek-V3 FP8 block-dyn W8A8 fp32 (E32 H3584 I1024 top8)": dict(
        E=32,
        H=3584,
        I=1024,
        top_k=8,
        weights="fp8_128x128",
        activation_format=None,
        baselines=("transformers@main", "vllm", "trtllm", "humming"),
        fp8_block=[128, 128],
        block_size=(128, 128),
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
    ),
    "MiniMaxAI/MiniMax-M3 MXFP8 (E16 H3072 I1536 top4)": dict(
        E=16,
        H=3072,
        I=1536,
        top_k=4,
        weights="mxfp8",
        activation_format=None,
        baselines=("transformers@main", "humming"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
    ),
}
SMALL_BF16_PROBLEMS = {
    "deepseek-ai/DeepSeek-V4 BF16 (E32 H2048 I1024 top6)": dict(
        E=32,
        H=2048,
        I=1024,
        top_k=6,
        weights="bf16",
        activation_format=None,
        baselines=("transformers", "sonicmoe", "vllm", "deepgemm_bf16"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
    ),
    "openai/GPT-OSS-120B BF16 (E16 H2880 I2880 top4)": dict(
        E=16,
        H=2880,
        I=2880,
        top_k=4,
        weights="bf16",
        activation_format=None,
        baselines=("transformers", "sonicmoe", "vllm", "deepgemm_bf16"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
    ),
    "zai-org/GLM-5.2 BF16 (E32 H3072 I1024 top8)": dict(
        E=32,
        H=3072,
        I=1024,
        top_k=8,
        weights="bf16",
        activation_format=None,
        baselines=("transformers", "sonicmoe", "vllm", "deepgemm_bf16"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
    ),
    "deepseek-ai/DeepSeek-V3 BF16 (E32 H3584 I1024 top8)": dict(
        E=32,
        H=3584,
        I=1024,
        top_k=8,
        weights="bf16",
        activation_format=None,
        baselines=("transformers", "sonicmoe", "vllm", "deepgemm_bf16"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=None,
        swiglu_limit=None,
    ),
    "MiniMaxAI/MiniMax-M3 BF16 (E16 H3072 I1536 top4)": dict(
        E=16,
        H=3072,
        I=1536,
        top_k=4,
        weights="bf16",
        activation_format=None,
        baselines=("transformers", "sonicmoe", "vllm", "deepgemm_bf16"),
        fp8_block=None,
        block_size=None,
        act="silu",
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
    ),
}

# Keep these modest integer expert banks at their actual geometry on smaller GPUs too.
SMALL_MOE_PROBLEMS.update({p: c for p, c in FULL_MOE_PROBLEMS.items() if c["weights"] in INT_BITS})

MOE_PROBLEMS = SMALL_MOE_PROBLEMS if SMALL_GEOMETRY else FULL_MOE_PROBLEMS
BF16_PROBLEMS = SMALL_BF16_PROBLEMS if SMALL_GEOMETRY else FULL_BF16_PROBLEMS
# the roster is picked off the device, so say which one ran: the two are not comparable, and a
# figure carrying the small geometry must not be read as the full roster's numbers
print(
    f"[bench] {DEVICE} has {_TOTAL_VRAM / 1024**3:.1f} GiB -> "
    f"{'small' if SMALL_GEOMETRY else 'full'} roster "
    f"({len(MOE_PROBLEMS)} quantized + {len(BF16_PROBLEMS)} bf16 rows)"
)

LINEAR_PROBLEMS = {
    "deepseek-ai/DeepSeek-V4 qkv FP8 W8A8 ue8m0 (N=12288 K=4096)": dict(
        # DeepSeek-V4's attention deploys block-FP8 W8A8 with UE8M0 (power-of-two) scales
        # (only the EXPERTS are mixed W4A8) — routes through the tcgen05 dot_scaled arm.
        # K=4096 is on the 128 grid, so DeepGEMM FP8 runs it.
        N=12288,
        K=4096,
        weights="fp8_128x128_ue8m0",
        activation_format=None,
        block=[128, 128],
        baselines=("deepgemm", "vllm_mm", "humming"),
    ),
    # GPT-OSS deploys MXFP4 in experts; dense GPTQ/AWQ examples follow below.
    "nvidia/GLM-5.2-NVFP4 qkv W4A4 (N=18432 K=6144)": dict(
        N=18432,
        K=6144,
        weights="nvfp4",
        activation_format=None,
        # vLLM's CUTLASS FP4 GEMM and FlashInfer's mm_fp4 (CUTLASS backend), each quantizing the
        # BF16 weight with its own NVFP4 quantizer (FlashInfer's trtllm backend wants pre-shuffled weights)
        block=None,
        baselines=("vllm_mm", "flashinfer_mm"),
    ),
    "deepseek-ai/DeepSeek-V3 qkv FP8 W8A8 fp32 128x128 (N=21504 K=7168)": dict(
        # DeepSeek-V3 deploys fp32 block scales everywhere (software rescale, not dot_scaled).
        # No deepgemm baseline, for the same reason the V3 MoE row has none: its SM100 path can
        # only consume UE8M0, so the linear rounds each fp32 block scale to a power of two — up to
        # 2x per block, measured 0.53 relative vs every other arm (0.001 on the UE8M0 row below).
        # That is a different computation, so timing it here would compare unlike work; the honest
        # UE8M0 deepgemm comparison is the DeepSeek-V4 qkv row.
        N=21504,
        K=7168,
        weights="fp8_128x128",
        activation_format=None,
        # vLLM's CUTLASS block-FP8 GEMM reads the fp32 block scales as they are
        block=[128, 128],
        baselines=("vllm_mm", "humming"),
    ),
    # the dense half of the same per-tensor STATIC export as the Mistral-4 MoE row: its qkv
    # linears carry per-tensor weights and a calibrated activation scale, on the 2D op. N is the
    # fused qkv width from the model config (32 q heads + 32 kv heads, all 128-wide, hidden 4096).
    # DeepGEMM's fp8 arms are block-scaled, but torch's TensorWise scaled_mm is exactly this quantization
    # granularity, so `torch_mm` bars
    # it. The local arm ROUTES to that same cuBLAS call, so the two are expected to coincide —
    # their diverging is the regression signal.
    "mistralai/Mistral-4 qkv FP8 per-tensor W8A8 static (N=12288 K=4096)": dict(
        N=12288,
        K=4096,
        weights="fp8_tensor",
        activation_format=None,
        block=None,
        baselines=("vllm_mm", "humming"),
        static=True,  # vLLM: cutlass_scaled_mm, per-tensor scales
    ),
    "MiniMaxAI/MiniMax-M3 qkv MXFP8 W8A8 (N=18432 K=6144)": dict(
        N=18432,
        K=6144,
        weights="mxfp8",
        activation_format=None,
        # DeepGEMM FP8 is 128-block, not group-32 MX; FlashInfer's mm_mxfp8 (CUTLASS) is
        block=None,
        baselines=("flashinfer_mm", "humming"),
    ),
    "meta-llama/Llama-4-Scout-17B-16E-Instruct qkv FP8 rowwise (N=7168 K=5120)": dict(
        # Scout uses GQA: (40 query heads + 2 * 8 KV heads) * head_dim 128.
        N=7168,
        K=5120,
        weights="fp8_rowwise",
        activation_format="fp8",
        block=None,
        baselines=("fbgemm", "vllm_mm", "humming"),
        weight_std=0.02,
        activation_scale_ub=1200.0,
    ),
    "unknown model FP8 W8A16 tensor linear (N=8192 K=6144)": dict(
        N=8192,
        K=6144,
        weights="fp8_tensor",
        activation_format="bf16",
        block=None,
        baselines=("torch_weight_only", "marlin", "humming"),
        weight_std=0.02,
    ),
    "unknown model FP8 W8A16 block128 linear (N=8192 K=6144)": dict(
        N=8192,
        K=6144,
        weights="fp8_128x128",
        activation_format="bf16",
        block=[128, 128],
        baselines=("torch_weight_only", "marlin", "humming"),
        weight_std=0.02,
    ),
    # Actual fused QKV width, including GQA: (28 Q + 2 * 4 KV) * 128 = 4608,
    # rather than the 3H proxy used by the older rows. Each checkpoint quantizes Q/K/V.
    # https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4/blob/main/config.json
    # https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8/blob/main/config.json
    # https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/main/config.json
    "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 qkv W4A16 g128 sym FP16 (N=4608 K=3584)": dict(
        N=4608,
        K=3584,
        weights="int4",
        activation_format="bf16",
        group=128,
        asymmetric=False,
        dtype=torch.float16,
        block=None,
        baselines=("vllm_marlin", "vllm_exllama", "humming"),
    ),
    "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8 qkv W8A16 g128 sym FP16 (N=4608 K=3584)": dict(
        N=4608,
        K=3584,
        weights="int8",
        activation_format="bf16",
        group=128,
        asymmetric=False,
        dtype=torch.float16,
        block=None,
        baselines=("vllm_marlin", "vllm_exllama", "humming"),
    ),
    "Qwen/Qwen2.5-7B-Instruct-AWQ qkv W4A16 g128 asym FP16 (N=4608 K=3584)": dict(
        N=4608,
        K=3584,
        weights="int4",
        activation_format="bf16",
        group=128,
        asymmetric=True,
        dtype=torch.float16,
        block=None,
        baselines=("vllm_marlin", "humming"),
    ),
    # Native ModelOpt payload verified from this checkpoint's header: Q=4096, K=V=1024,
    # signed INT4 across output-row pairs, FP32 group128 scales and scalar input_scale/weight_scale_2.
    # https://huggingface.co/yury-kapoyko/nemotron-diff-vlm-8b-w4a8_awq/blob/main/hf_quant_config.json
    "yury-kapoyko/nemotron-diff-vlm-8b-w4a8_awq ModelOpt QKV W4A8 g128 sym BF16 (N=6144 K=4096)": dict(
        N=6144,
        K=4096,
        weights="int4",
        activation_format="fp8",
        group=128,
        asymmetric=False,
        dtype=torch.bfloat16,
        block=None,
        baselines=("humming",),
        static=True,
    ),
    # ModelOpt NVFP4_SVD checkpoint: actual MLP dimensions and BF16 rank-32 correction.
    # https://huggingface.co/AEON-7/Gemma-4-31B-it-DECKARD-HERETIC-Uncensored-NVFP4-SVDQuant
    "Gemma-4-31B ModelOpt SVDQuant up r32 (N=21504 K=5376)": dict(
        N=21504,
        K=5376,
        weights="nvfp4",
        activation_format="nvfp4",
        svdquant_rank=32,
        block=None,
        baselines=("flashinfer_svdquant",),
    ),
    "Gemma-4-31B ModelOpt SVDQuant down r32 (N=5376 K=21504)": dict(
        N=5376,
        K=21504,
        weights="nvfp4",
        activation_format="nvfp4",
        svdquant_rank=32,
        block=None,
        baselines=("flashinfer_svdquant",),
    ),
}
MODES = ["eager", "cudagraph", "compile"]
CACHE_POLICY = "rotating_gt_2l2" if DEVICE == "cuda" else "backend_default"

# Picked for separation, not by vendor: a 10-color palette (greedy max-min OKLab distance) assigned so
# that arms sharing a panel never share a color (every panel's all-pairs dE >= 15.6, colorblind dE
# >= 11.4). finegrained-kernels is the fixed blue and the most distinct color in every panel: every
# other color stays >= 22 dE from it. A color may name different arms in different panels, so each
# panel carries its own legend.
IMPL_COLORS = {
    "finegrained-kernels": "#1f63c6",
    "deepgemm": "#77ee00",
    "deepgemm_bf16": "#77ee00",
    "vllm": "#00aa99",
    "trtllm": "#dd0000",
    "trtllm_per_tensor": "#dd0000",
    "transformers@main": "#dd8800",
    "torch": "#aa88ff",
    "torch_rowwise": "#aaddaa",
    "flashinfer_cutlass_moe": "#aa0066",
    "fbgemm": "#660044",
    "finegrained-kernels-unfused": "#00aa99",
    "marlin": "#77ee00",
    "vllm_marlin": "#ffaaff",
    "flashinfer_mxint4": "#dd8800",
    "torch_weight_only": "#660044",
    "triton_kernels": "#aa88ff",
    "torch_mm": "#dd0000",
    "nvfp4_gemm": "#00aa99",
    "vllm_mm": "#dd8800",
    "flashinfer_mm": "#aa88ff",
    "flashinfer_svdquant": "#aaddaa",
    "vllm_exllama": "#dd0000",
    "sonicmoe": "#dd0000",
    "transformers": "#ffaaff",
    "megablocks": "#660044",
    # an 11th color: humming shares panels with every palette color somewhere (OKLab dE >= 36
    # from all ten, 54 from finegrained-kernels)
    "humming": "#000000",
    # the two reference arms: greys, so the measured stacks keep the palette
    "runtime_dequant": "#999999",
    "loadtime_dequant": "#cccccc",
}


_IMPL_LABELS = {
    "finegrained-kernels-unfused": "finegrained-kernels unfused",
    "torch_weight_only": "torch runtime dequant + BF16 GEMM",
    "marlin": "vLLM Marlin FP8 W8A16",
    "torch": "torch.nn.functional.scaled_grouped_mm",
    "torch_rowwise": "torch.nn.functional.scaled_mm (per expert)",
    "fbgemm": "FBGEMM / MSLK",
    "torch_mm": "torch.nn.functional.scaled_mm",
    "nvfp4_gemm": "nvfp4-gemm",
    "vllm_exllama": "ExLlama (vLLM)",
    "vllm_marlin": "vLLM Marlin",
    "flashinfer_mxint4": "FlashInfer TRT-LLM MXINT4",
    "vllm": "vLLM fused_moe",
    "vllm_mm": "vLLM CUTLASS",
    "trtllm": "FlashInfer TRT-LLM",
    "flashinfer_mm": "FlashInfer",
    "flashinfer_cutlass_moe": "FlashInfer CUTLASS",
    "flashinfer_svdquant": "FlashInfer SVDQuant",
    "humming": "humming (vLLM)",
    "runtime_dequant": "runtime dequant + BF16 GEMM",
    "loadtime_dequant": "loadtime dequant + BF16 GEMM",
}
# transformers' BF16 experts forward is batched_mm at decode, grouped_mm from a batch up
_TRANSFORMERS_LABELS = {
    "decode": "torch.bmm",
    "batch": "torch.nn.functional.grouped_mm",
    "prefill": "torch.nn.functional.grouped_mm",
}


def _impl_label(impl, regime=None):
    """Legend name. The reference forwards ARE plain torch ops, so they are named by the op; every other impl
    (finegrained-kernels, deepgemm, ...) not in ``_IMPL_LABELS`` is its own label."""
    if impl == "transformers":
        return _TRANSFORMERS_LABELS.get(regime, "torch.bmm / torch.nn.functional.grouped_mm")
    return _IMPL_LABELS.get(impl, impl)


def _integer_weight(cfg, n, k, experts):
    weight, scale, _ = WEIGHTS[cfg["weights"]]["make"](n, k, experts, group=cfg["group"])
    scale = scale.to(cfg["dtype"])
    bits = INT_BITS[cfg["weights"]]
    zero = (
        torch.randint(1, (1 << bits) - 1, scale.shape, device=DEVICE, dtype=torch.uint8) if cfg["asymmetric"] else None
    )
    return weight, scale, zero


def build(cfg):
    """Quantized weights for one MoE problem, shared by every impl and row. The GLM-FP8
    problem uses UE8M0 block scales (finegrained-kernels decodes them natively; DeepGEMM SM100
    requires them)."""
    torch.manual_seed(0)
    E, H, inter = cfg["E"], cfg["H"], cfg["I"]
    if cfg["weights"] in INT_BITS:
        gu, gus, guz = _integer_weight(cfg, 2 * inter, H, E)
        dn, dns, dnz = _integer_weight(cfg, H, inter, E)
        _mark_static(gu, gus, guz, dn, dns, dnz)
        return gu, gus, dn, dns, None, None, guz, dnz
    if cfg["weights"] == "fp8_128x128_ue8m0":

        def make(n, k, e):
            return (*make_weights(n, k, DEVICE, [128, 128], scale_dtype=torch.float8_e8m0fnu, num_experts=e), None)
    else:
        make = WEIGHTS[cfg["weights"]]["make"]
    # NVFP4 is two-level: make() returns the per-expert fp32 global as its 3rd value (None for the
    # single-level FP8/MX formats). Thread it through — dropping it silently ran nvfp4 at global=1.
    gu, gus, gu_g = make(2 * inter, H, E)
    dn, dns, dn_g = make(H, inter, E)
    if "weight_std" in cfg:
        gus, dns = gus * cfg["weight_std"], dns * cfg["weight_std"]
    _mark_static(gu, gus, dn, dns)
    return gu, gus, dn, dns, gu_g, dn_g, None, None


def routing(cfg, tokens):
    torch.manual_seed(0)
    hidden = torch.randn(tokens, cfg["H"], device=DEVICE, dtype=cfg.get("dtype", torch.bfloat16))
    logits = torch.randn(tokens, cfg["E"], device=DEVICE)
    if cfg.get("router_weight_on_input"):
        # Llama4's top-1 sigmoid weight multiplies the expert input, before SwiGLU.
        assert cfg["top_k"] == 1
        scores, idx = torch.topk(logits, cfg["top_k"], dim=-1)
        hidden = (hidden * scores.sigmoid()).to(hidden.dtype)
        w = torch.ones_like(scores)
    else:
        w, idx = torch.topk(torch.softmax(logits, -1), cfg["top_k"], dim=-1)
    if cfg.get("renormalize"):
        w = w / w.sum(-1, keepdim=True)
    return hidden, idx.to(torch.int32), w, logits


ARMS = {
    "finegrained-kernels": moe_fused_arm,
    "finegrained-kernels_unfused": moe_unfused_arm,
    "finegrained-kernels-unfused": moe_unfused_arm,
    "torch_weight_only": torch_weight_only_arm,
    "marlin": marlin_weight_only_arm,
    "transformers": transformers_arm,
    "transformers@main": transformers_main_arm,
    "sonicmoe": sonicmoe_arm,
    "trtllm_per_tensor": trtllm_per_tensor_arm,
    "vllm": vllm_moe_arm,
    "vllm_marlin": marlin_moe_arm,
    "flashinfer_mxint4": flashinfer_int4_arm,
    "flashinfer_cutlass_moe": flashinfer_cutlass_moe_arm,
    "trtllm": trtllm_moe_arm,
    "deepgemm": deepgemm_arm,
    "deepgemm_bf16": deepgemm_bf16_arm,
    "triton_kernels": triton_kernels_arm,
    "torch": torch_arm,
    "torch_rowwise": rowwise_moe_arm,
    "fbgemm": partial(rowwise_moe_arm, fbgemm=True),
    "megablocks": megablocks_arm,
    "humming": humming_moe_arm,
    "runtime_dequant": runtime_dequant_arm,
    "loadtime_dequant": loadtime_dequant_arm,
}
# Reference arms on every quantized row (MoE and linear), both through our own dequant and fused BF16 kernels: the
# weights dequantized every call (runtime) or once at load (loadtime, the BF16 ceiling).
REFERENCE_ARMS = ("runtime_dequant", "loadtime_dequant")


# ── timing: one warmed process, each mode measured on the same closure ──


def _context_poisoned(tag, mode):
    """Probe the accelerator context right after an arm ran. An async fault — e.g. an out-of-bounds
    write that lands in a neighbouring allocation — leaves the context poisoned WITHOUT failing
    the arm that caused it: that arm posts a normal latency and the NEXT arm dies instead. That
    is how one kernel silently blanked 10 cells and dropped a whole problem from a run, with the
    blame landing on an innocent baseline. One tiny launch per (arm, mode) buys the attribution."""
    try:
        p = torch.empty(64, 64, device=DEVICE, dtype=torch.float32).normal_()
        float(p.sum())
        torch.accelerator.synchronize()
        return False
    except Exception as e:
        print(
            f"      !! CONTEXT POISONED by [{tag} {mode}]: {type(e).__name__}: {str(e).splitlines()[0][:90]}",
            flush=True,
        )
        return True


def _tensor_bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors if t is not None)


def _clone_tensors(tensors):
    return tuple(None if t is None else t.clone() for t in tensors)


def _routing_banks(cfg, weights, hidden, idx, w, logits):
    """Cold MoE inputs without copying weights: bank ``k`` swaps the routed experts with the ``k``-th
    block of unrouted ones of the one stack (the logits permuted alike, for arms that route
    themselves), cycling more than twice L2 of distinct expert weights. None when the blocks do
    not fit."""
    if DEVICE != "cuda":
        return None
    E = cfg["E"]
    active, idle = active_experts(idx.long(), None, E)
    n = active.numel()
    count = rotation_count(_tensor_bytes(weights) * n // E, 0)
    if count * n > E:
        return None
    banks = [(hidden, idx, w, logits)]
    for k in range(1, count):
        block = idle[(k - 1) * n : k * n]
        perm = torch.arange(E, device=idx.device)
        perm[active], perm[block] = block, active
        bank_logits = torch.empty_like(logits)
        bank_logits[:, perm] = logits
        banks.append((hidden.clone(), perm[idx.long()].to(idx.dtype), w.clone(), bank_logits))
    print(
        f"      cache: {CACHE_POLICY}; routing banks={count}, "
        f"active weights={count * _tensor_bytes(weights) * n / E / 1024**2:.1f} MiB, "
        f"allocated weights={_tensor_bytes(weights) / 1024**3:.2f} GiB",
        flush=True,
    )
    return banks


def _weight_banks(weights, active_experts=None):
    """Identical checkpoints with a cyclic active working set larger than CUDA L2."""
    weight_bytes = _tensor_bytes(weights)
    active_bytes = weight_bytes if active_experts is None else weight_bytes * active_experts // weights[0].shape[0]
    count = rotation_count(active_bytes, 0) if DEVICE == "cuda" else 1
    if DEVICE == "cuda":
        free = free_device_bytes(0)
        required = (count - 1) * weight_bytes
        if required > free:
            raise RuntimeError(
                f"cold weight banks need {required / 1024**3:.2f} GiB extra, but only {free / 1024**3:.2f} GiB is free"
            )
    banks = [weights] + [_clone_tensors(weights) for _ in range(count - 1)]
    for bank in banks:
        _mark_static(*bank)
    print(
        f"      cache: {CACHE_POLICY}; weight copies={count}, "
        f"active weights={count * active_bytes / 1024**2:.1f} MiB, "
        f"allocated weights={count * weight_bytes / 1024**3:.2f} GiB",
        flush=True,
    )
    return banks


class _Res(dict):
    """``{mode: latency_us | None}`` (the min over samples, as every figure reads it) carrying ``q``:
    ``{mode: (p10, p50, p90)}`` in us, the spread the summary draws around each point."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.q = {}
        self.timers = {}  # mode -> (fn, count, do_bench kwargs): re-timed by _round_robin
        self.rounds = {}  # mode -> [(min, p10, p50, p90), ...] one per timing round


def _timed(fn, count, res, mode, **kwargs):
    """Time ``fn`` once for min / p10 / p50 / p90 per launch: the min goes in ``res[mode]``, the rest in ``res.q``;
    the callable is kept for the later round-robin rounds."""
    sample = tuple(v * 1e3 / count for v in do_bench(fn, quantiles=[0.0, 0.1, 0.5, 0.9], **kwargs))
    res.timers[mode] = (fn, count, kwargs)
    res.rounds.setdefault(mode, []).append(sample)
    res[mode], res.q[mode] = sample[0], sample[1:]
    return sample[0]


# Timing rounds per cell. Arms timed one after another each meet the L2 / clock state the previous one left (ours,
# timed first, paid ~1 us at decode against an identical cuBLAS call), so the rounds after the first visit every
# arm in turn: a cell's min is the lowest over rounds, its p10 / p50 / p90 the median over rounds.
ROUNDS = 3


def _round_robin(results):
    """Re-time every arm of one cell ``ROUNDS - 1`` more times, interleaved across arms, and fold the rounds into
    each result. An arm that fails in a later round keeps what it measured before."""
    live = [r for r in results if isinstance(r, _Res) and r.timers]
    for _ in range(ROUNDS - 1):
        for res in live:
            for mode, (fn, count, kwargs) in list(res.timers.items()):
                try:
                    sample = tuple(v * 1e3 / count for v in do_bench(fn, quantiles=[0.0, 0.1, 0.5, 0.9], **kwargs))
                except Exception as e:
                    print(f"      [round-robin {mode} failed: {type(e).__name__}: {str(e)[:80]}]", flush=True)
                    res.timers.pop(mode)
                    continue
                res.rounds[mode].append(sample)
    for res in live:
        for mode, rounds in res.rounds.items():
            res[mode] = min(r[0] for r in rounds)
            res.q[mode] = tuple(statistics.median(r[i] for r in rounds) for i in (1, 2, 3))
        res.timers.clear()  # release the callables (and the weights they hold)


def bench_modes(runs, tag, reference=None):
    """{mode: latency_us | None}, plus the eager output for parity. A mode that raises
    is a red CRASH cell — the other modes still run (fresh error printed inline)."""

    def run():
        # Independent inputs prevent cross-bank CSE; all outputs must survive compilation.
        return tuple(fn() for fn in runs)

    count = len(runs)
    res = _Res()
    out = None
    try:
        out = run()
        torch.accelerator.synchronize()  # warm + tune before ANY timing/capture
        if reference is not None:
            error = _reference_error(out, reference)
            if error > 0.05:
                print(f"      [{tag} dequant reference mismatch (rel {error:.2e}); skipping timings]", flush=True)
                return {m: None for m in MODES}, None
        _timed(run, count, res, "eager")
        print(f"      {tag:14s} eager      {res['eager']:9.1f}us", flush=True)
    except Exception as e:
        print(f"      [{tag} eager crashed: {type(e).__name__}: {str(e)[:90]}]", flush=True)
        res["eager"] = None
    if _context_poisoned(tag, "eager"):
        return dict.fromkeys(MODES), None
    try:
        _timed(run, count, res, "cudagraph", cudagraph=True)
        print(f"      {tag:14s} cudagraph  {res['cudagraph']:9.1f}us", flush=True)
    except Exception as e:
        print(f"      [{tag} cudagraph crashed: {type(e).__name__}: {str(e)[:90]}]", flush=True)
        res["cudagraph"] = None
    if _context_poisoned(tag, "cudagraph"):
        return dict.fromkeys(MODES), None
    if tag in REFERENCE_ARMS:
        # the references are read as CUDA graph timings only, and max-autotuning their grouped_mm at decode trips
        # a sticky device assert in torch's prepare_grouped_gemm_data that would take the case's later arms with it
        res["compile"] = None
        return res, None if out is None else out[0]
    try:
        # This wrapper is shared across every arm and regime; isolate its Dynamo guards.
        torch._dynamo.reset_code(run.__code__)
        crun = torch.compile(run, mode="max-autotune", fullgraph=True)
        cout = crun()
        torch.accelerator.synchronize()
        # Self-check the compiled graph against THIS arm's own eager output before timing it.
        # The cross-impl parity below is computed from eager only, so without this a compiled
        # graph that drops work (e.g. an out-param matmul DCE'd because its mutation isn't
        # declared) posts a fast time and a clean parity. The bound catches SKIPPED WORK (zeros
        # or garbage, ~1.0 relative) and nothing tighter: recompiling legitimately re-rounds a
        # quantized path, and W4A8 spreads further than the cross-impl parity we already accept
        # on it (deepgemm-vs-ours 2.3e-2, its own compile-vs-eager 2.1e-2 — a 1e-2 bound flagged
        # the latter as a crash and put a false red X on the figure).
        if len(cout) != count:
            raise RuntimeError("compiled graph dropped a weight bank output")
        for compiled, eager in zip(cout, out):
            if isinstance(compiled, torch.Tensor) and isinstance(eager, torch.Tensor):
                drift = rel_diff(compiled, eager)
                if drift > 0.25:
                    raise RuntimeError(f"compiled output diverges from eager (rel {drift:.2e})")
        if reference is not None:
            error = _reference_error(cout, reference)
            if error > 0.05:
                raise RuntimeError(f"compiled dequant reference mismatch (rel {error:.2e})")
        _timed(crun, count, res, "compile")
        print(f"      {tag:14s} compile    {res['compile']:9.1f}us", flush=True)
    except Exception as e:
        print(f"      [{tag} compile crashed: {type(e).__name__}: {str(e)[:90]}]", flush=True)
        res["compile"] = None
    if _context_poisoned(tag, "compile"):
        return dict.fromkeys(MODES), None
    return res, None if out is None else out[0]


def rel_diff(a, b):
    a, b = a.float(), b.float()
    return ((a - b).abs().max() / (b.abs().max() + 1e-6)).item()


def _reference_error(outs, reference):
    """``rel_diff`` of the first bank's output (the one the reference routes like; the other banks route to other
    experts) against the dequant reference, ``inf`` when any bank's output is not finite."""
    if not all(torch.isfinite(output).all() for output in outs):
        return float("inf")
    return rel_diff(outs[0][: reference.shape[0]], reference)


def _mock_rows(row, pname, arms, rows_out):
    """Figure-validation stand-in: plausible random latencies/parities through the
    exact plotting path, including decode/prefill scales and missing compiled measurements."""
    rng = random.Random(hash((row, pname)) & 0xFFFF)
    for regime, scale in (("decode", 100.0), ("batch", 300.0), ("prefill", 2000.0)):
        for i, name in enumerate(arms):
            res = _Res({m: scale * rng.uniform(0.5, 3.0) for m in MODES})
            res.q = {
                m: (v * rng.uniform(1.0, 1.03), v * rng.uniform(1.02, 1.06), v * rng.uniform(1.05, 1.2))
                for m, v in res.items()
            }
            parity = None if i == 0 else rng.choice([1e-3, 3e-2, 0.12, float("nan")])
            rows_out.append((row, pname, regime, _impl(name), res, parity))


def _dequant_moe_reference(cfg, hidden, idx, w, gu, gus, dn, dns, gu_g, dn_g):
    """Plain-torch decode MoE on the dequantized experts (the routed ones only), the parity check
    for rivals when our arm is not run. Activation quantization is not modeled, so FP8/MX-activation
    rows land near the format's error (a few 1e-2), not at zero."""

    def dq(W, Ws, W_g, e):
        return _dequant_weight(cfg, W[e : e + 1], Ws[e : e + 1], None if W_g is None else W_g[e : e + 1])[0].float()

    static = _static_act_kwargs(cfg, hidden)

    def act(v, name):  # a static row's calibrated FP8 activation grid, which clips the GLU output too
        if not static:
            return v
        scale = static[name][0].float()
        return (v / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale

    out = torch.zeros(hidden.shape, device=hidden.device, dtype=torch.float32)
    for t in range(hidden.shape[0]):
        for j in range(cfg["top_k"]):
            e = int(idx[t, j])
            gate, up = (act(hidden[t].float(), "gate_up_proj_activation_scale") @ dq(gu, gus, gu_g, e).t()).chunk(2)
            inter = act(_glu(gate, up, cfg).to(hidden.dtype).float(), "down_proj_activation_scale")
            out[t] += float(w[t, j]) * (inter @ dq(dn, dns, dn_g, e).t())
    return out.to(hidden.dtype)


def _integer_moe_reference(cfg, hidden, idx, weights, gu, gus, dn, dns, guz, dnz):
    # A short prefix exercises identical routes without dequantizing a permanent expert bank.
    hidden, idx, weights = hidden[:32], idx[:32], weights[:32]
    out = torch.zeros_like(hidden, dtype=torch.float32)
    for expert in idx.unique().tolist():
        token, slot = torch.where(idx == expert)
        gate_up = dq_int(
            gu[expert], gus[expert], None if guz is None else guz[expert], dtype=hidden.dtype, group=cfg["group"]
        )
        down = dq_int(
            dn[expert], dns[expert], None if dnz is None else dnz[expert], dtype=hidden.dtype, group=cfg["group"]
        )
        projected = (hidden[token].float() @ gate_up.t()).to(hidden.dtype)
        gate, up = projected.chunk(2, -1)
        intermediate = _glu(gate.float(), up.float(), cfg).to(hidden.dtype)
        value = (intermediate.float() @ down.t()).to(hidden.dtype)
        out.index_add_(0, token, value.float() * weights[token, slot, None])
    return out.to(hidden.dtype)


def bench_problem_row(row, pname, cfg, arms, weights, rows_out):
    """One (row, problem): both regimes, finegrained-kernels-first (parity anchor), streaming prints."""
    print(f"== [{row}] {pname}")
    if MOCK:
        _mock_rows(row, pname, arms, rows_out)
        return
    # every problem reuses the same closure code objects — isolate their dynamo
    # state so shapes don't go automatic-dynamic across problems and the shared
    # frames can't hit the fullgraph recompile limit
    torch._dynamo.reset()
    for regime, tokens, grouped in REGIMES:
        print(f"   -- {regime}")
        hidden, idx, w, logits = routing(cfg, tokens)
        inputs = _routing_banks(cfg, weights, hidden, idx, w, logits)
        if inputs is not None:
            banks = [weights] * len(inputs)
        else:
            banks = _weight_banks(weights, idx.unique().numel())
            inputs = [(hidden, idx, w, logits)] + [_clone_tensors((hidden, idx, w, logits)) for _ in banks[1:]]
        # activations too: a model produces them inside its graph, so cudagraph trees would otherwise copy
        # them in per call
        for bank in inputs:
            _mark_static(*bank)
        first_args = (cfg, grouped, hidden, idx, w, *banks[0][:6], logits, *banks[0][6:])
        reference = torch_weight_only_arm(*first_args)() if "torch_weight_only" in cfg["baselines"] else None
        if cfg["weights"] in INT_BITS:
            gu, gus, dn, dns, _, _, guz, dnz = banks[0]
            reference = _integer_moe_reference(cfg, hidden, idx, w, gu, gus, dn, dns, guz, dnz)
        # without our arm as the parity anchor, a decode dequant reference checks the others
        # (unquantized weights carry no scales to dequantize: the plain reference already checks them)
        dequant_check = (
            None
            if "finegrained-kernels" in arms or grouped or cfg["weights"] in INT_BITS or banks[0][1] is None
            else _dequant_moe_reference(cfg, hidden, idx, w, *banks[0][:6])
        )
        anchor_res, anchor_out = None, None
        for name in arms:
            try:
                runs = [
                    ARMS[name](cfg, grouped, h, i, rw, *bank[:6], rl, *bank[6:])
                    for bank, (h, i, rw, rl) in zip(banks, inputs)
                ]
            except Exception as e:
                print(f"      [{name} setup failed: {type(e).__name__}: {str(e)[:90]}]", flush=True)
                rows_out.append((row, pname, regime, _impl(name), {m: None for m in MODES}, None))
                continue
            res, out = bench_modes(runs, name, reference)
            parity = None
            if "finegrained-kernels" not in arms:
                check = dequant_check if dequant_check is not None else reference
                if check is not None and out is not None:
                    print(
                        f"      {name:14s} vs dequant reference {rel_diff(out[: check.shape[0]], check):.1e}",
                        flush=True,
                    )
            elif anchor_res is None:
                anchor_res, anchor_out = res, out
            elif anchor_out is not None and out is not None:
                parity = rel_diff(anchor_out, out)
                sp = {m: f"{res[m] / anchor_res[m]:.2f}x" for m in MODES if res.get(m) and anchor_res.get(m)}
                print(
                    f"      {name:14s} parity-vs-finegrained-kernels {parity:.1e}  finegrained-kernels-speedup {sp}",
                    flush=True,
                )
            rows_out.append((row, pname, regime, _impl(name), res, parity))
            del runs
        _round_robin([r[4] for r in rows_out if r[:3] == (row, pname, regime)])
        del banks, inputs
    print()


def _impl(arm_name):
    """Arm -> legend name (fused/unfused variants share the impl color/label)."""
    return arm_name.replace("_unfused", "").replace("_bf16", "")


def _svdquant_arms(x, weights, act_global):
    W, Ws, Wg, smooth, lora_a, lora_b = weights
    Ws_local = fgm.swizzle_mx_scales(Ws) if PRESWIZZLE else Ws
    _mark_static(*weights, Ws_local, act_global)
    runs = {
        "finegrained-kernels": lambda: fgm.matmul_2d(
            x,
            W,
            Bs=Ws_local,
            a_global_scale=act_global,
            b_global_scale=Wg,
            a_pre_quant_scale=smooth,
            svdquant_lora_a=lora_a,
            svdquant_lora_b=lora_b,
            simulate_unfused=True,
        )
    }
    # References (REFERENCE_ARMS) on our BF16 GEMM: y = (x * smooth) @ (W + B @ A).T. At load the smoothing and the
    # low-rank branch fold into one BF16 weight; at runtime our NVFP4 dequant runs per call and the branch stays apart.
    cfg = {"weights": "nvfp4"}
    K = x.shape[1]
    W_eff = (
        (_fg_dequant(cfg, W, Ws, Wg, None, K, x.dtype).float() + lora_b.float() @ lora_a.float()) * smooth.float()
    ).to(x.dtype)
    _mark_static(W_eff)
    runs["loadtime_dequant"] = lambda: fgm.matmul_2d(x, W_eff, None, None)

    def runtime_dequant():
        xs = x * smooth
        return fgm.matmul_2d(xs, _fg_dequant(cfg, W, Ws, Wg, None, K, x.dtype), None, None) + (xs @ lora_a.T) @ lora_b.T

    runs["runtime_dequant"] = runtime_dequant
    if (
        flashinfer_svdquant_linear is not None
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability()[0] == 10
    ):
        # FlashInfer's public chain pre-folds these transforms once at load time.
        alpha = act_global * Wg
        fi_scales = fgm.swizzle_mx_scales(Ws).view(torch.uint8).flatten()
        fi_down = (smooth[:, None] * lora_a.T).contiguous()
        fi_up = (lora_b.float() / alpha).bfloat16()
        fi_global = act_global.reciprocal()
        _mark_static(alpha, fi_scales, fi_down, fi_up, fi_global)
        runs["flashinfer_svdquant"] = lambda: flashinfer_svdquant_linear(
            x, W.view(torch.uint8), fi_scales, alpha, smooth, fi_down, fi_up, fi_global
        )
        if not SMOKE:
            with flashinfer_autotune():
                runs["flashinfer_svdquant"]()
    return runs


def bench_svdquant_row(row, pname, cfg, rows_out):
    """Whole dense linear: smoothing/activation quant, BF16 down, NVFP4 GEMM plus up."""
    print(f"== [{row}] {pname}")
    if MOCK:
        _mock_rows(row, pname, ("finegrained-kernels",) + cfg["baselines"] + REFERENCE_ARMS, rows_out)
        return
    N, K, rank = cfg["N"], cfg["K"], cfg["svdquant_rank"]
    torch.manual_seed(0)
    W, Ws, Wg = WEIGHTS["nvfp4"]["make"](N, K, 1)
    W, Ws = W[0], Ws[0]
    smooth = torch.linspace(0.5, 1.5, K, device=DEVICE, dtype=torch.bfloat16)
    lora_a = torch.randn(rank, K, device=DEVICE, dtype=torch.bfloat16) / K**0.5
    lora_b = torch.randn(N, rank, device=DEVICE, dtype=torch.bfloat16) * 20
    weights = (W, Ws, Wg, smooth, lora_a, lora_b)
    for regime, tokens, _ in REGIMES:
        torch._dynamo.reset()
        x = torch.randn(tokens, K, device=DEVICE, dtype=torch.bfloat16)
        # Stand-in for checkpoint calibration, outside timing. All arms and banks share it.
        act_global = ((x * smooth).abs().amax().float() / (6 * 448)).reshape(1)
        banks = _weight_banks(weights)
        inputs = [x] + [x.clone() for _ in banks[1:]]
        # activations too: a model produces them inside its graph, so cudagraph trees would otherwise copy
        # them in per call
        _mark_static(*inputs)
        bank_arms = [_svdquant_arms(hidden, bank, act_global) for bank, hidden in zip(banks, inputs)]
        # Sample rows to bound reference memory without omitting timed work.
        xs = x[:32] * smooth
        aq, asc = nvfp4_act_quant(xs, global_scale=act_global)
        residual = (dq_grouped(aq, asc, 16) * act_global) @ dq_nvfp4_two_level(W, Ws, Wg)[0].T
        down = (xs.float() @ lora_a.float().T).bfloat16()
        correction = (down.float() @ lora_b.float().T).bfloat16()
        reference = residual.bfloat16() + correction
        # the reference arms keep BF16 activations, so they check against the unquantized product
        dense_weight = dq_nvfp4_two_level(W, Ws, Wg)[0] + lora_b.float() @ lora_a.float()
        bf16_reference = (xs.float() @ dense_weight.T).bfloat16()
        for name in bank_arms[0]:
            runs = [arms[name] for arms in bank_arms]
            res, out = bench_modes(runs, name, bf16_reference if name in REFERENCE_ARMS else reference)
            parity = rel_diff(out[: reference.shape[0]], reference) if out is not None else None
            rows_out.append((row, pname, regime, name, res, parity))
        _round_robin([r[4] for r in rows_out if r[:3] == (row, pname, regime)])
        del banks, inputs, bank_arms


def _linear_arms(cfg, x, weights):
    N, K, block = cfg["N"], cfg["K"], cfg["block"]
    W, Ws, W_g, Wz = weights
    marlin = None
    if "vllm_marlin" in cfg["baselines"] and apply_gptq_marlin_linear is None:
        print("      [vLLM Marlin unavailable: install a CUDA vLLM build]", flush=True)
    if "vllm_marlin" in cfg["baselines"] and apply_gptq_marlin_linear is not None:
        marlin = _marlin_weight(cfg, W, Ws, Wz)
        marlin_workspace = marlin_make_workspace_new(W.device)
        marlin_empty = torch.empty(0, device=W.device, dtype=torch.int32)
        marlin_kind = _marlin_type(cfg)
        _mark_static(*marlin, marlin_workspace, marlin_empty)
    exllama = None
    if "vllm_exllama" in cfg["baselines"]:
        if gptq_gemm is None:
            print("      [ExLlama unavailable: install a CUDA vLLM build]", flush=True)
        else:
            exllama = _exllama_weight(cfg, W, Ws)
            exllama_bits = INT_BITS[cfg["weights"]]
            _mark_static(*exllama)
    dg_block = tuple(block) if block else None
    # deployment layout for the LOCAL arm only (every baseline reads the raw row-major scale):
    # dense linear weights ship pre-swizzled like the MoE arms, so the 2D op benches the tcgen05
    # fast path (weight-only formats stay affine — no swizzled read)
    Ws_fgm = Ws
    if PRESWIZZLE and DEVICE == "cuda" and cfg["weights"] in _MX_WEIGHTS and _quantized_acts(cfg) and N % 128 == 0:
        Ws_fgm = fgm.swizzle_mx_scales(Ws)
    _mark_static(Ws_fgm)
    # OpenAI triton_kernels dense mxfp4 matmul (matmul_ogs, no routing): the qkv linear
    # in the GPT-OSS MXFP4 format. Weight is a single (1, K, N) expert, swizzled once
    # at load (same as the fused arm); latency-only (its own weights).
    if "triton_kernels" in cfg["baselines"]:
        tw_bf = torch.randn(1, K, N, device=DEVICE, dtype=torch.bfloat16) * 0.05
        tw, tws = _tfmx.quantize_to_mxfp4(tw_bf, hubs.triton_kernels)
        tw, tws = _tfmx.swizzle_mxfp4(tw, tws, hubs.triton_kernels)
        _mark_static(tw.storage.data, tws.storage.data)
        tk_pc = hubs.triton_kernels.matmul_ogs.PrecisionConfig(
            weight_scale=tws,
            flex_ctx=hubs.triton_kernels.matmul_ogs.FlexCtx(rhs_data=hubs.triton_kernels.matmul_ogs.InFlexData()),
        )
        tk_ogs = hubs.triton_kernels.matmul_ogs.matmul_ogs
    # torch.nn.functional.scaled_mm (cuBLAS) reference on the MX-family linear rows (mxfp8 /
    # nvfp4) — the same layouts scaled_grouped_mm consumes: torchao-blocked SWIZZLE_32_4_4
    # scales, weight scale blocked once offline, act quant + its blocking inside the timed call
    # (they change per call, the local arm's inline-quant rule). NVFP4 is two-level (block e4m3
    # + TensorWise fp32 globals; dynamic acts ride identity).
    # Per-tensor static FP8 gets a TensorWise bar. No torch bar on the BLOCK-FP8 linear
    # rows: torch HAS the DeepSeek scheme (BlockWise1x128 + 128x128) but its CUDA impl is
    # Hopper-only, and RowWise is a different quantization granularity (measured ~20 relative) —
    # timing unlike work on a shared axis is worse than an absent bar.
    torch_mm = None
    if cfg["weights"] in _MX_WEIGHTS and _quantized_acts(cfg) and not (MOCK or REPLOT):
        # torchao is an optional dep: importing it at module scope would gate the whole bench
        from torchao.prototype.mx_formats.utils import to_blocked

        nvfp4_row = cfg["weights"] == "nvfp4"
        FP4 = getattr(torch, "float4_e2m1fn_x2", None)
        one = torch.ones(1, device=DEVICE, dtype=torch.float32)
        if nvfp4_row:
            sb = [
                to_blocked(Ws.view(torch.uint8)).view(torch.float8_e4m3fn),
                (W_g if W_g is not None else one).reshape(1),
            ]
            rb = [ScalingType.BlockWise1x16, ScalingType.TensorWise]
            swz = [SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE]
            mat_b = W.view(FP4).t()
            _mark_static(mat_b, *sb, one)

            def torch_mm(a, a_scale=None):
                aq, a_s = fgm.nvfp4_act_quant(a)
                sa = [to_blocked(a_s.view(torch.uint8)).view(torch.float8_e4m3fn), one]
                return torch.nn.functional.scaled_mm(
                    aq.view(FP4), mat_b, sa, rb, sb, rb, swizzle_a=swz, swizzle_b=swz, output_dtype=torch.bfloat16
                )
        else:
            sb = to_blocked(Ws.view(torch.uint8)).view(torch.float8_e8m0fnu)
            rb = ScalingType.BlockWise1x32
            swz = SwizzleType.SWIZZLE_32_4_4
            mat_b = W.t()
            _mark_static(mat_b, sb)

            def torch_mm(a, a_scale=None):
                aq, a_s = fgm.mxfp8_act_quant(a)
                sa = to_blocked(a_s).view(torch.float8_e8m0fnu)
                return torch.nn.functional.scaled_mm(
                    aq, mat_b, sa, rb, sb, rb, swizzle_a=swz, swizzle_b=swz, output_dtype=torch.bfloat16
                )
    elif cfg["weights"] == "fp8_rowwise":
        mat_b = W.t()
        _mark_static(mat_b)
        scale_ub = torch.tensor([cfg["activation_scale_ub"]], device=W.device)
        _mark_static(scale_ub)

        def torch_mm(a, a_scale=None):
            aq, a_s = fp8_act_quant_tensor_wide(a, K, amax_upper_bound=cfg["activation_scale_ub"])
            return scaled_mm(
                aq,
                mat_b,
                a_s,
                ScalingType.RowWise,
                Ws.t(),
                ScalingType.RowWise,
                output_dtype=a.dtype,
                use_fast_accum=True,
            )

        def fbgemm_mm(a):
            aq, a_s = _fbgemm_rowwise_quant(a, scale_ub=scale_ub)
            return _fbgemm_rowwise(aq, W, a_s, Ws.flatten(), use_fast_accum=True)

        def vllm_mm(a):
            aq, a_s = _vllm_tensor_quant(a, scale_ub=scale_ub, use_per_token_if_dynamic=True)
            return _vllm_scaled_mm(aq, mat_b, a_s, Ws.t(), out_dtype=a.dtype)

    elif cfg["weights"] == "fp8_tensor" and cfg.get("static") and not (MOCK or REPLOT):
        # per-tensor static: one fp32 scale per operand IS scaled_mm's TensorWise, so this row
        # has a like-for-like cuBLAS bar after all. The calibrated activation scale is passed in
        # rather than derived, so neither arm pays an amax pass the other doesn't.
        from finegrained_kernels.quant import quantize_rows_static

        mat_b = W.t()
        _mark_static(mat_b)

        def torch_mm(a, a_scale):
            return torch.nn.functional.scaled_mm(
                quantize_rows_static(a, a_scale),
                mat_b,
                a_scale.reshape(()),
                ScalingType.TensorWise,
                Ws.reshape(()),
                ScalingType.TensorWise,
                output_dtype=torch.bfloat16,
            )

    if "marlin" in cfg["baselines"] and fused_marlin_moe is not None:
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(W, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(Ws, requires_grad=False)
        layer.output_size_per_partition, layer.input_size_per_partition = N, K
        layer.weight_block_size, layer.orig_dtype = block, torch.bfloat16
        prepare_fp8_layer_for_marlin(layer, size_k_first=False)
        _mark_static(layer.weight, layer.weight_scale, layer.workspace)
    # a STATIC row's calibrated activation scale replaces the inline quant: one value, since a
    # dense module is one quantized module (the MoE's per-expert form has no dense analogue)
    linear_act_scale = (
        (x.float().abs().amax() / (127.0 if _activation_format(cfg) == "int8" else 448.0)).clamp(min=1e-12).reshape(1)
        if cfg.get("static")
        else None
    )
    if linear_act_scale is not None:
        _mark_static(linear_act_scale)
    # act is inline-quantized (As=None) unless the row is static; Ws is the weight scale (Bs); activation_format is the
    # activation precision (None follows the weight format).
    linear_arms = {
        "finegrained-kernels": lambda: fgm.matmul_2d(
            x,
            W,
            linear_act_scale,
            Ws_fgm,
            activation_format=_activation_format(cfg),
            output_dtype=x.dtype,
            activation_scale_ub=cfg.get("activation_scale_ub"),
            b_global_scale=W_g,
            b_zero=Wz,
        ),
    }
    if exllama is not None:
        linear_arms["vllm_exllama"] = lambda: gptq_gemm(x, *exllama, True, False, exllama_bits)
    if marlin is not None:
        linear_arms["vllm_marlin"] = lambda: apply_gptq_marlin_linear(
            x, marlin[0], marlin[1], marlin[2], marlin_empty, marlin_empty, marlin_workspace, marlin_kind, N, K, True
        )
    if "torch_weight_only" in cfg["baselines"]:
        linear_arms["torch_weight_only"] = lambda: torch.nn.functional.linear(x, dequantize_fp8_weight(W, Ws, block))
    if "marlin" in cfg["baselines"] and fused_marlin_moe is not None:
        linear_arms["marlin"] = lambda: apply_fp8_marlin_linear(
            x, layer.weight, layer.weight_scale, layer.workspace, N, K, None
        )
    if torch_mm is not None:
        linear_arms["torch_mm"] = lambda: torch_mm(x, linear_act_scale)
    if cfg["weights"] == "fp8_rowwise":
        if "fbgemm" in cfg["baselines"] and _fbgemm_rowwise is not None:
            linear_arms["fbgemm"] = lambda: fbgemm_mm(x)
        if "vllm_mm" in cfg["baselines"] and vllm_fused_experts is not None:
            linear_arms["vllm_mm"] = lambda: vllm_mm(x)
    if "deepgemm" in cfg["baselines"]:
        linear_arms["deepgemm"] = lambda: deepgemm_fp8_fp4_linear(
            x, W, Ws, block_size=dg_block, output_dtype=torch.bfloat16
        )
    if "triton_kernels" in cfg["baselines"]:
        linear_arms["triton_kernels"] = lambda: tk_ogs(x, tw, None, None, precision_config=tk_pc)
    # The dense GEMM is where transformers' NVFP4 path actually lives, so this is the
    # apples-to-apples cell: same weight, its packer, its kernel. Packing is offline (the
    # checkpoint conversion does it), so only `gemm` is timed.
    if hubs.nvfp4_gemm is not None and cfg["weights"] == "nvfp4":
        # their packer takes a bf16 weight and produces its OWN layout, so feed it the
        # dequantized tensor — `W` is already packed E2M1 (uint8, two values per byte), and
        # casting those bytes to bf16 hands it a K/2-wide matrix ("expected 3072 input
        # features, got 6144"). Same underlying weight, each stack quantizing it its own way,
        # which is how every other baseline here is treated.
        _w_bf16 = WEIGHTS["nvfp4"]["dequant"](
            W[None], Ws[None], (W_g if W_g is not None else torch.ones(1, device=W.device))
        )[0].to(torch.bfloat16)
        _pw = hubs.nvfp4_gemm.pack(_w_bf16, device=x.device)
        _mark_static(_pw.qweight, _pw.sf, _pw.global_scale, _pw.sf_rowmajor)
        linear_arms["nvfp4_gemm"] = lambda: hubs.nvfp4_gemm.gemm(_pw, x)
    if "vllm_mm" in cfg["baselines"] and vllm_fused_experts is not None and cfg["weights"] != "fp8_rowwise":
        linear_arms["vllm_mm"] = _vllm_linear_arm(cfg, x, W, Ws, W_g, linear_act_scale)
    if "flashinfer_mm" in cfg["baselines"] and _fi_mm_fp4 is not None:
        linear_arms["flashinfer_mm"] = _flashinfer_linear_arm(cfg, x, W, Ws, W_g)
    # reference arms (REFERENCE_ARMS) through our dequant kernels and our BF16 GEMM: every call, or once at load
    W_bf16 = _fg_dequant(cfg, W, Ws, W_g, Wz, K, x.dtype)
    _mark_static(W_bf16)
    linear_arms["runtime_dequant"] = lambda: fgm.matmul_2d(x, _fg_dequant(cfg, W, Ws, W_g, Wz, K, x.dtype), None, None)
    linear_arms["loadtime_dequant"] = lambda: fgm.matmul_2d(x, W_bf16, None, None)
    if "humming" in cfg["baselines"] and _humming is not None:
        try:
            linear_arms["humming"] = _humming_linear_arm(cfg, x, W, Ws, W_g, Wz, linear_act_scale)
        except Exception as e:
            print(f"      [humming setup failed: {type(e).__name__}: {str(e)[:90]}]", flush=True)

            def _humming_setup_failed(err=e):  # a crash cell, like a MoE arm whose setup raises
                raise err

            linear_arms["humming"] = _humming_setup_failed
    return linear_arms


def bench_linear_row(row, pname, cfg, rows_out):
    """One linear per model, in its deployment format (same weights across
    impls; the finegrained-kernels arm's ``activation_format`` follows the model — GPT-OSS runs W4A4)."""
    if cfg.get("svdquant_rank"):
        return bench_svdquant_row(row, pname, cfg, rows_out)
    print(f"== [{row}] {pname}")
    if MOCK:
        _mock_rows(row, pname, ("finegrained-kernels",) + cfg["baselines"] + REFERENCE_ARMS, rows_out)
        return
    torch._dynamo.reset()
    N, K = cfg["N"], cfg["K"]
    W_g = Wz = None
    if cfg["weights"] in INT_BITS:
        torch.manual_seed(0)
        W, Ws, Wz = _integer_weight(cfg, N, K, 1)
        W, Ws = W[0], Ws[0]
        Wz = None if Wz is None else Wz[0]
        if _activation_format(cfg) in ("fp8", "int8"):
            Ws = Ws.float()
        if _activation_format(cfg) == "fp8":
            weight = dq_int(W, Ws, Wz, group=cfg["group"])
            W_g = weight.abs().amax().div(448).clamp(min=1e-12).reshape(1)
            del weight
    elif cfg["weights"] == "fp8_128x128_ue8m0":
        W, Ws = make_weights(N, K, DEVICE, [128, 128], scale_dtype=torch.float8_e8m0fnu)
    else:
        # registry makers are expert-batched; build E=1 and index the slab off. NVFP4 returns a
        # per-expert fp32 global as its 3rd value (None for single-level FP8/MX) — keep it so the
        # two-level global multiply isn't dropped (it was, silently running NVFP4 at global=1).
        W, Ws, W_g = WEIGHTS[cfg["weights"]]["make"](N, K, 1)
        W, Ws = W[0], Ws[0]
        W_g = W_g if W_g is None else W_g[0]
    if "weight_std" in cfg:
        Ws = Ws * cfg["weight_std"]
    _mark_static(W, Ws)
    weights = (W, Ws, W_g, Wz)

    for regime, tokens, _ in REGIMES:
        print(f"   -- {regime}")
        torch.manual_seed(0)
        x = torch.randn(tokens, K, device=DEVICE, dtype=cfg.get("dtype", torch.bfloat16))
        banks = _weight_banks(weights)
        inputs = [x] + [x.clone() for _ in banks[1:]]
        # activations too: a model produces them inside its graph, so cudagraph trees would otherwise copy
        # them in per call
        _mark_static(*inputs)
        bank_arms = [_linear_arms(cfg, hidden, bank) for bank, hidden in zip(banks, inputs)]
        reference = bank_arms[0]["torch_weight_only"]() if "torch_weight_only" in bank_arms[0] else None
        if ONLY_ARMS is not None:
            bank_arms = [{k: v for k, v in arms.items() if k in ONLY_ARMS} for arms in bank_arms]
            if reference is None and cfg["weights"] not in INT_BITS and not _quantized_acts(cfg):
                # our arm is not the parity anchor here: check a weight-only arm against x @ dequant(W)^T on a
                # few rows (quantized activations would need the arm's own activation quantization)
                dequant = _dequant_weight(cfg, W, Ws, W_g).float().reshape(N, K)
                reference = (x[:32].float() @ dequant.t()).to(x.dtype)
        if cfg["weights"] in INT_BITS:
            fmt = _activation_format(cfg)
            dequant = dq_int(W, Ws, Wz, dtype=None if fmt in ("fp8", "int8") else x.dtype, group=cfg["group"])
            reference_input = x[:32].float()
            if cfg.get("static"):
                act_scale = (x.float().abs().amax() / (127.0 if fmt == "int8" else 448.0)).clamp(min=1e-12).reshape(1)
                if fmt == "fp8":
                    dequant = (dequant / W_g).clamp(-448, 448).to(torch.float8_e4m3fn).float() * W_g
                    reference_input = (reference_input / act_scale).clamp(-448, 448).to(
                        torch.float8_e4m3fn
                    ).float() * act_scale
                elif fmt == "int8":
                    reference_input = (reference_input / act_scale).round().clamp(-128, 127) * act_scale
            reference = (reference_input @ dequant.t()).to(x.dtype)
            del dequant
        anchor_res, anchor_out = None, None
        runs = None  # an --arms filter can leave a row's bank with no arm to run
        for name in bank_arms[0]:
            runs = [arms[name] for arms in bank_arms]
            res, out = bench_modes(runs, name, reference)
            parity = None
            if ONLY_ARMS is not None and "finegrained-kernels" not in ONLY_ARMS:
                if reference is not None and out is not None:
                    print(
                        f"      {name:14s} vs dequant reference {rel_diff(out[: reference.shape[0]], reference):.1e}",
                        flush=True,
                    )
            elif anchor_res is None:
                anchor_res, anchor_out = res, out
            elif anchor_out is not None and out is not None:
                parity = rel_diff(anchor_out, out)
                sp = {m: f"{res[m] / anchor_res[m]:.2f}x" for m in MODES if res.get(m) and anchor_res.get(m)}
                print(
                    f"      {name:14s} parity-vs-finegrained-kernels {parity:.1e}  finegrained-kernels-speedup {sp}",
                    flush=True,
                )
            rows_out.append((row, pname, regime, name, res, parity))
        _round_robin([r[4] for r in rows_out if r[:3] == (row, pname, regime)])
        del runs, bank_arms, banks, inputs
    print()


device_name = "MOCK (random values)" if MOCK else ACCELERATOR.get_device_name(0)
print(f"device: {device_name}  torch {torch.__version__}  cache={CACHE_POLICY}{'  [SMOKE]' if SMOKE else ''}")


def wanted(*names):
    return not FILTERS or any(f in n for f in FILTERS for n in names)


# ── the coordinator: GPUS devices take cases from one shared queue, each case in a fresh worker
# process pinned to its device (CUDA_VISIBLE_DEVICES), even on one GPU. Each worker writes a
# shard CSV, then the coordinator merges + plots. ──
suffix = ARGS.suffix if ARGS.suffix is not None else ("_mock" if MOCK else ("_partial" if FILTERS else ""))
_CSV = os.path.join(_HERE, f"bench_moe{suffix}.csv")
_CSV_HEADER = (
    "category,problem,regime,impl,mode,latency_us,parity_vs_finegrained_kernels,cache_policy,p10_us,p50_us,p90_us\n"
)


def _write_rows_csv(path, rows_out):
    with open(path, "w") as f:
        f.write(_CSV_HEADER)
        for rr, p, reg, i, res, par in rows_out:
            for mode in MODES:
                v = res.get(mode)
                q = getattr(res, "q", {}).get(mode) if v is not None else None
                spread = ",".join(f"{x:.2f}" for x in q) if q else ",,"
                f.write(
                    f'"{rr}","{p}",{reg},{i},{mode},'
                    f"{'' if v is None else f'{v:.2f}'},"
                    f"{'' if par is None else par},{CACHE_POLICY},{spread}\n"
                )


def _load_rows_csv(path):
    """Rebuild `rows` from a CSV, honoring the CURRENT config's baseline sets so config edits
    (e.g. dropping a baseline) take effect on re-render/merge. impl names in the CSV are already
    the legend names (fused/unfused/bf16 collapsed)."""

    def _allowed(cfg):
        return {"finegrained-kernels"} | {_impl(b) for b in cfg["baselines"]}

    # Arms enlisted DYNAMICALLY in _run_task (not in a problem's `baselines`) must be listed
    # here too, or they bench, land in the CSV, and are silently dropped at plot/merge time —
    # a bar that runs and never renders. `torch`/`torch_mm`/`transformers@main` were already
    # special-cased for this; nvfp4_gemm and megablocks are the same shape of arm.
    allowed = {}
    for pn, c in MOE_PROBLEMS.items():
        allowed["quantized", pn] = (
            _allowed(c) | {_impl(b) for b in c.get("fused_extra", ())} | {"torch", "transformers@main", *REFERENCE_ARMS}
        )
    for pn, c in BF16_PROBLEMS.items():
        allowed["unquantized", pn] = _allowed(c) | {"megablocks"}
    for pn, c in LINEAR_PROBLEMS.items():
        allowed["linear quantized", pn] = _allowed(c) | {"torch_mm", "nvfp4_gemm", *REFERENCE_ARMS}
    acc = {}  # (cat, problem, regime, impl) -> (res dict, parity)
    for r in csv.DictReader(open(path)):
        if r.get("cache_policy") != CACHE_POLICY:
            raise ValueError(
                f"{path}: missing/mismatched cache policy; rerun the benchmark instead of mixing old warm-graph results"
            )
        if r["impl"] not in allowed.get((r["category"], r["problem"]), {"finegrained-kernels"}):
            continue
        key = (r["category"], r["problem"], r["regime"], r["impl"])
        res, par = acc.setdefault(key, (_Res(), None))
        res[r["mode"]] = float(r["latency_us"]) if r["latency_us"] else None
        if r.get("p50_us"):  # CSVs written before the spread columns have none
            res.q[r["mode"]] = tuple(float(r[c]) for c in ("p10_us", "p50_us", "p90_us"))
        if r["parity_vs_finegrained_kernels"]:
            acc[key] = (res, float(r["parity_vs_finegrained_kernels"]))
    return [(cat, p, reg, impl, res, par) for (cat, p, reg, impl), (res, par) in acc.items()]


def _run_task(kind, pname, cfg, rows_out):
    """Run one problem's row(s) into rows_out (build its weights once, bench its arms)."""
    if not (MOCK or REPLOT):
        if "triton_kernels" in cfg.get("fused_extra", ()) + cfg["baselines"] and hubs.triton_kernels is None:
            hubs.triton_kernels = get_kernel(
                "kernels-community/gpt-oss-triton-kernels", version=1, trust_remote_code=TRUSTED
            )
            _tfmx.triton_kernels_hub = hubs.triton_kernels
        if kind == "bf16" and hubs.megablocks is None:
            try:
                hubs.megablocks = get_kernel("kernels-community/megablocks", version=1, trust_remote_code=TRUSTED)
            except Exception:
                pass
        if kind == "linear" and cfg["weights"] == "nvfp4" and not cfg.get("svdquant_rank") and hubs.nvfp4_gemm is None:
            try:
                hubs.nvfp4_gemm = _hub_kernel("nvfp4")
            except Exception:
                pass
    if kind in ("moe", "bf16"):
        try:
            weights = None if MOCK else build(cfg)
        except Exception as e:
            print(f"== {pname}\n      [build failed: {type(e).__name__}: {str(e)[:90]}]\n")
            return
    if kind == "moe":
        # torch = the cuBLAS scaled_grouped_mm quantized reference (moe_torch_grouped, its own
        # sort/GLU/reduce — there's no fused-vs-unfused distinction on the torch side), so it rides
        # BOTH rows as the same reference. MX weight families only: F.scaled_grouped_mm has no
        # bf16-act × mxfp4-weight form (W4A16's reference is the triton_kernels matmul_ogs
        # baseline) and no 128×128 block-FP8 form — enlisting those rows just paints a CRASH
        # marker that reads as a baseline failure. fused_extra = other fused-only baselines
        # (single-forward impls with no unfused form).
        # ... and same-family only: scaled_grouped_mm has no mixed-family form (the W4A8
        # mxfp4-weight x mxfp8-act row raises a contraction-dim mismatch on the packed rhs).
        torch_arm_t = ("torch",) if _torch_arm_enlisted(cfg) else ()
        # the status quo an fgm integration replaces: transformers@main on this checkpoint, via its
        # finegrained_fp8 experts dispatch. It belongs on the UNFUSED row — it applies the GLU in
        # Python between two GEMMs (`self._apply_gate`), so it has no fused epilogue; comparing it
        # against our fused path would be apples-to-oranges. BLOCK-SCALE FP8 only: that dispatch is
        # built around block_size and is transformers' only quantized MoE experts path (GPT-OSS
        # MXFP4 goes through mxfp4.py/triton_kernels instead; MXFP8/NVFP4 MoE has none). Feeding it
        # an MX checkpoint faults the CUDA context (illegal access), killing the whole shard.
        # It runs wherever the kernel it loads is already a baseline AND the activations are
        # quantized: its forward hands `block_size` straight to grouped_matmul (None = MX), so
        # MXFP4/MXFP8 checkpoints work, not just block-scale FP8. It cannot express bf16
        # activations (W4A16) — it always quantizes — and feeding it those faults the CUDA context.
        # nvfp4-gemm is NOT enlisted on the MoE rows. That integration has no MoE kernel, so the
        # only way to run it here is a dense GEMM per expert — 8.8ms against our 47us, which is a
        # statement about the missing kernel rather than a comparison of kernels, and one bar that
        # tall flattens every other bar in the panel. It stays on the linear row, where the two are
        # doing the same job.
        quant_arms = (
            ("finegrained-kernels",) + cfg["baselines"] + cfg.get("fused_extra", ()) + torch_arm_t + REFERENCE_ARMS
        )
        # soft-imported arms drop out where their package is absent; the TRT-LLM fp8-block
        # kernel additionally drops on clamped/scaled SwiGLU rows — passing its gemm1_alpha/
        # beta/clamp_limit there still answers a different function (measured rel 4.4e-1 vs
        # 2e-2 unclamped, and the same scalars land at 2.6e-3 on its fp4 kernel), so a bar
        # would be timing the wrong math
        trtllm_gated_gap = cfg["weights"] not in ("mxfp4", "nvfp4") and not (
            cfg["swiglu_alpha"] is None and cfg["swiglu_limit"] is None
        )
        unavailable = (
            (("vllm",) if vllm_fused_experts is None else ())
            + (("trtllm",) if trtllm_fp8_block_scale_routed_moe is None or trtllm_gated_gap else ())
            + (("fbgemm",) if _fbgemm_rowwise_grouped is None else ())
        )
        unavailable += ("vllm_marlin",) if fused_marlin_moe is None or apply_gptq_marlin_linear is None else ()
        unavailable += ("flashinfer_cutlass_moe",) if _fi_cutlass_moe is None else ()
        unavailable += ("humming",) if _humming is None else ()
        unavailable += (
            ("flashinfer_mxint4",)
            if (
                trtllm_mxint4_block_scale_routed_moe is None
                or DEVICE != "cuda"
                or ACCELERATOR.get_device_capability()[0] != 10
            )
            else ()
        )
        for name in cfg["baselines"]:
            if name in unavailable:
                print(f"      [{name} unavailable on this installation]", flush=True)
        quant_arms = tuple(
            a
            for a in quant_arms
            if a not in unavailable
            and (a != "marlin" or fused_marlin_moe is not None and apply_fp8_marlin_linear is not None)
        )
        # transformers@main runs the legacy finegrained-fp8 hub kernel: keep it last so an
        # unexpected CUDA fault there preserves the other timings
        _TRAP_RISK = ("transformers@main",)
        quant_arms = tuple(a for a in quant_arms if a not in _TRAP_RISK) + tuple(
            a for a in quant_arms if a in _TRAP_RISK
        )
        if ONLY_ARMS is not None:
            quant_arms = tuple(a for a in quant_arms if a in ONLY_ARMS)
        if wanted("quantized", pname) and quant_arms:
            bench_problem_row("quantized", pname, cfg, quant_arms, weights, rows_out)
    elif kind == "bf16":
        # sonic's kernel computes plain SwiGLU only — its integration raises on the clamped/scaled
        # variants (alpha/limit), so enlisting those rows would paint a CRASH that reads as a
        # sonic bug rather than an unsupported activation
        plain_glu = cfg["swiglu_alpha"] is None and cfg["swiglu_limit"] is None
        arms = tuple(
            a
            for a in cfg["baselines"]
            if (a != "sonicmoe" or plain_glu)
            and (a != "vllm" or plain_glu or _vllm_swigluoai(cfg))
            and (a != "vllm" or vllm_fused_experts is not None)
        )
        # megablocks is bf16-only (no quantized path), so it belongs on this row and nowhere else
        if hubs.megablocks is not None and plain_glu:
            arms = arms + ("megablocks",)
        arms = ("finegrained-kernels",) + arms
        if ONLY_ARMS is not None:
            arms = tuple(a for a in arms if a in ONLY_ARMS)
        if arms:
            bench_problem_row("unquantized", pname, cfg, arms, weights, rows_out)
    else:  # linear
        bench_linear_row("linear quantized", pname, cfg, rows_out)


# flat, deterministic task list (one entry per problem × row-group), filtered by the CLI substrings
TASKS = (
    [("moe", p, c) for p, c in MOE_PROBLEMS.items() if wanted("quantized", p)]
    + [("bf16", p, c) for p, c in BF16_PROBLEMS.items() if wanted("unquantized", p)]
    + [("linear", p, c) for p, c in LINEAR_PROBLEMS.items() if wanted("linear quantized", p)]
)


def _row_arms(task) -> set:
    """Every arm a bench row enlists: ours, its baselines and extras, the torch and reference arms where they run."""
    kind, _, cfg = task
    arms = {"finegrained-kernels"} | set(cfg.get("baselines", ())) | set(cfg.get("fused_extra", ()))
    if kind == "moe" and _torch_arm_enlisted(cfg):
        arms.add("torch")
    if kind in ("moe", "linear"):
        arms |= set(REFERENCE_ARMS)
    return arms


if ONLY_ARMS is not None:  # only the rows that enlist a requested arm
    TASKS = [t for t in TASKS if set(ONLY_ARMS) & _row_arms(t)]

rows = []
if REPLOT:
    rows = _load_rows_csv(_CSV)
elif _SHARD is None and not MOCK:
    # A fresh process per case keeps a faulting optional baseline from poisoning later cases.

    shard_paths = [os.path.join(_HERE, f"bench_moe{suffix}.shard{i}.csv") for i in range(len(TASKS))]
    for sp in shard_paths:  # a leftover shard from a prior run must never merge as fresh data
        if os.path.exists(sp):
            os.unlink(sp)
    # --devices pins the workers to specific physical GPUs (default: 0..GPUS-1); a box whose
    # low-numbered GPUs are busy can still fan out.
    devices = [d.strip() for d in ARGS.devices.split(",") if d.strip()]
    if devices and len(devices) != GPUS:
        raise SystemExit(f"--devices lists {len(devices)} device(s) but --gpus is {GPUS}")
    worker_flags = (["--smoke"] if SMOKE else []) + ([] if PRESWIZZLE else ["--no-preswizzle"])
    if ARGS.suffix is not None:
        worker_flags += ["--suffix", ARGS.suffix]
    if ARGS.arms is not None:
        worker_flags += ["--arms", ARGS.arms]
    if ARGS.regimes is not None:
        worker_flags += ["--regimes", ARGS.regimes]

    # one shared queue: a device takes the next case when it frees up, so a slow case (a cold
    # 100-trial tune) holds one GPU instead of the fixed i % GPUS list queued behind it
    pending = iter(range(len(TASKS)))
    pending_lock = threading.Lock()

    def _run_device(g):
        device = devices[g] if devices else (os.environ.get(DEVICE_MASK_ENV, "0") if GPUS == 1 else str(g))
        failed = 0
        while True:
            with pending_lock:
                i = next(pending, None)
            if i is None:
                return failed
            failed += (
                subprocess.run(
                    [sys.executable, os.path.abspath(__file__), "--gpus", "1", *worker_flags, *FILTERS],
                    env={**os.environ, DEVICE_MASK_ENV: device, "BENCH_SHARD": f"{i}/{len(TASKS)}"},
                ).returncode
                != 0
            )

    with ThreadPoolExecutor(max_workers=GPUS) as pool:
        nfail = sum(pool.map(_run_device, range(GPUS)))
    missing = [
        g for g, sp in enumerate(shard_paths) if not os.path.exists(sp) or os.path.getsize(sp) <= len(_CSV_HEADER)
    ]
    if nfail or missing:
        raise SystemExit(
            f"{nfail}/{len(TASKS)} task worker(s) exited non-zero; shards missing/empty: {missing} — "
            "results are incomplete, not merging (rerun; a partial figure misreads as a full one)"
        )
    with open(_CSV, "w") as out:  # merge shard CSVs (skip repeated headers)
        out.write(_CSV_HEADER)
        for sp in shard_paths:
            with open(sp) as f:
                next(f, None)
                out.writelines(f)
    rows = _load_rows_csv(_CSV)
else:
    # Mock run or a worker assigned one case by the coordinator.
    shard, nshards = (int(x) for x in _SHARD.split("/")) if _SHARD else (0, 1)
    try:
        for i, (kind, pname, cfg) in enumerate(TASKS):
            if i % nshards == shard:
                _run_task(kind, pname, cfg, rows)
    finally:
        if _SHARD is not None:  # Preserve completed measurements even if this case fails.
            _write_rows_csv(os.path.join(_HERE, f"bench_moe{suffix}.shard{shard}.csv"), rows)
    if _SHARD is not None:  # The coordinator merges and plots.
        sys.exit(0)


# ── Shared figure: categories × (decode | prefill) ──

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

# ONE quantized row. Impls with a fused path are benched fused (their best); transformers@main
# has only the two-GEMM shape, so that is what it contributes. No fused/unfused split in the
# figure — it is an internal distinction of ours that most baselines do not have.
# Weight-only recipes (W*A16) and activation-quantized ones meet almost disjoint rival sets, so they
# get their own panels: no panel carries more arms than a palette can keep apart.
ROW_ORDER = ["quantized", "quantized weight-only", "linear quantized", "linear weight-only", "unquantized"]
ROW_LABELS = {
    "quantized": "MoE quantized activations",
    "quantized weight-only": "MoE weight-only",
    "linear quantized": "Linear quantized activations",
    "linear weight-only": "Linear weight-only",
    "unquantized": "MoE unquantized (BF16)",
}


def _panel_row(category, problem):
    if category in ("quantized", "linear quantized") and re.search(r"\bW\d+A16\b", problem):
        return "quantized weight-only" if category == "quantized" else "linear weight-only"
    return category


rows = [(_panel_row(rr, p), p, *rest) for rr, p, *rest in rows]
present_rows = [r for r in ROW_ORDER if any(rr == r for rr, *_ in rows)]


# Measured runs already merged their per-case CSVs; replot only reads them.
# Mock timings still need their CSV written here.
# --suffix lets filtered rows run concurrently on separate GPUs without racing for the same
# partial CSV/PNG (splice the pieces into bench_moe.csv afterwards)
if MOCK and not REPLOT:
    _write_rows_csv(os.path.join(_HERE, f"bench_moe{suffix}.csv"), rows)

# Each implementation uses the same modes in every category and format. The compiled
# measurement is an outline over its eager/pure-graph counterpart when compilation wins.
import matplotlib.patches as mpatches  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REGIME_MODES = {"decode": ("cudagraph", "compile"), "batch": ("cudagraph", "compile"), "prefill": ("eager", "compile")}
# One full-width panel per (category, regime), stacked, each with its own legend of the arms it
# draws: side-by-side decode/prefill squeezed ~14 model groups into half the width, and a single
# legend over ~30 arms made every panel a lookup.
panels = [
    (row, regime)
    for row in present_rows
    for regime in REGIME_TOKENS
    if any(rr == row and reg == regime for rr, _, reg, *_ in rows)
]
fig, axes = plt.subplots(max(len(panels), 1), 1, figsize=(18, 3.9 * max(len(panels), 1)), squeeze=False)
legend_order = list(dict.fromkeys(impl for _, _, _, impl, *_ in rows))


def _panel_shape(row, regime):
    """(model groups, arms in the most crowded group) of one panel."""
    groups = {}
    for rr, p, reg, *_ in rows:
        if rr == row and reg == regime:
            groups[p] = groups.get(p, 0) + 1
    return len(groups), max(groups.values(), default=1)


# One PHYSICAL bar width in every panel, the widest the most crowded panel fits: an axis spanning
# n groups draws a data unit at width / (n + 1.1), so a panel's bars are sized in its own units.
bar_phys = min((0.88 / m) / (n + 1.1) for n, m in map(lambda pr: _panel_shape(*pr), panels) if n)
for (row, regime), (ax,) in zip(panels, axes):
    panel_impls = set()
    panel_refs = set()
    missing_drawn = False
    solid_mode, overlay_mode = REGIME_MODES[regime]
    cells = [(p, i, r, par) for (rr, p, reg, i, r, par) in rows if rr == row and reg == regime]
    floor = min((v for _, _, res, _ in cells for v in res.values() if v is not None and v > 0), default=1) / 2
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())  # decade labels only
    ax.grid(axis="y", alpha=0.2, zorder=0)
    problems = list(dict.fromkeys(p for p, *_ in cells))

    # ONE fixed model order across every row (was per-panel support-sort, which
    # reordered models between rows and read as confusing). Roughly most-supported
    # first, finegrained-kernels-only (GPT-OSS, GLM-NVFP4) last; keyed on the base model so the
    # quantized/linear (GLM-5.2-NVFP4) and unquantized (GLM-5.2) rows line up.
    def _model_rank(p):
        name = p.split("/")[-1]
        for i, m in enumerate(CANONICAL_MODEL_ORDER):
            if name.startswith(m):
                return i
        return len(CANONICAL_MODEL_ORDER)

    problems.sort(key=_model_rank)
    # each panel spans only its own models; a slot is sized by its most crowded group, so a
    # sparse panel gets wide bars instead of a fullest-panel width stranded mid-axis
    width = bar_phys * (len(problems) + 1.1)
    overlay_drawn = False
    eager_only_drawn = False  # any bar shown as eager because cudagraph is unsupported?
    ticks, ticklabels = [], []
    for gi, pname in enumerate(problems):
        ticks.append(gi)
        # Wrap model and recipe names; full ids remain in the CSV.
        short = pname.split(" (")[0]
        model, _, rest = short.partition(" ")
        if short.startswith("unknown model "):  # a synthetic shape, no published checkpoint
            model, rest = "synthetic", short.removeprefix("unknown model ")
        model = model.split("/")[-1]
        rest = rest.removesuffix(" qkv-shaped")
        ticklabels.append(fill(model, 16) + (f"\n{fill(rest, 16)}" if rest else ""))
        # bars speed-ranked within the group (fastest leftmost, crashed last),
        # centered on the group's own arm count — colors identify the impls
        group = [(i, r) for p, i, r, _par in cells if p == pname and i not in REFERENCE_ARMS]
        # the reference arms are lines across the group, not bars ranked among the rivals
        span = (len(group) / 2 + 0.25) * width
        for ref_impl, style in (("runtime_dequant", (0, (4, 2))), ("loadtime_dequant", (0, (1, 1.5)))):
            ref = next((r.get(solid_mode) for p, i, r, _par in cells if p == pname and i == ref_impl), None)
            if ref is not None:
                ax.hlines(ref, gi - span, gi + span, colors="#6b6a66", linestyles=[style], linewidth=1.1, zorder=4)
                panel_refs.add(ref_impl)

        def _drawn(res):
            """The value this impl will actually show: its solid mode, else — on decode —
            its eager number. An impl that cannot be graph-captured still HAS a latency,
            and a red X hides it behind something that reads as total failure."""
            v = res.get(solid_mode)
            return v if v is not None else (res.get("eager") if solid_mode == "cudagraph" else None)

        group.sort(key=lambda t: (_drawn(t[1]) is None, _drawn(t[1]) or 0.0))
        for slot, (impl, res) in enumerate(group):
            off = (slot - (len(group) - 1) / 2) * width
            sval = res.get(solid_mode)
            eager_fb = res.get("eager") if sval is None and solid_mode == "cudagraph" else None
            panel_impls.add(impl)
            if sval is not None:
                ax.bar(gi + off, sval, width, color=IMPL_COLORS[impl], zorder=2)
            elif eager_fb is not None:
                # Cannot be graph-captured (megablocks' routing does a device->host copy;
                # nvfp4_gemm's per-expert loop has data-dependent shapes) but DOES run. Show
                # the eager cost, dot-hatched so it is never read as a cudagraph number —
                # a red X here would say "broken" about something merely 5x slower.
                ax.bar(
                    gi + off,
                    eager_fb,
                    width,
                    color=IMPL_COLORS[impl],
                    alpha=0.55,
                    edgecolor="black",
                    hatch="..",
                    linewidth=0.7,
                    zorder=2,
                )
                eager_only_drawn = True
            else:
                # Deployment mode unavailable: keep its marker above the log-axis floor.
                ax.plot(gi + off, floor * 1.25, "x", color="red", markersize=9, clip_on=False, zorder=4)
                missing_drawn = True
            # Overlay compile wins on the same implementation's eager/graph bar.
            oval = res.get(overlay_mode)
            if oval is not None and sval is not None and oval < sval:
                ax.bar(
                    gi + off, oval, width, facecolor="none", edgecolor="black", hatch="////", linewidth=0.8, zorder=3
                )
                overlay_drawn = True
    # dotted separators between model groups (so adjacent models' edge bars
    # don't read as one cluster)
    for sep in range(len(problems) - 1):
        ax.axvline(sep + 0.5, color="0.7", linestyle=":", linewidth=0.8, zorder=0)
    # same x data-range on every axis; sparse rows sit centered
    extent = max(ticks) if ticks else 0
    ax.set_xlim(-0.55, extent + 0.55)
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels, fontsize=8)
    ax.set_ylim(bottom=floor)
    ax.set_ylabel("latency (us, log scale)")
    tok = REGIME_TOKENS[regime]
    mode_note = f"solid={solid_mode}, hatch=compile-if-faster" if overlay_drawn else solid_mode
    ax.set_title(f"{ROW_LABELS[row]} — {regime} (T={tok}; {mode_note})", loc="left")
    # this panel's arms only, in one fixed order across panels (colors follow the arm)
    handles = [
        mpatches.Patch(color=IMPL_COLORS[i], label=_impl_label(i, regime)) for i in legend_order if i in panel_impls
    ]
    if overlay_drawn:
        handles.append(mpatches.Patch(facecolor="none", edgecolor="black", hatch="////", label="compile (faster)"))
    if eager_only_drawn:
        handles.append(mpatches.Patch(facecolor="none", edgecolor="black", hatch="..", label="eager (no cudagraph)"))
    if missing_drawn:
        handles.append(Line2D([], [], color="red", marker="x", linestyle="none", label="unavailable"))
    for ref_impl, style in (("runtime_dequant", (0, (4, 2))), ("loadtime_dequant", (0, (1, 1.5)))):
        if ref_impl in panel_refs:
            handles.append(Line2D([], [], color="#6b6a66", linestyle=style, linewidth=1.1, label=_impl_label(ref_impl)))
    ax.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(1.005, 1.0), fontsize=8, frameon=False, borderaxespad=0.0
    )
cache_note = "cold weights (>2xL2)" if DEVICE == "cuda" else "backend cache defaults"
fig.suptitle(
    f"GEMM + MoE quantization — finegrained-kernels vs references  "
    f"({device_name}, real model shapes; decode=cudagraph, prefill=eager; "
    f"hatch=compile-if-faster; {cache_note})",
    y=0.9995,
)
fig.tight_layout(rect=(0, 0, 1, 0.985))
out_png = os.path.join(_HERE, f"bench_moe{suffix}.png")
fig.savefig(out_png, dpi=120)
print(f"wrote {out_png}" + ("" if REPLOT else f" + bench_moe{suffix}.csv"))


# A comparison closer than this is a tie in the figures: medians from separate processes (rivals run in their own
# venv) differ by a few percent run to run, more than the in-run p10-p90 shows.
TIE_BAND = 0.03


def _plot_summary(csv_path, out_path, reference, quantized, reference_label):
    """One question per page: every implementation's speedup over ONE reference (the 1x line; right is faster), for
    the quantized rows against loadtime or runtime dequant + BF16 GEMM, or for the BF16 MoE rows against torch
    grouped_mm. Per row and regime: ours (filled, with its p10-p90) and the fastest rival (ring), joined by a bar
    that is green where we win, red where the rival wins beyond the noise (named, with its lead), grey for a tie.
    Medians of CUDA graph timings."""
    import csv
    import math
    import re

    ours = "finegrained-kernels"
    not_rivals = {ours, "runtime_dequant", "loadtime_dequant", reference}
    rival_names = {
        "trtllm": "TRT-LLM",
        "vllm": "vLLM fused_moe",
        "vllm_mm": "vLLM CUTLASS",
        "vllm_marlin": "vLLM Marlin",
        "vllm_exllama": "vLLM ExLlama",
        "marlin": "Marlin W8A16",
        "torch_mm": "torch scaled_mm",
        "torch": "torch scaled_grouped_mm",
        "torch_rowwise": "torch scaled_mm/expert",
        "torch_weight_only": "torch dequant+GEMM",
        "transformers": "torch grouped_mm",
        "transformers@main": "transformers@main",
        "flashinfer_mxint4": "FlashInfer mxint4",
        "flashinfer_cutlass_moe": "FlashInfer CUTLASS",
        "flashinfer_svdquant": "FlashInfer SVDQuant",
        "humming": "humming",
        "sonicmoe": "SonicMoE",
        "deepgemm": "DeepGEMM",
        "deepgemm_bf16": "DeepGEMM",
        "megablocks": "MegaBlocks",
        "fbgemm": "FBGEMM",
        "triton_kernels": "triton_kernels",
        "flashinfer_mm": "FlashInfer",
        "nvfp4_gemm": "nvfp4-gemm",
    }
    categories = {
        "linear quantized": "Quantized linear",
        "linear weight-only": "Weight-only linear",
        "quantized": "Quantized MoE",
        "quantized weight-only": "Weight-only MoE",
        "unquantized": "BF16 MoE",
    }
    spread, order = {}, {}  # (problem, regime) -> {impl: (p10, p50, p90)}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if r["mode"] != "cudagraph" or not r["latency_us"] or r["impl"].endswith("unfused"):
                continue
            if (r["category"] != "unquantized") != quantized:
                continue
            lat = float(r["latency_us"])
            q = tuple(float(r[c]) for c in ("p10_us", "p50_us", "p90_us")) if r.get("p50_us") else (lat, lat, lat)
            order.setdefault(r["problem"], r["category"])
            spread.setdefault((r["problem"], r["regime"]), {})[r["impl"]] = q

    def cell(problem, regime):
        """Speedups over the reference median (> 1 is faster), each as (at p90, median, at p10): ours, the fastest
        rival's name and speedups, and whether ours and the rival tie; None without ours or the reference."""
        times = spread.get((problem, regime), {})
        ref = times.get(reference)
        if ours not in times or ref is None:
            return None
        mine = times[ours]
        rivals = {k: v for k, v in times.items() if k not in not_rivals}
        rival = min(rivals, key=lambda k: rivals[k][1]) if rivals else None
        tie = rival is not None and (
            not (mine[2] < rivals[rival][0] or rivals[rival][2] < mine[0])
            or abs(rivals[rival][1] / mine[1] - 1) < TIE_BAND
        )
        return (
            tuple(ref[1] / v for v in reversed(mine)),
            rival_names.get(rival, rival),
            tuple(ref[1] / v for v in reversed(rivals[rival])) if rival else None,
            tie,
        )

    regimes = (("decode", "decode (1 token)"), ("batch", "batch (64 tokens)"), ("prefill", "prefill (8192 tokens)"))
    problems = [
        p
        for p in sorted(order, key=lambda p: (list(categories).index(order[p]) if order[p] in categories else 9, p))
        if any(cell(p, r) for r, _ in regimes)
    ]
    rows, y, headers = {}, 0, []
    for i, problem in enumerate(problems):
        if i == 0 or order[problem] != order[problems[i - 1]]:
            headers.append((y, categories.get(order[problem], order[problem])))
            y += 1
        rows[problem] = y
        y += 1
    if not rows:
        return
    speeds = [v for p in rows for r, _ in regimes if (c := cell(p, r)) for v in (c[0][1], c[2] and c[2][1]) if v]
    lo = math.floor(math.log2(max(min(speeds), 1 / 64)))
    hi = math.ceil(math.log2(min(max(speeds), 64)))
    lo, hi = min(lo, -1), max(hi, 1)

    def short(problem):  # "model · recipe": no org, no shape, no boilerplate
        name = problem.split("/", 1)[-1] if "/" in problem.split(" ", 1)[0] else problem
        name = re.sub(r"\s*\((?:N=|E\d)[^)]*\)", "", name)
        name = name.replace("unknown model ", "").replace("-Instruct", "").replace("qkv-shaped", "qkv")
        model, _, recipe = name.partition(" ")
        label = f"{model} · {recipe}" if recipe else model
        return label if len(label) <= 52 else label[:51] + "…"

    def x(v):
        return min(max(math.log2(v), lo), hi)

    def halo(ax, q, row, color):
        """A Gaussian around the median, its two halves fitted to p10 and p90 (z = 1.28) on the log axis."""
        sd_lo, sd_hi = ((abs(x(q[1]) - x(e)) / 1.2816) or 1e-3 for e in (q[0], q[2]))
        xs = [x(q[1]) + t / 40 * 3 * (sd_lo if t < 0 else sd_hi) for t in range(-40, 41)]
        hs = [0.36 * math.exp(-0.5 * (t / 40 * 3) ** 2) for t in range(-40, 41)]
        ax.fill_between(
            xs, [row - h for h in hs], [row + h for h in hs], color=color, alpha=0.28, linewidth=0, zorder=3
        )

    ink, guide = "#0b0b0b", "#e6e4de"
    ours_c, win_c, loss_c, tie_c = IMPL_COLORS[ours], "#9fd4a6", "#f0a8a0", "#d9d7d0"
    fig_s, axes = plt.subplots(1, 3, figsize=(17, 0.36 * y + 1.9), sharey=True)
    counts = {"ref": [0, 0], "rival": [0, 0, 0]}  # ref: faster, total; rival: faster, tie, slower
    for ax_s, (regime, regime_title) in zip(axes, regimes):
        for k, (problem, row) in enumerate(rows.items()):
            ax_s.axhline(row, color=guide, linewidth=0.6, zorder=0)
            c = cell(problem, regime)
            if c is None:
                continue
            mine, rival_name, rival, tie = c
            counts["ref"][0] += mine[1] > 1
            counts["ref"][1] += 1
            if rival is not None:
                won = mine[1] >= rival[1]
                counts["rival"][1 if tie else (0 if won else 2)] += 1
                halo(ax_s, rival, row, "#3d3c39")
                ax_s.plot(
                    [x(rival[1]), x(mine[1])],
                    [row, row],
                    color=tie_c if tie else (win_c if won else loss_c),
                    linewidth=4,
                    solid_capstyle="round",
                    zorder=2,
                )
                ax_s.scatter(
                    x(rival[1]),
                    row,
                    marker="o",
                    s=34,
                    facecolor="#fcfcfb",
                    edgecolor="#3d3c39",
                    linewidth=1.2,
                    zorder=4,
                )
                if not won and not tie:
                    ax_s.annotate(
                        f"{rival_name} {rival[1] / mine[1]:.2f}x",
                        (x(rival[1]), row),
                        xytext=(7, 0),
                        textcoords="offset points",
                        ha="left",
                        va="center",
                        fontsize=7,
                        color="#a1352b",
                    )
            halo(ax_s, mine, row, ours_c)
            ax_s.scatter(x(mine[1]), row, marker="o", s=44, color=ours_c, edgecolor="#fcfcfb", linewidth=0.8, zorder=5)
        ax_s.axvline(0, color="#52514e", linewidth=1.1, zorder=1)
        ticks = [2.0**e for e in range(lo, hi + 1)]
        ax_s.set_xticks(
            [math.log2(t) for t in ticks], [f"{t:g}x" if t >= 1 else f"1/{1 / t:g}x" for t in ticks], fontsize=8.5
        )
        ax_s.set_xlim(lo - 0.2, hi + 0.2)
        ax_s.set_title(regime_title, fontsize=10.5, color=ink)
        for side in ("top", "right", "left"):
            ax_s.spines[side].set_visible(False)
        ax_s.tick_params(axis="y", length=0)
    axes[1].set_xlabel(f"speedup over {reference_label} (log; right of the 1x line is faster)", fontsize=9, color=ink)
    axes[0].set_yticks(list(rows.values()), [short(p) for p in rows], fontsize=8.5)
    for row, text in headers:
        axes[0].annotate(
            text,
            (0, row),
            xycoords=("axes fraction", "data"),
            xytext=(-8, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=ink,
        )
    axes[0].set_ylim(y - 0.5, -0.8)
    handles = [
        plt.Line2D([], [], color="#52514e", linewidth=1.1, label=f"1x = {reference_label}"),
        plt.Line2D([], [], marker="o", color=ours_c, markersize=7, linestyle="", label="finegrained-kernels"),
        plt.Line2D(
            [],
            [],
            marker="o",
            color="#3d3c39",
            markerfacecolor="#fcfcfb",
            markersize=6.5,
            linestyle="",
            label="fastest rival",
        ),
        plt.Line2D([], [], color=win_c, linewidth=4, label="we are faster"),
        plt.Line2D([], [], color=tie_c, linewidth=4, label="tie (within 3% or p10-p90 overlap)"),
        mpatches.Patch(color="#3d3c39", alpha=0.28, linewidth=0, label="timing spread (Gaussian fit to p10-p90)"),
        plt.Line2D([], [], color=loss_c, linewidth=4, label="rival is faster (named, with its lead)"),
    ]
    fig_s.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.57, 1.0))
    f, t_, s_ = counts["rival"]
    what = "quantized kernels" if quantized else "BF16 MoE"
    fig_s.suptitle(
        f"finegrained-kernels {what} on {device_name}, speedup over {reference_label} (cold weights, CUDA graph)\n"
        f"faster than {reference_label} in {counts['ref'][0]} of {counts['ref'][1]} · vs the fastest rival: faster in "
        f"{f}, tied in {t_}, slower in {s_}",
        fontsize=11,
        y=1.0 + 0.75 / fig_s.get_figheight(),
        color=ink,
    )
    fig_s.tight_layout()
    fig_s.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"wrote {out_path}")


def _plot_table(csv_path, out_path):
    """The whole run as one table: rows are the problems (grouped by category), and three panels of decode / batch /
    prefill columns give our speedup over the fastest rival, over loadtime and over runtime dequant + BF16 GEMM (other
    median / ours, > 1 is faster), from CUDA graph timings. Blue is faster and orange slower; a cell whose p10-p90
    overlaps the other's is a tie (grey). A lost rival cell names the rival. BF16 MoE rows have only the rival
    panel."""
    import csv
    import math
    import re

    import matplotlib.colors as mcolors

    ours, dequant = "finegrained-kernels", "runtime_dequant"
    not_rivals = {ours, dequant, "loadtime_dequant"}
    rival_names = {
        "trtllm": "TRT-LLM",
        "vllm": "vLLM fused_moe",
        "vllm_mm": "vLLM CUTLASS",
        "vllm_marlin": "vLLM Marlin",
        "vllm_exllama": "vLLM ExLlama",
        "marlin": "Marlin",
        "torch_mm": "torch scaled_mm",
        "torch": "torch scaled_grouped_mm",
        "torch_rowwise": "torch scaled_mm",
        "torch_weight_only": "torch dequant",
        "transformers": "torch grouped_mm",
        "transformers@main": "transformers@main",
        "flashinfer_mxint4": "FlashInfer",
        "flashinfer_cutlass_moe": "FlashInfer",
        "flashinfer_svdquant": "FlashInfer",
        "humming": "humming",
        "sonicmoe": "SonicMoE",
        "deepgemm": "DeepGEMM",
        "deepgemm_bf16": "DeepGEMM",
        "megablocks": "MegaBlocks",
        "fbgemm": "FBGEMM",
        "triton_kernels": "triton_kernels",
        "flashinfer_mm": "FlashInfer",
        "nvfp4_gemm": "nvfp4-gemm",
    }
    categories = {
        "linear quantized": "Quantized linear",
        "linear weight-only": "Weight-only linear",
        "quantized": "Quantized MoE",
        "quantized weight-only": "Weight-only MoE",
        "unquantized": "BF16 MoE",
    }
    spread, order = {}, {}  # (problem, regime) -> {impl: (p10, p50, p90)}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if r["mode"] != "cudagraph" or not r["latency_us"] or r["impl"].endswith("unfused"):
                continue
            lat = float(r["latency_us"])
            q = tuple(float(r[c]) for c in ("p10_us", "p50_us", "p90_us")) if r.get("p50_us") else (lat, lat, lat)
            order.setdefault(r["problem"], r["category"])
            spread.setdefault((r["problem"], r["regime"]), {})[r["impl"]] = q

    def versus(mine, other):
        """(speedup, tie): other median / ours, and whether it is a tie (ranges overlap, or within TIE_BAND)."""
        speed = other[1] / mine[1]
        return speed, not (mine[2] < other[0] or other[2] < mine[0]) or abs(speed - 1) < TIE_BAND

    def cells(problem, regime):
        """{panel: (speedup, tie, rival name or None)} for the panels that have a comparison."""
        times = spread.get((problem, regime), {})
        if ours not in times:
            return {}
        mine, out = times[ours], {}
        reference = "loadtime_dequant"  # BF16 MoE rows have none: their own arm is the BF16 kernel
        rivals = {k: v for k, v in times.items() if k not in not_rivals}
        if rivals:
            rival = min(rivals, key=lambda k: rivals[k][1])
            out["rival"] = (*versus(mine, rivals[rival]), rival_names.get(rival, rival))
        if reference in times:
            out["bf16"] = (*versus(mine, times[reference]), None)
        if dequant in times:
            out["dequant"] = (*versus(mine, times[dequant]), None)
        return out

    regimes = (("decode", "decode"), ("batch", "batch 64"), ("prefill", "prefill 8k"))
    panels = (
        ("rival", "vs the fastest rival"),
        ("bf16", "vs loadtime dequant + BF16 GEMM"),
        ("dequant", "vs runtime dequant + BF16 GEMM"),
    )
    problems = [
        p
        for p in sorted(order, key=lambda p: (list(categories).index(order[p]) if order[p] in categories else 9, p))
        if any(cells(p, r) for r, _ in regimes)
    ]
    rows, y, headers = {}, 0, []
    for i, problem in enumerate(problems):
        if i == 0 or order[problem] != order[problems[i - 1]]:
            headers.append((y, categories.get(order[problem], order[problem])))
            y += 1
        rows[problem] = y
        y += 1

    def short(problem):  # "model · recipe": no org, no shape, no boilerplate
        name = problem.split("/", 1)[-1] if "/" in problem.split(" ", 1)[0] else problem
        name = re.sub(r"\s*\((?:N=|E\d)[^)]*\)", "", name)
        name = name.replace("unknown model ", "").replace("-Instruct", "").replace("qkv-shaped", "qkv")
        model, _, recipe = name.partition(" ")
        label = f"{model} · {recipe}" if recipe else model
        return label if len(label) <= 50 else label[:49] + "…"

    # diverging: orange (slower) - neutral - blue (faster), on log2 speedup clipped to [1/4, 4]
    cmap = mcolors.LinearSegmentedColormap.from_list("fgk", ["#b33a07", "#eb9b6a", "#f2f1ec", "#b9d3f0", "#1f63c6"])
    ink, muted, tie_c = "#0b0b0b", "#6b6a66", "#e6e5e0"
    ncol = len(panels) * len(regimes)
    gap = 0.35  # between panels
    xs = {(pi, ri): pi * (len(regimes) + gap) + ri for pi in range(len(panels)) for ri in range(len(regimes))}
    fig, ax = plt.subplots(figsize=(4.2 + 1.25 * ncol, 0.33 * y + 1.6))
    tally = {key: [0, 0] for key, _ in panels}
    for problem, row in rows.items():
        for ri, (regime, _) in enumerate(regimes):
            hit = cells(problem, regime)
            for pi, (key, _) in enumerate(panels):
                cx = xs[(pi, ri)]
                if key not in hit:
                    ax.text(cx, row, "–", ha="center", va="center", fontsize=8, color="#b4b2ab")
                    continue
                speed, tie, rival = hit[key]
                tally[key][0] += speed > 1 and not tie
                tally[key][1] += 1
                face = tie_c if tie else cmap((max(min(math.log2(speed), 2), -2) + 2) / 4)
                ax.add_patch(plt.Rectangle((cx - 0.48, row - 0.46), 0.96, 0.92, facecolor=face, edgecolor="none"))
                dark = not tie and (math.log2(speed) > 1.1 or math.log2(speed) < -0.6)
                label = f"{speed:.2f}x" if speed < 10 else f"{speed:.0f}x"
                if key == "rival" and speed < 1 and not tie:
                    ax.text(
                        cx,
                        row - 0.13,
                        label,
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="#fcfcfb" if dark else ink,
                        fontweight="bold",
                    )
                    ax.text(
                        cx, row + 0.24, rival, ha="center", va="center", fontsize=5.8, color="#fcfcfb" if dark else ink
                    )
                else:
                    ax.text(
                        cx,
                        row,
                        label,
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="#fcfcfb" if dark else ink,
                        fontweight="bold" if not tie else "normal",
                    )
    for pi, (key, title) in enumerate(panels):
        left, right = xs[(pi, 0)], xs[(pi, len(regimes) - 1)]
        w, n = tally[key]
        ax.text((left + right) / 2, -1.55, title, ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=ink)
        ax.text((left + right) / 2, -1.12, f"faster in {w} of {n}", ha="center", va="bottom", fontsize=8.5, color=muted)
        for ri, (_, rt) in enumerate(regimes):
            ax.text(xs[(pi, ri)], -0.62, rt, ha="center", va="bottom", fontsize=8.5, color=ink)
    for row, text in headers:
        ax.text(-0.62, row, text, ha="right", va="center", fontsize=9.5, fontweight="bold", color=ink)
        ax.axhline(row - 0.5, color="#d7d5ce", linewidth=0.8)
    for problem, row in rows.items():
        ax.text(-0.62, row, short(problem), ha="right", va="center", fontsize=8.3, color=ink)
    ax.set_xlim(-0.55, xs[(len(panels) - 1, len(regimes) - 1)] + 0.55)
    ax.set_ylim(y - 0.5, -1.7)
    ax.axis("off")
    legend = [
        mpatches.Patch(color=cmap(1.0), label="we are faster"),
        mpatches.Patch(color=tie_c, label="tie (within 3% or p10-p90 overlap)"),
        mpatches.Patch(color=cmap(0.0), label="we are slower (rival named)"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.6, -0.01))
    fig.suptitle(
        f"finegrained-kernels speedup (other / ours, median CUDA graph latency, cold weights) on {device_name}",
        fontsize=11.5,
        y=1.0,
        color=ink,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"wrote {out_path}")


_SUMMARY_CSV = os.path.join(_HERE, f"bench_moe{suffix}.csv") if not REPLOT else _CSV
for _name, _ref, _quantized, _label in (
    ("loadtime", "loadtime_dequant", True, "loadtime dequant + BF16 GEMM"),
    ("runtime", "runtime_dequant", True, "runtime dequant + BF16 GEMM"),
    ("bf16", "transformers", False, "torch grouped_mm"),
):
    _plot_summary(_SUMMARY_CSV, os.path.join(_HERE, f"bench_moe{suffix}_summary_{_name}.png"), _ref, _quantized, _label)
_plot_table(
    os.path.join(_HERE, f"bench_moe{suffix}.csv") if not REPLOT else _CSV,
    os.path.join(_HERE, f"bench_moe{suffix}_table.png"),
)
