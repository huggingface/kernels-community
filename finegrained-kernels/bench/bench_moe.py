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

Rivals per format (each quantizes/prepares with its own stack; parity is checked against ours):
  block / per-tensor / rowwise FP8   DeepGEMM, vLLM (fused_moe, CUTLASS GEMMs), FlashInfer TRT-LLM,
                                     FBGEMM, torch.nn.functional.scaled_(grouped_)mm, transformers@main
  MXFP4 / MXFP8                      FlashInfer TRT-LLM and mm_mxfp8, DeepGEMM FP4, OpenAI
                                     triton_kernels, vLLM Marlin (MXFP4 W4A16)
  NVFP4                              FlashInfer TRT-LLM / CUTLASS / mm_fp4, vLLM CUTLASS FP4, nvfp4-gemm
  INT4/INT8 weight-only              vLLM Marlin / ExLlama, FlashInfer TRT-LLM MXINT4
  BF16                               vLLM fused_moe, SonicMoE, DeepGEMM, megablocks, torch grouped_mm/bmm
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
import json
import os
import random
import re
import statistics
import subprocess
import threading
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace
from textwrap import fill

import argparse

_parser = argparse.ArgumentParser(
    description="MoE + linear bench: finegrained-kernels vs third-party kernels and transformers main, on real model "
    "shapes.",
    epilog="Outputs land beside the script: bench_moe.csv + bench_moe.png (a filtered run writes "
    "bench_moe_partial.*; --mock writes bench_moe_mock.*).",
)
_parser.add_argument(
    "filters",
    nargs="*",
    metavar="FILTER",
    help="substring filter(s) on row/problem names (e.g. gpt-oss, 'linear quantized')",
)
_parser.add_argument(
    "--gpus",
    type=int,
    default=1,
    help="run cases across this many GPUs, with a fresh process per case; "
    "the coordinator merges the CSVs and plots (default 1)",
)
_parser.add_argument(
    "--devices",
    default="",
    help="comma-separated physical GPUs that take cases from the shared queue (default 0..gpus-1)",
)
_parser.add_argument(
    "--smoke", action="store_true", help="fast everything-compiles pass: fast-mode tunes and a 256-token prefill"
)
_parser.add_argument(
    "--mock",
    action="store_true",
    help="no GPU, no kernels: random-but-plausible latencies and parity so the figure "
    "(layout, crash markers, hatching) can be validated in seconds",
)
_parser.add_argument(
    "--replot", action="store_true", help="skip benching, rebuild the figure from the existing bench_moe.csv"
)
_parser.add_argument(
    "--no-preswizzle",
    dest="preswizzle",
    action="store_false",
    help="bench the affine (row-major) MX scale path instead of the pre-swizzled SWIZZLE_32_4_4 tcgen05 fast path",
)
_parser.add_argument(
    "--suffix",
    default=None,
    help="output-name suffix (bench_moe<suffix>.csv/png) so filtered rows can run "
    "concurrently on separate GPUs without racing for the same partial files",
)
_parser.add_argument(
    "--regimes",
    default=None,
    help="comma-separated regimes to run (decode, batch, prefill); a new regime can be added "
    "to an existing CSV without rerunning the others",
)
_parser.add_argument(
    "--arms",
    default=None,
    help="comma-separated arms to run (e.g. humming); the rest are skipped, so a new rival "
    "can be added to an existing CSV without rerunning or retuning the others",
)
ARGS = _parser.parse_args()
FILTERS = ARGS.filters
ONLY_ARMS = None if ARGS.arms is None else tuple(a.strip() for a in ARGS.arms.split(","))
GPUS = ARGS.gpus
SMOKE = ARGS.smoke
MOCK = ARGS.mock
REPLOT = ARGS.replot
# BENCH_SHARD="i/n" marks a worker subprocess spawned by the coordinator to run case i of n; it is
# the one switch that stays in the environment because the coordinator sets it.
_SHARD = os.environ.get("BENCH_SHARD")
if SMOKE:
    os.environ.setdefault("FINEGRAINED_AUTOTUNE_CONFIG", "fast")

import torch  # noqa: E402

try:
    from torch.nn.functional import ScalingType, SwizzleType, scaled_mm  # noqa: E402
except ImportError:
    ScalingType = SwizzleType = scaled_mm = None

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "torch-ext"))
sys.path.insert(0, os.path.join(_ROOT, "tests"))
import finegrained_kernels as fgm  # noqa: E402  local branch
from finegrained_kernels.autotune.timing import active_experts, do_bench, free_device_bytes, rotation_count  # noqa: E402
from finegrained_kernels.quant import fp8_act_quant_tensor_wide  # noqa: E402
from finegrained_kernels.loading.scales import dequant_block_fp8_weight, dequant_mx_weight  # noqa: E402  reference arms
from finegrained_kernels.mma import dequantize_int_weight  # noqa: E402  reference arms
from kernels import get_kernel  # noqa: E402

# kernels-community IS a trusted publisher, so the check passes whenever it can reach the Hub
# — but it verifies by calling get_organization_overview once per load and turns ANY exception
# from that call into a hard failure, and eight shards starting at once get 429ed. The flag
# skips the round-trip; it is not a claim about the repos, which the Hub already vouches for.
TRUSTED = True  # `get_kernel(..., trust_remote_code=)`: True, or an allowlist of repo ids

# --no-preswizzle benches the affine (row-major) MX scale path instead of the pre-swizzled
# SWIZZLE_32_4_4 tcgen05 fast path. Default on: the finegrained-kernels arm feeds pre-swizzled
# weight scales so the numbers reflect the max-perf path (the guard rejects non-128 gate/N,
# so we only swizzle MX weights on 128-aligned dims; everything else stays affine).
PRESWIZZLE = ARGS.preswizzle
_MX_WEIGHTS = {"mxfp8", "mxfp8_u8", "mxfp4", "nvfp4"}


def _can_preswizzle(cfg):
    # Deployment feeds ONE pre-swizzled checkpoint to both prefill (grouped) and decode (batched):
    # the interleaved gate|up + non-gate swizzle round-trips bit-exact on every fused op. Only MX
    # weights on 128-aligned dims swizzle (the descriptor reads whole 128-row blocks), and only on
    # CUDA — SWIZZLE_32_4_4 is the tcgen05 layout, so elsewhere the arms take their affine path.
    return (
        PRESWIZZLE
        and torch.accelerator.current_accelerator().type == "cuda"
        and cfg["weights"] in _MX_WEIGHTS
        and cfg["H"] % 128 == 0
        and cfg["I"] % 128 == 0
    )


# the activation format fed to the forwards, in the kernels' public vocabulary: None follows the
# weight family (the op resolves it off the weight dtypes), "bf16" is the weight-only
# mode (BF16 or FP16 inputs stay in their incoming dtype), an explicit format pins a chain (DeepSeek-V4 W4A8 pins
# "mxfp8").
def _activation_format(cfg):
    return cfg["activation_format"]


def _torch_arm_enlisted(cfg):
    """Whether a MoE row runs the ``torch`` (``F.scaled_grouped_mm``) arm: same-family MX weights and
    quantized activations, the only forms scaled_grouped_mm expresses (see the MoE row's arm list)."""
    return _quantized_acts(cfg) and cfg["weights"] in _MX_WEIGHTS and cfg["activation_format"] is None


def _quantized_acts(cfg):
    """Whether the activations are quantized at all (weight-only chains read affine scales and
    have no quantized-activation baselines)."""
    return cfg["activation_format"] != "bf16"


_NVFP4_GLOBALS = {}


def _nvfp4_input_globals(cfg, hidden, gu, gus, gu_g):
    """Calibrated NVFP4 activation globals ``(act, intermediate)`` — the offline PTQ step every
    NVFP4 deployment ships. Without the intermediate one the fused requant clips: the SwiGLU
    output's block amax divided by 6 overruns e4m3's 448 ceiling, the intermediate collapses,
    and the row measures a saturated forward (measured: rel 1.0 / cos 0.64 vs the bf16 master,
    0.16 / 0.99 once calibrated). Both stacks read the same pair, so parity stays meaningful.
    The activation amax is exact; the intermediate one comes from a 64-token / 4-expert
    sample, cached per problem."""
    key = (cfg["E"], cfg["H"], cfg["I"], hidden.shape[0])
    if key not in _NVFP4_GLOBALS:
        sample = hidden[:64].float()
        weights = dq_nvfp4_two_level(gu[:4], gus[:4], gu_g[:4]).float()
        gate_up = torch.einsum("th,eih->eti", sample, weights)
        inter = _glu(gate_up[..., : cfg["I"]], gate_up[..., cfg["I"] :], cfg)

        def amax(t):
            return (t.abs().amax() / (6.0 * 448.0)).clamp(min=1e-30).float().reshape(1)

        _NVFP4_GLOBALS[key] = (amax(hidden), amax(inter))
        _mark_static(*_NVFP4_GLOBALS[key])
    return _NVFP4_GLOBALS[key]


def _nvfp4_kwargs(cfg, hidden, gu, gus, gu_g):
    """The calibrated globals as forward kwargs (empty for non-NVFP4 rows)."""
    if cfg["weights"] != "nvfp4":
        return {}
    act_g, inter_g = _nvfp4_input_globals(cfg, hidden, gu, gus, gu_g)
    return dict(gate_up_proj_input_global_scale=act_g, down_proj_input_global_scale=inter_g)


def _preswizzle_moe_scale(scale):
    """Per-expert SWIZZLE_32_4_4 of a grouped MX weight scale ``(E, rows, K//G)`` -> the swizzled
    artifact the tcgen05 fast path reads (the library helper owns the expert-stack and byte-view
    contracts). Done once at arm setup (not timed).

    No ``gate`` argument: the interleaved gate|up layout made a gated scale slab just the ungated
    one at doubled extent, so the 6-D gate-interleaved artifact is gone. The parameter outlived it
    as a REQUIRED arg that two of four call sites did not pass, which took the finegrained-kernels
    arm out of every preswizzle row with a setup TypeError."""
    return fgm.swizzle_mx_scales(scale)


from utils import INT_BITS, WEIGHTS, dq_grouped, dq_int, dq_nvfp4_two_level, make_weights  # noqa: E402
from finegrained_kernels.quant import nvfp4_act_quant  # noqa: E402
import transformers.utils.import_utils as _tf_import_utils  # noqa: E402

# Bench-only: transformers 5.22 caps `kernels` below 0.18.0, which turns its hub-kernel arms (DeepGEMM, SonicMoE,
# finegrained-fp8) into ImportErrors on this kernels 0.18.1 venv although their API is unchanged (they ran on it
# before the cap). Widen the cap for this process; every module imported the same function object.
_kernels_probe = _tf_import_utils.is_kernels_available
_kernels_probe.__wrapped__.__defaults__ = (_tf_import_utils.KERNELS_MIN_VERSION, "0.19.0")
_kernels_probe.cache_clear()
from transformers.integrations.deepgemm import (  # noqa: E402
    deepgemm_bf16_experts_forward,
    deepgemm_fp8_fp4_experts_forward,
    deepgemm_fp8_fp4_linear,
)
from transformers.integrations.moe import (  # noqa: E402
    batched_mm_experts_forward,
    grouped_mm_experts_forward,
)
from transformers.integrations.finegrained_fp8 import (  # noqa: E402
    fp8_batched_mm_experts_forward,
    fp8_grouped_mm_experts_forward,
)
from transformers.integrations.sonicmoe import sonicmoe_experts_forward  # noqa: E402
import transformers.integrations.mxfp4 as _tfmx  # noqa: E402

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


try:
    import fbgemm_gpu.experimental.gen_ai  # noqa: E402,F401  registers the native operators

    _fbgemm_rowwise_grouped = torch.ops.fbgemm.f8f8bf16_rowwise_grouped_stacked
    _fbgemm_rowwise = torch.ops.fbgemm.f8f8bf16_rowwise
    _fbgemm_rowwise_quant = torch.ops.fbgemm.quantize_fp8_per_row
except (ImportError, AttributeError, OSError):
    try:
        import mslk.gemm  # noqa: E402,F401  registers the grouped GEMM and its compile metadata
        from mslk.quantize.triton.fp8_quantize import quantize_fp8_row as _fbgemm_rowwise_quant  # noqa: E402

        _fbgemm_rowwise_grouped = torch.ops.mslk.f8f8bf16_rowwise_grouped_stacked
        _fbgemm_rowwise = torch.ops.mslk.f8f8bf16_rowwise
    except (ImportError, AttributeError, OSError):
        _fbgemm_rowwise_grouped = None
        _fbgemm_rowwise = None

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


# kernels-community/nvfp4-gemm — the dense NVFP4 GEMM behind transformers' `NVFP4Linear`
# (upstream #47883). Linear-only: it never sees an MoE, because experts are fused 3-D
# parameters rather than nn.Linear. Benched here two ways — as a 2D GEMM against our
# matmul_2d (apples to apples), and looped per expert over the routed rows, which is what
# an MoE would cost if it were served by that integration.
try:
    from transformers.integrations.hub_kernels import lazy_load_kernel as _hub_kernel  # noqa: E402

    _nvfp4_gemm = None  # loaded only by an NVFP4 dense task
except Exception:
    _nvfp4_gemm = None
# megablocks dropless-MoE (dMoE) — the hub build, NOT a local pip install: megablocks pins an
# older torch, so installing it from source downgrades the environment out from under every other
# arm. Loaded like the rest of the roster.
_megablocks = None  # loaded only by a BF16 task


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

triton_kernels_hub = None

DEVICE = torch.accelerator.current_accelerator().type if hasattr(torch, "accelerator") else "cuda"
if DEVICE not in ("cuda", "xpu"):
    raise RuntimeError(f"unsupported accelerator {DEVICE!r}; this benchmark needs cuda or xpu")
# Only the device-visibility knob for the sharded runner is backend-specific; every other
# accelerator call goes through torch.accelerator.
DEVICE_MASK_ENV = {"cuda": "CUDA_VISIBLE_DEVICES", "xpu": "ZE_AFFINITY_MASK"}[DEVICE]
ACCELERATOR = torch.get_device_module(DEVICE)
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
    "nemotron-diff",
    "unknown model",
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


def _mark_static(*tensors):
    for t in tensors:
        if t is not None:
            # a real model holds weights as Parameters (cudagraph-static); closure
            # tensors would be re-copied into the cudagraph buffers EVERY compiled
            # call (~150us/GB DtoD, measured 95% of compiled decode) — mark static.
            # Captured views need their own mark; it is not inherited from their base.
            torch._dynamo.mark_static_address(t)


def _integer_weight(cfg, n, k, experts):
    weight, scale, _ = WEIGHTS[cfg["weights"]]["make"](n, k, experts, group=cfg["group"])
    scale = scale.to(cfg["dtype"])
    bits = INT_BITS[cfg["weights"]]
    zero = (
        torch.randint(1, (1 << bits) - 1, scale.shape, device=DEVICE, dtype=torch.uint8) if cfg["asymmetric"] else None
    )
    return weight, scale, zero


def _integer_values(weight, bits):
    """Internal interleaved words -> unsigned logical values, for offline backend packing."""
    vpw = 32 // bits
    shifts = bits * torch.arange(vpw, device=weight.device, dtype=torch.int32)
    q = (weight.view(torch.int32)[..., None] >> shifts) & ((1 << bits) - 1)
    return torch.stack((q[..., : vpw // 2], q[..., vpw // 2 :]), -1).flatten(-3)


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


def _glu(gate, up, cfg):
    a, lim = cfg["swiglu_alpha"], cfg["swiglu_limit"]
    if lim is not None:
        gate, up = gate.clamp(max=lim), up.clamp(-lim, lim)
    if a is not None:
        return (up + 1.0) * (gate * torch.sigmoid(a * gate))
    return torch.nn.functional.silu(gate) * up


class _Experts:
    """Duck-typed experts module for the transformers-integration forwards
    (grouped_mm/batched_mm, SonicMoE, DeepGEMM): our (E, out, in) layout is their
    ``is_transposed=False``; gate|up rows are stacked (concatenated), not interleaved."""

    config = SimpleNamespace(hidden_act="silu")
    has_post_expert_norm = False

    def __init__(self, cfg, gu, dn, gus=None, dns=None):
        self.num_experts = cfg["E"]
        self.has_gate, self.has_bias = True, False
        self.is_transposed, self.is_concatenated = False, True
        # the reference forwards read this like `act_fn`: a name when the model normalizes each
        # expert application before the routing weights, None when it does not
        self.post_expert_norm_name = None
        self.has_post_expert_norm = False
        self._is_expert_parallel = False
        self.gate_up_proj, self.down_proj = gu, dn
        self.gate_up_proj_scale_inv, self.down_proj_scale_inv = gus, dns
        self.block_size = cfg["block_size"]
        self.activation_scheme = "dynamic"
        self._deepgemm_disabled = False
        self.act_fn = torch.nn.functional.silu
        self.swiglu_alpha = cfg["swiglu_alpha"]
        self.swiglu_limit = cfg["swiglu_limit"]
        self._cfg = cfg

    def _apply_gate(self, gate_up_out):
        gate, up = gate_up_out.chunk(2, dim=-1)
        return _glu(gate, up, self._cfg).to(gate_up_out.dtype)


# ── MoE impl arms: each returns a no-arg closure computing the full forward ──


def _interleave_rows(t):
    """``[gate rows; up rows]`` -> ``[g0, u0, g1, u1, ...]`` along dim -2; a scale grid follows the
    same rule at its own row count (128x128 block scales per 128-row block, MX per row). Byte-level
    for 1-byte float8 dtypes."""
    if t is None or t.shape[-2] < 2:
        # a per-tensor scale is ONE value covering the whole gate|up stack: no rows to reorder
        return t
    byte_view = t.element_size() == 1 and t.dtype.is_floating_point
    src = t.view(torch.uint8) if byte_view else t
    n = src.shape[-2] // 2
    out = torch.stack((src[..., :n, :], src[..., n:, :]), dim=-2).reshape(src.shape)
    return out.view(t.dtype) if byte_view else out


def _interleave_gate_up(gu, gus):
    """The bench's gate|up is stacked; the finegrained-kernels arms read it interleaved."""
    return _interleave_rows(gu), _interleave_rows(gus)


# Arm signature lexicon: `hidden` (T, H) tokens, `idx`/`w` (T, top_k) routing; `gu`/`gus`/`gu_g` the
# gate|up weight stack (E, 2I, H), its block-scale grid and its NVFP4 per-expert global; `dn`/`dns`/
# `dn_g` the same for down (E, H, I). Scales are None for BF16, globals None outside NVFP4.
def _static_act_kwargs(cfg, hidden):
    """The calibrated activation scales a static row runs with: one per expert, the shape a
    static MoE checkpoint carries (each expert is its own quantized module). The VALUES only set
    the quantization grid — timing does not depend on them — and both arms get the same ones, so
    the parity print stays meaningful. ``{}`` on a dynamic row, which quantizes per call."""
    if not cfg.get("static"):
        return {}
    scale = (hidden.float().abs().amax() / 448.0).clamp(min=1e-12)
    # one calibrated value, held per expert: the shape the kernels index, and the only form a
    # row with a TRT-LLM per-tensor baseline can use (their API quantizes the hidden once)
    per_expert = scale.expand(cfg["E"]).contiguous()
    _mark_static(per_expert)
    return {"gate_up_proj_activation_scale": per_expert, "down_proj_activation_scale": per_expert}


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


def _check_upstream_fp8_offsets(cfg, grouped, gu, dn):
    # the pinned finegrained-fp8 MX grouped readers behind transformers@main use int32 expert offsets
    if grouped and cfg["weights"] in _MX_WEIGHTS:
        size = max(t.numel() * t.element_size() for t in (gu, dn))
        if size > 2**31:
            raise RuntimeError(
                "finegrained-fp8 hub kernel: MX prefill has unsafe 32-bit expert offsets for this weight stack"
            )


def transformers_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, *_):
    """transformers.integrations.moe reference: grouped_mm (prefill) / batched_mm (decode)."""
    mod = _Experts(cfg, gu, dn)
    fwd = grouped_mm_experts_forward if grouped else batched_mm_experts_forward
    return lambda: fwd(mod, hidden, idx, w)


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


def transformers_main_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, *_):
    """``transformers`` main on a quantized checkpoint — its ``finegrained_fp8`` integration
    (fp8_grouped_mm / fp8_batched_mm experts dispatch), which loads the finegrained-fp8 hub kernel
    behind a Python wrapper. This is the status quo an fgm integration would replace, so it is the
    reference for what integrating fgm buys end-to-end."""
    _check_upstream_fp8_offsets(cfg, grouped, gu, dn)
    mod = _Experts(cfg, gu, dn, gus, dns)
    fwd = fp8_grouped_mm_experts_forward if grouped else fp8_batched_mm_experts_forward
    return lambda: fwd(mod, hidden, idx, w)


def sonicmoe_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, *_):
    mod = _Experts(cfg, gu, dn)
    return lambda: sonicmoe_experts_forward(mod, hidden, idx, w)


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


def _trtllm_fp4_pad(t, rows, cols, gated):
    """Zero-pad an fp4 byte/scale tensor to the padded expert geometry. Gated tensors pad
    each half separately (the [up; gate] halves stay contiguous); zero e2m1 bytes and zero
    scale bytes both decode to 0, so the padded lanes contribute nothing."""
    if gated:
        half = t.shape[1] // 2
        up, gate = t[:, :half], t[:, half:]
        zeros = torch.zeros(t.shape[0], rows // 2 - half, t.shape[2], dtype=t.dtype, device=t.device)
        t = torch.cat([up, zeros, gate, zeros], dim=1)
    return torch.nn.functional.pad(t, (0, cols - t.shape[2], 0, rows - t.shape[1])).contiguous()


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


def _dequant_weight(cfg, W, Ws, W_g=None, Wz=None):
    """A checkpoint slab back to fp32 (expert-batched or 2D), for rivals that quantize it their
    own way. Integer rows carry their group and zero points, which the registry dequant drops."""
    if cfg["weights"] in INT_BITS:
        return dq_int(W, Ws, Wz, group=cfg["group"])
    g = W_g if W_g is not None else torch.ones(1, device=W.device)
    return WEIGHTS[cfg["weights"]]["dequant"](W, Ws, g)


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


def deepgemm_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, *_):
    """DeepGEMM M-grouped experts (transformers integration): FP8 128-block (UE8M0
    scales on SM100) or FP4 (int8-packed weights, group-32 UE8M0) with FP8 acts."""
    mod = _Experts(cfg, gu, dn, gus, dns)
    return lambda: deepgemm_fp8_fp4_experts_forward(mod, hidden, idx, w)


def deepgemm_bf16_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, *_):
    mod = _Experts(cfg, gu, dn)
    return lambda: deepgemm_bf16_experts_forward(mod, hidden, idx, w)


def triton_kernels_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, gu_g, dn_g, logits, *_):
    """OpenAI triton_kernels MXFP4 experts (transformers' GPT-OSS path): fused
    ``matmul_ogs`` gate_up+SwiGLU → down over a swizzled MXFP4 weight layout. The
    quantize+swizzle is load-time weight prep (done here, before the timed closure —
    same as our offline packing); the timed call is routing + the two matmuls. One
    fused forward handles any T, so it serves both decode and prefill."""
    import transformers.integrations.mxfp4 as tfmx  # pulls the OAI triton_kernels hub build

    E, H, inter = cfg["E"], cfg["H"], cfg["I"]
    pc = triton_kernels_hub.matmul_ogs.PrecisionConfig
    flex = triton_kernels_hub.matmul_ogs.FlexCtx
    inflex = triton_kernels_hub.matmul_ogs.InFlexData

    def prep(bf16_w):  # (E, out, in) bf16 -> swizzled mxfp4 weight + precision config
        tw, ws = tfmx.quantize_to_mxfp4(bf16_w.transpose(-1, -2).contiguous(), triton_kernels_hub)
        tw, ws = tfmx.swizzle_mxfp4(tw, ws, triton_kernels_hub)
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
    rd, gi, si = triton_kernels_hub.routing.routing(logits, cfg["top_k"], sm_first=True)
    return lambda: experts(hidden, rd, gi, si)


def megablocks_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, *_):
    """megablocks dropless-MoE: block-sparse grouped GEMM over the routed rows, its own
    permute/histogram/gather ops inside the timed call. Driven through
    ``ParallelDroplessMLP.forward(x, scores, expert_weights, top_experts)`` so the bench's OWN
    routing is used, matching every other arm — ``dMoE`` would run its internal router instead
    and measure a different problem.

    bf16 only: megablocks has no quantized path, so this is the unquantized MoE reference —
    compare it against ``deepgemm_bf16`` and the bf16 row, not against the quantized arms."""
    E, I2, H = gu.shape
    inter = I2 // 2
    args = _megablocks.Arguments(
        hidden_size=H,
        ffn_hidden_size=inter,
        moe_num_experts=E,
        moe_top_k=cfg["top_k"],
        bf16=True,
        fp16=False,
        device=hidden.device,
        moe_capacity_factor=0,
        # sparse (stk block-sparse) is refused on triton >= 3.2; "grouped" is the grouped-GEMM
        # backend, which is the path megablocks actually recommends on current stacks anyway
        # sparse (stk block-sparse) is refused on triton >= 3.2; "grouped" is the grouped-GEMM
        # backend megablocks recommends on current stacks. mlp_type="glu" is required for SwiGLU
        # models — the default MLP is UNGATED and sizes w1 as [E*I, H], so a gate|up stack cannot
        # load into it.
        mlp_impl="grouped",
        mlp_type="glu",
        # forward returns (out, bias) unless this is off, and a tuple breaks the parity check
        return_bias=False,
        # megablocks defaults to tanh-approx GELU; the roster's models are SiLU, and the mismatch
        # reads as a plausible-looking 3.7e-2 parity rather than as an error
        activation_fn=torch.nn.functional.silu,
    )
    mlp = _megablocks.ParallelDroplessMLP(args).to(hidden.device, torch.bfloat16)
    # the bench's gate|up is INTERLEAVED (gate at even rows, up at odd); megablocks wants the
    # [gate; up] halves, so de-interleave once, offline
    with torch.no_grad():
        # the GLU MLP holds gate and up as separate w1/v1 tensors: split the stacked halves
        gate, up = gu[..., :inter, :], gu[..., inter:, :]
        # every megablocks GLU buffer is [E*I, H]. gate/up already are (E, I, H), but the bench's
        # down is (E, H, I) — it must be TRANSPOSED, not reshaped: the element count matches either
        # way, so a bare reshape silently scrambles it (parity 1.4e+00, not a crash).
        for name, src in (("w1", gate), ("v1", up), ("w2", dn.transpose(1, 2))):
            buf = getattr(mlp.mlp, name, None)
            if buf is None:
                raise RuntimeError(f"megablocks GLU MLP has no {name}; API changed")
            if buf.numel() != src.numel():
                raise RuntimeError(
                    f"megablocks {name} wants {tuple(buf.shape)} ({buf.numel()} elems), "
                    f"source has {tuple(src.shape)} ({src.numel()})"
                )
            buf.copy_(src.contiguous().reshape(buf.shape).to(torch.bfloat16))
            _mark_static(buf)
    scores = torch.zeros(hidden.shape[0], E, device=hidden.device, dtype=torch.bfloat16)
    scores.scatter_(1, idx.long(), w.to(torch.bfloat16))
    # belt and braces: some builds still hand back (out, bias)

    def run():
        out = mlp(hidden, scores, w.to(torch.bfloat16), idx.long())
        return out[0] if isinstance(out, tuple) else out

    return run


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
        tw, tws = _tfmx.quantize_to_mxfp4(tw_bf, triton_kernels_hub)
        tw, tws = _tfmx.swizzle_mxfp4(tw, tws, triton_kernels_hub)
        _mark_static(tw.storage.data, tws.storage.data)
        tk_pc = triton_kernels_hub.matmul_ogs.PrecisionConfig(
            weight_scale=tws,
            flex_ctx=triton_kernels_hub.matmul_ogs.FlexCtx(rhs_data=triton_kernels_hub.matmul_ogs.InFlexData()),
        )
        tk_ogs = triton_kernels_hub.matmul_ogs.matmul_ogs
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

        if scaled_mm is None:
            torch_mm = None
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
    if _nvfp4_gemm is not None and cfg["weights"] == "nvfp4":
        # their packer takes a bf16 weight and produces its OWN layout, so feed it the
        # dequantized tensor — `W` is already packed E2M1 (uint8, two values per byte), and
        # casting those bytes to bf16 hands it a K/2-wide matrix ("expected 3072 input
        # features, got 6144"). Same underlying weight, each stack quantizing it its own way,
        # which is how every other baseline here is treated.
        _w_bf16 = WEIGHTS["nvfp4"]["dequant"](
            W[None], Ws[None], (W_g if W_g is not None else torch.ones(1, device=W.device))
        )[0].to(torch.bfloat16)
        _pw = _nvfp4_gemm.pack(_w_bf16, device=x.device)
        _mark_static(_pw.qweight, _pw.sf, _pw.global_scale, _pw.sf_rowmajor)
        linear_arms["nvfp4_gemm"] = lambda: _nvfp4_gemm.gemm(_pw, x)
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


_FP4_RANGE = 448.0 * 6.0  # NVFP4 global: e4m3 block-scale max * e2m1 max


def _bf16_weight(cfg, W, Ws, W_g):
    """The row's weight in BF16, for a rival stack that quantizes it with its own quantizer."""
    g = W_g if W_g is not None else torch.ones(1, device=W.device)
    return WEIGHTS[cfg["weights"]]["dequant"](W[None], Ws[None], g)[0].to(torch.bfloat16)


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
print(
    "finegrained-kernels = local build; baselines: transformers@main, DeepGEMM, "
    "vLLM fused MoE/Marlin/ExLlama, FlashInfer's TRT-LLM routed MoE/MXINT4, transformers grouped_mm/batched_mm, "
    "SonicMoE, OpenAI triton_kernels, torch.scaled_grouped_mm, "
    "nvfp4-gemm (transformers' NVFP4Linear kernel), megablocks (bf16 dMoE)"
    f"{f'  |  {GPUS} GPUs' if GPUS > 1 else ''}\n"
)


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
    global triton_kernels_hub, _megablocks, _nvfp4_gemm
    if not (MOCK or REPLOT):
        if "triton_kernels" in cfg.get("fused_extra", ()) + cfg["baselines"] and triton_kernels_hub is None:
            triton_kernels_hub = get_kernel(
                "kernels-community/gpt-oss-triton-kernels", version=1, trust_remote_code=TRUSTED
            )
            _tfmx.triton_kernels_hub = triton_kernels_hub
        if kind == "bf16" and _megablocks is None:
            try:
                _megablocks = get_kernel("kernels-community/megablocks", version=1, trust_remote_code=TRUSTED)
            except Exception:
                pass
        if kind == "linear" and cfg["weights"] == "nvfp4" and not cfg.get("svdquant_rank") and _nvfp4_gemm is None:
            try:
                _nvfp4_gemm = _hub_kernel("nvfp4")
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
            + (("torch_rowwise",) if scaled_mm is None else ())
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
        if _megablocks is not None and plain_glu:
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
