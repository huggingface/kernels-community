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
"""The bench's CLI, device state and the weight/activation helpers several compared libraries share."""

import argparse
import os
import sys
import torch
from types import SimpleNamespace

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

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "torch-ext"))
sys.path.insert(0, os.path.join(_ROOT, "tests"))
import finegrained_kernels as fgm  # noqa: E402  local branch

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


from utils import INT_BITS, WEIGHTS, dq_int, dq_nvfp4_two_level  # noqa: E402

import transformers.utils.import_utils as _tf_import_utils  # noqa: E402

# Bench-only: transformers 5.22 caps `kernels` below 0.18.0, which turns its hub-kernel arms (DeepGEMM, SonicMoE,
# finegrained-fp8) into ImportErrors on this kernels 0.18.1 venv although their API is unchanged (they ran on it
# before the cap). Widen the cap for this process; every module imported the same function object.
_kernels_probe = _tf_import_utils.is_kernels_available
_kernels_probe.__wrapped__.__defaults__ = (_tf_import_utils.KERNELS_MIN_VERSION, "0.19.0")
_kernels_probe.cache_clear()

DEVICE = torch.accelerator.current_accelerator().type if hasattr(torch, "accelerator") else "cuda"
if DEVICE not in ("cuda", "xpu"):
    raise RuntimeError(f"unsupported accelerator {DEVICE!r}; this benchmark needs cuda or xpu")
# Only the device-visibility knob for the sharded runner is backend-specific; every other
# accelerator call goes through torch.accelerator.
DEVICE_MASK_ENV = {"cuda": "CUDA_VISIBLE_DEVICES", "xpu": "ZE_AFFINITY_MASK"}[DEVICE]
ACCELERATOR = torch.get_device_module(DEVICE)


def _mark_static(*tensors):
    for t in tensors:
        if t is not None:
            # a real model holds weights as Parameters (cudagraph-static); closure
            # tensors would be re-copied into the cudagraph buffers EVERY compiled
            # call (~150us/GB DtoD, measured 95% of compiled decode) — mark static.
            # Captured views need their own mark; it is not inherited from their base.
            torch._dynamo.mark_static_address(t)


def _integer_values(weight, bits):
    """Internal interleaved words -> unsigned logical values, for offline backend packing."""
    vpw = 32 // bits
    shifts = bits * torch.arange(vpw, device=weight.device, dtype=torch.int32)
    q = (weight.view(torch.int32)[..., None] >> shifts) & ((1 << bits) - 1)
    return torch.stack((q[..., : vpw // 2], q[..., vpw // 2 :]), -1).flatten(-3)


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


def _dequant_weight(cfg, W, Ws, W_g=None, Wz=None):
    """A checkpoint slab back to fp32 (expert-batched or 2D), for rivals that quantize it their
    own way. Integer rows carry their group and zero points, which the registry dequant drops."""
    if cfg["weights"] in INT_BITS:
        return dq_int(W, Ws, Wz, group=cfg["group"])
    g = W_g if W_g is not None else torch.ones(1, device=W.device)
    return WEIGHTS[cfg["weights"]]["dequant"](W, Ws, g)


_FP4_RANGE = 448.0 * 6.0  # NVFP4 global: e4m3 block-scale max * e2m1 max


def _bf16_weight(cfg, W, Ws, W_g):
    """The row's weight in BF16, for a rival stack that quantizes it with its own quantizer."""
    g = W_g if W_g is not None else torch.ones(1, device=W.device)
    return WEIGHTS[cfg["weights"]]["dequant"](W[None], Ws[None], g)[0].to(torch.bfloat16)


print(
    "finegrained-kernels = local build; baselines: transformers@main, DeepGEMM, "
    "vLLM fused MoE/Marlin/ExLlama, FlashInfer's TRT-LLM routed MoE/MXINT4, transformers grouped_mm/batched_mm, "
    "SonicMoE, OpenAI triton_kernels, torch.scaled_grouped_mm, "
    "nvfp4-gemm (transformers' NVFP4Linear kernel), megablocks (bf16 dMoE)"
    f"{f'  |  {GPUS} GPUs' if GPUS > 1 else ''}\n"
)

# Hub kernels loaded on first use by a task that needs them (``_run_task``), read by their arms.
hubs = SimpleNamespace(triton_kernels=None, megablocks=None, nvfp4_gemm=None)
