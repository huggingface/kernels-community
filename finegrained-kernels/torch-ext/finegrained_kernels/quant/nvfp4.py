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

"""NVFP4 entry points over the ``mx`` kernel: activation quant and the two-level weight quant."""

import torch

from ..compat import NVFP4_SCALE_GROUP_K
from .mx import _launch_act_quant


def nvfp4_act_quant(
    x: torch.Tensor,
    swizzled: bool = False,
    global_scale: torch.Tensor | None = None,
    expert_index: torch.Tensor | None = None,
    gather_idx: torch.Tensor | None = None,
    row_multiple: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``(T, K)`` activations to NVFP4 in one kernel pass: packed-E2M1 values
    (``(T, K//2)`` int8) + E4M3 group-16 block scales (``(T, K//16)`` — ``amax/6`` rounded to
    E4M3, NOT a power of two; values divide by the DECODED scale before the E2M1 grid,
    the standard two-step). ``global_scale`` is the CALIBRATED per-tensor second level
    (fp32, the checkpoint's ``input_scale``): values are normalized by it before
    the block quant, so block scales stay in e4m3 range regardless of the activation's
    dynamic range — the canonical two-level format. The GEMM folds ``g_a·g_b`` back onto
    the accumulator (pass ``As=scales`` with ``a_global_scale=global_scale``). Per-expert globals
    need each row's expert, which ``expert_index`` gives where the caller already holds that map
    (the batched op's ``expert_ids``, sentinels and all) — it is read only when the globals are
    per expert, and ``mx_act_quant_grouped`` needs none at all, its tiles carrying an expert.
    ``None`` = single-level (``g_a = 1``). ``swizzled=True`` emits the scale directly in
    SWIZZLE_32_4_4 for the tcgen05 fast path."""
    return _launch_act_quant(
        x,
        "nvfp4",
        NVFP4_SCALE_GROUP_K,
        torch.float8_e4m3fn,
        swizzled,
        global_scale,
        expert_index,
        gather_idx,
        row_multiple=row_multiple,
    )


def nvfp4_quantize_two_level(
    weight: torch.Tensor, swizzled: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Canonical two-level NVFP4 quant of a ``(N, K)`` (or ``(K,)``-last) tensor. Returns
    ``(packed_e2m1 int8, e4m3 group-16 block scales, fp32 per-tensor global)`` — the block scale
    is the op's ``Bs`` and the global its ``b_global_scale`` (the decoupled API keeps the two levels
    as separate arguments).

    The second level is a per-tensor fp32 global = ``amax / (6 · 448)`` — the smallest global that
    keeps every e4m3 block scale in range (block ``amax/6`` after dividing by the global stays
    ``≤ 448``). Two-level quant IS single-level quant of the globally-normalized tensor, so the block
    values + scales come straight from ``nvfp4_act_quant(weight / global)``. The kernels multiply
    the folded ``g_a · g_b`` onto the accumulator; the e4m3 block scales ride ``dot_scaled`` as
    usual (activations are single-level ⇒ ``g_a = 1``)."""
    global_scale = (weight.abs().amax() / (6.0 * 448.0)).clamp(min=1e-30).float()
    # normalize in fp32: bf16 / 0-dim-fp32 stays bf16 under type promotion, and the extra
    # rounding before the block quant flips E2M1 codes vs the exact normalized tensor
    packed, block = nvfp4_act_quant((weight.float() / global_scale).contiguous(), swizzled)
    return packed.view(torch.int8), block, global_scale.reshape(1)
