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
"""transformers arms: the BF16 ``grouped_mm`` / ``batched_mm`` experts forwards and transformers@main's
``finegrained_fp8`` experts dispatch."""

from common import _Experts, _MX_WEIGHTS

from transformers.integrations.moe import (
    batched_mm_experts_forward,
    grouped_mm_experts_forward,
)
from transformers.integrations.finegrained_fp8 import (
    fp8_batched_mm_experts_forward,
    fp8_grouped_mm_experts_forward,
)

__all__ = ["grouped_mm_experts_forward", "transformers_arm", "transformers_main_arm"]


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


def transformers_main_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, *_):
    """``transformers`` main on a quantized checkpoint — its ``finegrained_fp8`` integration
    (fp8_grouped_mm / fp8_batched_mm experts dispatch), which loads the finegrained-fp8 hub kernel
    behind a Python wrapper. This is the status quo an fgm integration would replace, so it is the
    reference for what integrating fgm buys end-to-end."""
    _check_upstream_fp8_offsets(cfg, grouped, gu, dn)
    mod = _Experts(cfg, gu, dn, gus, dns)
    fwd = fp8_grouped_mm_experts_forward if grouped else fp8_batched_mm_experts_forward
    return lambda: fwd(mod, hidden, idx, w)
