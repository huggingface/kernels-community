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
"""DeepGEMM arms, through transformers' DeepGEMM integration (FP8 / FP4 / BF16 experts, FP8 linear)."""

from common import _Experts

from transformers.integrations.deepgemm import (
    deepgemm_bf16_experts_forward,
    deepgemm_fp8_fp4_experts_forward,
    deepgemm_fp8_fp4_linear,
)

__all__ = ["deepgemm_arm", "deepgemm_bf16_arm", "deepgemm_fp8_fp4_linear"]


def deepgemm_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, *_):
    """DeepGEMM M-grouped experts (transformers integration): FP8 128-block (UE8M0
    scales on SM100) or FP4 (int8-packed weights, group-32 UE8M0) with FP8 acts."""
    mod = _Experts(cfg, gu, dn, gus, dns)
    return lambda: deepgemm_fp8_fp4_experts_forward(mod, hidden, idx, w)


def deepgemm_bf16_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, *_):
    mod = _Experts(cfg, gu, dn)
    return lambda: deepgemm_bf16_experts_forward(mod, hidden, idx, w)
