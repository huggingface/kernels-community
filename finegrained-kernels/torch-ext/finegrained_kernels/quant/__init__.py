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

"""Quantization kernels and load-time repacks, one module per format behind this interface.

- ``common``: helpers several formats share
- ``fp8``: FP8 (E4M3) activation quant
- ``fp4``: the E2M1 grid of MXFP4 and NVFP4
- ``mx``: the block-scaled activation quant of every microscaling format, MXFP8 / MXFP4 entry points
- ``nvfp4``: NVFP4 entry points
- ``svdquant``: SVDQuant activations
- ``permute``: act-order / AWQ activation passes
- ``integer``: GPTQ / AWQ / ModelOpt integer repacks
- ``gguf``: GGML ``Q4_0`` / ``Q8_0`` repacks
"""

from .common import quantize_calibrated_act, maybe_act_quant
from .fp4 import (
    e2m1_to_bf16,
    e2m1_cols_to_bf16,
    e2m1_words_to_bf16,
    e2m1_cols_to_f32,
    e2m1_cols_to_e4m3,
    e2m1_to_f32,
    e2m1_to_e4m3,
)
from .fp8 import (
    fp8_act_quant_inline,
    fp8_act_quant_block_dynamic,
    static_expert_act_operands,
    tensor_wide_act_operands,
    quantize_rows_static,
    quantize_routed_rows_per_expert,
    fp8_act_quant_tensor_wide,
    prepare_fp8_mx_inputs,
)
from .mx import (
    mx_act_quant_inline,
    _quant_block_k_pruner,
    mx_act_quant_grouped,
    mx_act_quant_routed_rows,
    mx_act_quant_routed_scales,
    swizzle_grouped_mx_scales,
    mxfp8_act_quant,
    mxfp4_act_quant,
    _launch_act_quant,
)
from .nvfp4 import nvfp4_act_quant, nvfp4_quantize_two_level
from .svdquant import svdquant_act_quant
from .permute import permute_act_cols, permute_routed_rows
from .integer import (
    interleave_int_words,
    repack_gptq_int4,
    fold_act_order_into_gate_up,
    repack_awq_int4,
    repack_modelopt_int4,
    repack_modelopt_int8,
)
from .gguf import repack_ggml_int


# offline act-quant pass per activation format (keys = ``resolve_activation_format`` results)
MX_ACT_QUANT = {
    "mxfp8": mxfp8_act_quant,
    "mxfp4": mxfp4_act_quant,
    "nvfp4": nvfp4_act_quant,
}

__all__ = [
    "MX_ACT_QUANT",
    "_launch_act_quant",
    "_quant_block_k_pruner",
    "e2m1_cols_to_bf16",
    "e2m1_cols_to_e4m3",
    "e2m1_cols_to_f32",
    "e2m1_to_bf16",
    "e2m1_to_e4m3",
    "e2m1_to_f32",
    "e2m1_words_to_bf16",
    "fold_act_order_into_gate_up",
    "fp8_act_quant_block_dynamic",
    "fp8_act_quant_inline",
    "fp8_act_quant_tensor_wide",
    "interleave_int_words",
    "maybe_act_quant",
    "mx_act_quant_grouped",
    "mx_act_quant_inline",
    "mx_act_quant_routed_rows",
    "mx_act_quant_routed_scales",
    "mxfp4_act_quant",
    "mxfp8_act_quant",
    "nvfp4_act_quant",
    "nvfp4_quantize_two_level",
    "permute_act_cols",
    "permute_routed_rows",
    "prepare_fp8_mx_inputs",
    "quantize_calibrated_act",
    "quantize_routed_rows_per_expert",
    "quantize_rows_static",
    "repack_awq_int4",
    "repack_ggml_int",
    "repack_gptq_int4",
    "repack_modelopt_int4",
    "repack_modelopt_int8",
    "static_expert_act_operands",
    "svdquant_act_quant",
    "swizzle_grouped_mx_scales",
    "tensor_wide_act_operands",
]
