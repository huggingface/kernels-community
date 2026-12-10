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
"""FBGEMM import guard: its rowwise FP8 grouped GEMM and quantizer, run by ``pytorch.rowwise_moe_arm``."""

import torch

__all__ = ["_fbgemm_rowwise", "_fbgemm_rowwise_grouped", "_fbgemm_rowwise_quant"]

# imported by name elsewhere, so defined even where the import guards below fail
_fbgemm_rowwise_quant = None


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
