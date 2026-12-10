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

"""GGML ``Q4_0`` / ``Q8_0`` payload repacks onto the integer GEMMs, at load."""

import torch
import triton
import triton.language as tl

from ..compat import device_context
from .integer import _pack_interleaved_int_tile


@triton.jit
def _repack_ggml_int_kernel(
    Blocks,
    W,
    Scales,
    ROWS,
    GROUPS,
    BITS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    VPW: tl.constexpr = 32 // BITS
    BLOCK_BYTES: tl.constexpr = 2 + 32 * BITS // 8
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    w = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    k = w[:, None] * VPW + tl.arange(0, VPW)[None, :]
    block = r[:, None, None].to(tl.int64) * GROUPS + k[None, :, :] // 32
    qoffset = k % 16 if BITS == 4 else k % 32
    raw = tl.load(
        Blocks + block * BLOCK_BYTES + 2 + qoffset[None, :, :],
        mask=(r < ROWS)[:, None, None] & (k < GROUPS * 32)[None, :, :],
        other=0,
    ).to(tl.uint32)
    if BITS == 4:
        q = (raw >> (4 * ((k % 32) // 16))[None, :, :]) & 15
    else:
        q = raw ^ 128  # signed byte to offset-binary
    words = _pack_interleaved_int_tile(q, BITS)
    tl.store(
        W + r[:, None].to(tl.int64) * (GROUPS * 32 // VPW) + w[None, :],
        words,
        mask=(r < ROWS)[:, None] & (w < GROUPS * 32 // VPW)[None, :],
    )
    group = w // (32 // VPW)
    scale_ptr = Blocks + (r[:, None].to(tl.int64) * GROUPS + group[None, :]) * BLOCK_BYTES
    mask = (r < ROWS)[:, None] & (group < GROUPS)[None, :]
    lo = tl.load(scale_ptr, mask=mask, other=0).to(tl.uint16)
    hi = tl.load(scale_ptr + 1, mask=mask, other=0).to(tl.uint16)
    d = (lo | (hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    tl.store(Scales + r[:, None].to(tl.int64) * GROUPS + group[None, :], d, mask=mask & (w % (32 // VPW) == 0)[None, :])


def repack_ggml_int(packed: torch.Tensor, quant_type: str) -> tuple[torch.Tensor, torch.Tensor, None]:
    """GGML ``Q4_0`` / ``Q8_0`` payload blocks to the existing integer GEMMs, without a GGUF parser.

    ``packed`` is uint8 ``(..., N, K // 32, block_bytes)`` (18 for Q4_0, 34 for Q8_0), in canonical
    little-endian GGML block order. A GGUF loader reshapes a tensor's raw payload to this shape first.
    Q4_0 stores the first 16 values in the low nibbles, the next 16 in the high ones; its zero is 8.
    Q8_0 stores signed int8 values; its zero becomes 128. Both use one FP16 scale per 32 values.
    Returns ``(interleaved_uint32, fp32_scales, None)``. Scales expand to FP32 because GGML's
    reference reconstructs weights in FP32 before the GEMM casts them to its activation dtype.
    No requantization, dense weight bank, or codebook-format approximation is performed.
    """
    assert quant_type in ("Q4_0", "Q8_0"), "only affine symmetric GGML Q4_0 and Q8_0 blocks are supported"
    bits = 4 if quant_type == "Q4_0" else 8
    block_bytes = 2 + 4 * bits
    assert packed.dtype == torch.uint8 and packed.ndim in (3, 4) and packed.shape[-1] == block_bytes, (
        f"{quant_type} needs uint8 (..., N, K // 32, {block_bytes}) payload blocks"
    )
    shape = packed.shape[:-2]
    groups = packed.shape[-2]
    rows = packed.numel() // (groups * block_bytes)
    W = torch.empty(*shape, groups * bits, device=packed.device, dtype=torch.uint32)
    scales = torch.empty(*shape, groups, device=packed.device, dtype=torch.float32)
    with device_context(packed.device):
        _repack_ggml_int_kernel[(triton.cdiv(rows, 16), triton.cdiv(groups * bits, 16))](
            packed.contiguous(),
            W,
            scales,
            rows,
            groups,
            BITS=bits,
            BLOCK_R=16,
            BLOCK_W=16,
            num_warps=4,
        )
    return W, scales, None
