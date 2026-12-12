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

"""Integer checkpoint repacks (GPTQ, AWQ, ModelOpt INT4 / INT8) into the integer GEMMs' interleaved layout, at load."""

import torch
import triton
import triton.language as tl

from ..compat import device_context


@triton.jit
def _repack_int4_kernel(
    QWeight,  # GPTQ (K // 8, N) words packed along K; AWQ (K, N // 8) words packed along N
    QZeros,  # (K // group, N // 8) words packed along N; read iff not SYMMETRIC
    Scales,  # (K // group, N)
    Perm,  # (K,) int32 act-order K order: output K row j is source row Perm[j]; None: identity (GPTQ only)
    W,  # out: (N, K // 8) uint32, eight K values per word in the interleaved order (interleave_int_words)
    Ws,  # out: (N, K // group)
    Wz,  # out: (N, K // group) uint8; written iff not SYMMETRIC
    N,
    stride_qw_0,
    stride_qw_1,
    stride_qz_0,
    stride_qz_1,
    stride_s_0,
    stride_s_1,
    ZEROS_OFFSET: tl.constexpr,
    AWQ: tl.constexpr,
    SYMMETRIC: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUPS: tl.constexpr,  # scale groups per K tile
):
    """One ``[BLOCK_SIZE_K, BLOCK_SIZE_N]`` tile of a GPTQ or AWQ int4 linear into the GEMMs' layout, its groups'
    scales and zero points with it: each value's nibble out of the source word, then eight per word along K in the
    kernels' interleaved order."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = pid_k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
    n_mask = (offs_n < N)[None, :]
    # AWQ interleaves a word's eight columns: column c sits in nibble c // 2 + 4 * (c % 2)
    n_shift = 4 * ((offs_n % 8) // 2 + 4 * (offs_n % 2)) if AWQ else 4 * (offs_n % 8)
    if AWQ:
        src = tl.load(QWeight + offs_k[:, None] * stride_qw_0 + (offs_n // 8)[None, :] * stride_qw_1, mask=n_mask)
        q = (src >> n_shift[None, :]) & 0xF
    else:
        src_k = offs_k if Perm is None else tl.load(Perm + offs_k)
        src = tl.load(QWeight + (src_k // 8)[:, None] * stride_qw_0 + offs_n[None, :] * stride_qw_1, mask=n_mask)
        q = (src >> (4 * (src_k % 8))[:, None]) & 0xF
    # the kernels' interleaved word (interleave_int_words): K offset j of the word in nibble j // 2 + 4 * (j % 2)
    j = tl.arange(0, 8)
    words = tl.sum(q.reshape(BLOCK_SIZE_K // 8, 8, BLOCK_SIZE_N) << (4 * (j // 2 + 4 * (j % 2)))[None, :, None], axis=1)
    offs_w = pid_k * (BLOCK_SIZE_K // 8) + tl.arange(0, BLOCK_SIZE_K // 8)
    K_WORDS = tl.num_programs(1) * (BLOCK_SIZE_K // 8)
    tl.store(W + offs_n[None, :] * K_WORDS + offs_w[:, None], words, mask=n_mask)

    offs_g = pid_k * GROUPS + tl.arange(0, GROUPS)
    n_groups = tl.num_programs(1) * GROUPS
    out_g = offs_n[None, :] * n_groups + offs_g[:, None]
    s = tl.load(Scales + offs_g[:, None] * stride_s_0 + offs_n[None, :] * stride_s_1, mask=n_mask)
    tl.store(Ws + out_g, s, mask=n_mask)
    if not SYMMETRIC:
        zw = tl.load(QZeros + offs_g[:, None] * stride_qz_0 + (offs_n // 8)[None, :] * stride_qz_1, mask=n_mask)
        z = (((zw >> n_shift[None, :]) & 0xF) + ZEROS_OFFSET) & 0xF  # a zero of 0 packs as 0xF under offset 1
        tl.store(Wz + out_g, z.to(tl.uint8), mask=n_mask)


def _repack_int4(qweight, qzeros, scales, K, awq, zeros_offset, symmetric, perm=None):
    groups, N = scales.shape
    group = K // groups
    assert group * groups == K and group % 8 == 0, f"K={K} is not a whole number of groups of {group}"
    block_k = group * max(1, 64 // group)  # a K tile of whole groups, at least 64 values
    assert K % block_k == 0, f"K={K} must be a multiple of {block_k}"
    W = torch.empty(N, K // 8, dtype=torch.uint32, device=qweight.device)
    Ws = torch.empty(N, groups, dtype=scales.dtype, device=scales.device)
    Wz = None if symmetric else torch.empty(N, groups, dtype=torch.uint8, device=qweight.device)
    grid = (triton.cdiv(N, 64), K // block_k)
    with device_context(qweight.device):
        _repack_int4_kernel[grid](
            qweight,
            None if symmetric else qzeros,
            scales,
            perm,
            W,
            Ws,
            Wz,
            N,
            qweight.stride(0),
            qweight.stride(1),
            *((0, 0) if symmetric else qzeros.stride()),
            scales.stride(0),
            scales.stride(1),
            ZEROS_OFFSET=zeros_offset,
            AWQ=awq,
            SYMMETRIC=symmetric,
            BLOCK_SIZE_N=64,
            BLOCK_SIZE_K=block_k,
            GROUPS=block_k // group,
        )
    return W, Ws, Wz


def interleave_int_words(words: torch.Tensor, bits: int) -> torch.Tensor:
    """Natural-order integer weight words (``(..., K // VPW)`` int32, ``VPW = 32 // bits`` unsigned values per word
    along K, the first lowest: compressed-tensors' ``pack-quantized`` layout) into the integer GEMMs' interleaved
    layout, uint32 words (the dtype marks the layout): within each word, the value at K offset ``j`` moves to slot
    ``j // 2 + (j % 2) * VPW // 2``, so one shift and one mask yield K-adjacent value pairs in a lane's two 16-bit
    halves (``int_word_pairs``). A loader-time conversion, done once per weight (the GPTQ / AWQ repacks emit this
    layout directly)."""
    assert words.dtype == torch.int32 and bits in (2, 4, 8), (
        f"int32 words of 2/4/8-bit values, got {words.dtype}/{bits}"
    )
    vpw = 32 // bits
    mask = (1 << bits) - 1
    j = torch.arange(vpw, device=words.device, dtype=torch.int32)
    values = (words.unsqueeze(-1) >> (bits * j)) & mask  # (..., words, vpw), natural slot j
    slot = j // 2 + (j % 2) * (vpw // 2)
    return (values << (bits * slot)).sum(-1, dtype=torch.int32).view(torch.uint32)


def repack_gptq_int4(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor | None = None,
    zeros_offset: int = 1,
    symmetric: bool = False,
) -> tuple[torch.Tensor, ...]:
    """A GPTQ int4 linear (``qweight`` ``(K // 8, N)``, ``qzeros`` ``(K // group, N // 8)``, ``scales``
    ``(K // group, N)``) as the int4 GEMMs' ``(weight, scale, zero)``: ``(N, K // 8)`` uint32, ``(N, K // group)``,
    ``(N, K // group)`` uint8 or ``None`` for a ``symmetric`` checkpoint (``sym=True``: every zero point 8).
    ``zeros_offset`` is what the checkpoint subtracted from each zero point before packing: 1 in the original GPTQ
    format, 0 in ``"gptq_v2"``. An act-order ``g_idx`` (``desc_act=True``: groups scattered across K) sorts K by
    group, so the weight holds ordinary contiguous groups, and returns that order too, ``(weight, scale, zero,
    perm)``: ``perm`` ``(K,)`` int32 is the ops' ``b_perm`` (the GEMM contracts ``A[..., perm]``). An identity
    ``g_idx`` (or none) keeps the three-tensor form."""
    K = qweight.shape[0] * 8
    group = K // scales.shape[0]
    natural = torch.arange(K, device=qweight.device, dtype=torch.int32) // group
    if g_idx is None or torch.equal(g_idx.to(torch.int32), natural):
        return _repack_int4(qweight, qzeros, scales, K, False, zeros_offset, symmetric)
    perm = torch.argsort(g_idx, stable=True).to(torch.int32)
    if not torch.equal(g_idx.to(torch.int32)[perm.long()], natural):
        raise ValueError(f"g_idx does not assign exactly {group} K rows to each of its {K // group} groups")
    return (*_repack_int4(qweight, qzeros, scales, K, False, zeros_offset, symmetric, perm), perm)


def fold_act_order_into_gate_up(
    gate_up: torch.Tensor,
    gate_up_scale: torch.Tensor,
    gate_up_zero: torch.Tensor | None,
    gate_up_bias: torch.Tensor | None,
    down_perm: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Fold an act-order down projection's K order into the gate|up projection that feeds it, at load: the down
    contracts its input in ``down_perm`` order, so gate|up output pair ``j`` (rows ``2j`` gate, ``2j + 1`` up,
    interleaved) takes rows ``2 * down_perm[j]`` and ``2 * down_perm[j] + 1``, with their scales, zero points and
    bias. The GLU output then comes out already in the down's order and the down runs with ``b_perm=None``.
    ``(E, 2I, ...)`` stacks with ``down_perm`` ``(E, I)``, or one linear: ``(2I, ...)`` with ``(I,)``."""
    rows = torch.stack([2 * down_perm, 2 * down_perm + 1], dim=-1).flatten(-2).long()  # (..., 2I)

    def take_rows(t):
        return None if t is None else torch.gather(t, rows.ndim - 1, rows[..., None].expand(*rows.shape, t.shape[-1]))

    bias = None if gate_up_bias is None else torch.gather(gate_up_bias, rows.ndim - 1, rows)
    return take_rows(gate_up), take_rows(gate_up_scale), take_rows(gate_up_zero), bias


def repack_awq_int4(
    qweight: torch.Tensor, qzeros: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """An AWQ (GEMM) int4 linear (``qweight`` ``(K, N // 8)``, ``qzeros`` ``(K // group, N // 8)``, both packed along N
    in AWQ's interleaved nibble order, ``scales`` ``(K // group, N)``) as the int4 GEMMs' ``(weight, scale, zero)``."""
    return _repack_int4(qweight, qzeros, scales, qweight.shape[0], True, 0, False)


@triton.jit
def _pack_interleaved_int_tile(q, BITS: tl.constexpr):
    VPW: tl.constexpr = 32 // BITS
    j = tl.arange(0, VPW)
    slot = j // 2 + (j % 2) * (VPW // 2)
    return tl.sum(q << (BITS * slot)[None, None, :], axis=2)


@triton.jit
def _repack_modelopt_int_kernel(
    QWeight,
    W,
    N,
    K,
    stride_e,
    stride_n,
    stride_k,
    BITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Signed ModelOpt values to offset-binary, K-interleaved words without an unpacked weight bank."""
    VPW: tl.constexpr = 32 // BITS
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    w = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    j = tl.arange(0, VPW)
    k = w[:, None] * VPW + j[None, :]
    if BITS == 4:
        src_n = n // 2
    else:
        src_n = n
    raw = tl.load(
        QWeight
        + tl.program_id(2).to(tl.int64) * stride_e
        + src_n[:, None, None].to(tl.int64) * stride_n
        + k[None, :, :] * stride_k,
        mask=(n < N)[:, None, None] & (k < K)[None, :, :],
        other=0,
    ).to(tl.uint32)
    if BITS == 4:
        raw >>= (4 * (n % 2))[:, None, None]
    q = (raw & ((1 << BITS) - 1)) ^ (1 << (BITS - 1))
    packed = _pack_interleaved_int_tile(q, BITS)
    tl.store(
        W + (tl.program_id(2).to(tl.int64) * N + n[:, None]) * (K // VPW) + w[None, :],
        packed,
        mask=(n < N)[:, None] & (w < K // VPW)[None, :],
    )


def _repack_modelopt_int(qweight, scales, bits):
    expected_dtype = torch.uint8 if bits == 4 else torch.int8
    assert qweight.dtype == expected_dtype and qweight.ndim in (2, 3), (
        f"ModelOpt INT{bits} weights must be 2D or 3D {expected_dtype}, got {qweight.dtype}/{qweight.ndim}D"
    )
    assert scales.device == qweight.device and scales.dtype in (torch.bfloat16, torch.float16, torch.float32), (
        "ModelOpt weight scales must be bf16/fp16/fp32 on the weight device"
    )
    N = qweight.shape[-2] * (2 if bits == 4 else 1)
    K = qweight.shape[-1]
    leading = qweight.shape[:-2]

    if bits == 8 and scales.shape == (*leading, N):
        scales = scales.unsqueeze(-1)

    assert scales.ndim == qweight.ndim and scales.shape[:-1] == (*leading, N), (
        f"ModelOpt weight scales must have shape {(*leading, N, 'K/group')}, got {tuple(scales.shape)}"
    )
    groups = scales.shape[-1]
    vpw = 32 // bits
    assert groups > 0 and K % groups == 0 and (K // groups) % vpw == 0, (
        f"K={K} must contain whole scale groups aligned to {vpw} values"
    )
    assert bits == 4 or groups == 1, "ModelOpt INT8 weight-only uses one scale per output channel"
    W = torch.empty(*leading, N, K // vpw, dtype=torch.uint32, device=qweight.device)
    experts = qweight.shape[0] if qweight.ndim == 3 else 1

    with device_context(qweight.device):
        _repack_modelopt_int_kernel[(triton.cdiv(N, 16), triton.cdiv(K // vpw, 16), experts)](
            qweight,
            W,
            N,
            K,
            qweight.stride(0) if leading else 0,
            *qweight.stride()[-2:],
            BITS=bits,
            BLOCK_N=16,
            BLOCK_W=16,
            num_warps=4,
        )

    return W, scales.contiguous(), None


def repack_modelopt_int4(qweight: torch.Tensor, scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
    """ModelOpt ``INT4_AWQ`` / blockwise weight-only export to ``(weight, scale, None)`` for the integer GEMMs.

    ``qweight`` is uint8 ``(..., N // 2, K)``: output row ``2n`` is the low signed two's-complement nibble,
    row ``2n+1`` the high nibble. ``scales`` is ``(..., N, K // group)``. Returns K-interleaved uint32
    words ``(..., N, K // 8)`` with implicit zero point 8; scales keep their dtype and calibrated values.
    Pass the checkpoint's ``pre_quant_scale``, when present, to the GEMM as ``a_pre_quant_scale`` (or fuse it
    upstream), exactly as in the exported model. This conversion neither applies it nor requantizes weights.
    ``W4A8_AWQ`` uses the same packing, plus ``activation_format='fp8'``, ``As=input_scale``, and
    ``b_global_scale=weight_scale_2`` on the GEMM; a repack alone does not apply that recipe.
    """
    return _repack_modelopt_int(qweight, scales, 4)


def repack_modelopt_int8(qweight: torch.Tensor, scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
    """ModelOpt ``INT8_WEIGHT_ONLY`` signed int8 ``(..., N, K)`` to the integer GEMMs' K-interleaved uint32
    words, implicit zero point 128. Per-channel ``scales`` is ``(..., N)`` or ``(..., N, 1)``; returned as
    ``(..., N, 1)`` without changing its dtype or values. This is W8A16, not INT8 SmoothQuant W8A8.
    """
    return _repack_modelopt_int(qweight, scales, 8)
