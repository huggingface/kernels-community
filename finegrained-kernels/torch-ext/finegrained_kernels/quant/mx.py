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

"""Block-scaled activation quant, one kernel for every microscaling format (``mxfp8``, ``mxfp4``, ``nvfp4``) on the
dense, grouped and routed grids, plus the MXFP8 / MXFP4 entry points."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from ..autotune import bayesian_autotune
from ..formats import global_scale_stride, is_per_expert_global
from .._ops import add_op_namespace_prefix
from ..compat import (
    FP8_DTYPE,
    MX_SCALE_GROUP_K,
    compile_time_only_triton_op,
    compile_time_only_triton_wrap,
    device_context,
    pdl_launch_kwargs,
    sm_count,
)
from ..swizzle import swizzle_store_block
from ..scheduling import build_tile_layout, resolve_tile_inline
from .common import store_mx_act_scales, row_padded_empty, _empty_act_scales
from .fp4 import _quant_e2m1_packed


@triton.jit
def mx_act_quant_inline(
    a_raw,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    FORMAT: tl.constexpr = tl.constexpr("mxfp8"),
):
    """Inline MX activation quant, one helper for both value grids. Per-row, per-K-group
    amax → UE8M0 scale (ceil to the next power of two via the exponent-bump trick, the
    divisor being the grid's largest magnitude) → values onto the format's grid:

    - ``"mxfp8"``: cast to E4M3 — returns ``((M, K) fp8, (M, K // SCALE_GROUP_K) uint8)``.
    - ``"mxfp4"``: round to E2M1 and pack nibble pairs (``_quant_e2m1_packed`` — hardware
      ``cvt.e2m1x2`` on sm_100, else a ``>=``-threshold bucketize; they agree off exact
      midpoints) — returns ``((M, K//2) uint8, (M, K // SCALE_GROUP_K) uint8)``.
    - ``"nvfp4"``: E4M3 scale (amax/6, not a power of two), values divide by the DECODED
      scale before the E2M1 grid — returns ``((M, K//2) uint8, (M, K // SCALE_GROUP_K) E4M3)``.

    Only the taken format arm compiles."""
    a_groups = tl.reshape(a_raw, (BLOCK_SIZE_M, BLOCK_SIZE_K // SCALE_GROUP_K, SCALE_GROUP_K))
    amax = tl.max(tl.abs(a_groups), axis=2)
    if FORMAT == "nvfp4":
        # E4M3 scale (amax/6 rounded to E4M3, NOT a power of two); values divide by the
        # DECODED scale before hitting the E2M1 grid — the standard NVFP4 two-step
        scales = (amax / 6.0).to(tl.float8e4nv)
        decoded = tl.maximum(scales.to(tl.float32), 1.1754944e-38)
        v = tl.reshape(a_groups / decoded[:, :, None], (BLOCK_SIZE_M, BLOCK_SIZE_K))
        values = _quant_e2m1_packed(v, BLOCK_SIZE_M, BLOCK_SIZE_K)
    elif FORMAT == "mxfp4":
        bits = (amax / 6.0).to(tl.int32, bitcast=True)
        # ceil_to_ue8m0: bump exponent by 1 when mantissa is non-zero.
        exp_ceil = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        exp_ceil = tl.minimum(tl.maximum(exp_ceil, 1), 254)
        exp_ceil = tl.where(amax == 0, 127, exp_ceil)
        scales = exp_ceil.to(tl.uint8)
        a_s_pow2 = (exp_ceil << 23).to(tl.float32, bitcast=True)
        v = tl.reshape(a_groups / a_s_pow2[:, :, None], (BLOCK_SIZE_M, BLOCK_SIZE_K))
        values = _quant_e2m1_packed(v, BLOCK_SIZE_M, BLOCK_SIZE_K)
    else:
        bits = (amax / 448.0).to(tl.int32, bitcast=True)
        # ceil_to_ue8m0: bump exponent by 1 when mantissa is non-zero.
        exp_ceil = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        exp_ceil = tl.minimum(tl.maximum(exp_ceil, 1), 254)
        scales = exp_ceil.to(tl.uint8)
        a_s_pow2 = (exp_ceil << 23).to(tl.float32, bitcast=True)
        values = tl.reshape(
            a_groups / tl.maximum(a_s_pow2[:, :, None], 1e-12),
            (BLOCK_SIZE_M, BLOCK_SIZE_K),
        ).to(tl.float8e4nv)
    return values, scales


def _quant_block_k_pruner(configs, named_args, **kwargs):
    """Keep configs whose BLOCK_K divides K (the quant grid is K // BLOCK_K programs per row;
    K is always a multiple of 32, so the BLOCK_K=32 configs guarantee a non-empty list). On the
    SWIZZLED path, additionally require BLOCK_K a multiple of ``4 * SCALE_GROUP_K`` so a whole
    SWIZZLE_32_4_4 col-block (4 scale groups) lands inside one K-tile. BLOCK_T is free on the dense
    grid (the per-element store handles any tile height) but pinned to 128 on the GROUPED grid,
    where one program == one 128-row expert-sorted tile (``build_tile_layout``'s pad granularity)."""
    args = {**named_args, **kwargs}
    k, g = args["K"], args["SCALE_GROUP_K"]
    swizzled, grouped = args.get("SWIZZLED", False), args.get("GROUPED", True)
    kept = [
        c
        for c in configs
        if k % c.kwargs["BLOCK_K"] == 0
        and (not swizzled or c.kwargs["BLOCK_K"] % (4 * g) == 0)
        and (not grouped or c.kwargs["BLOCK_T"] == 128)
    ]
    if grouped or not kept:
        return kept
    # The dense grid is cdiv(T, BLOCK_T) x K / BLOCK_K programs; keep the tiles that fill the SMs (or come closest).
    # A tile tall enough to leave most SMs idle can still win a 2-3us tune by noise: MXFP8 6144-wide T=64 crowned
    # BLOCK_T=64 BLOCK_K=256 (24 programs, 3.6us) over BLOCK_T=8 BLOCK_K=128 (384 programs, 2.3us).

    def programs(c):
        return triton.cdiv(args["T"], c.kwargs["BLOCK_T"]) * (k // c.kwargs["BLOCK_K"])

    target = min(sm_count(args["X"].device.index), max(programs(c) for c in kept))
    return [c for c in kept if programs(c) >= target]


@bayesian_autotune(
    [
        triton.Config({"BLOCK_K": bk, "BLOCK_T": bt}, num_warps=w)
        for bk in (32, 64, 128, 256)
        for bt in (8, 16, 32, 64, 128)
        for w in (2, 4, 8)
    ],
    # t_bucket (log2 of the token count) is in the key: at small T the tile is the only
    # parallelism lever while at prefill scale it isn't — same bucketing as the grouped
    # kernels (raw T would retune per unique token count). SWIZZLED keys the swizzled-scale
    # store separately (a disjoint config basin), GROUPED the grid — its 128-row expert tiles
    # pin BLOCK_T, so its crowns cannot be shared with the dense grid's. FORMAT keys the value
    # dtype/packing (E4M3 vs packed E2M1, and SCALE_GROUP_K 32 vs 16) — a dtype-blind key hands
    # packed MXFP4 the E4M3 config and mistunes it.
    ["K", "t_bucket", "SWIZZLED", "GROUPED", "FORMAT"],
    n_trials=100,
    prune_configs_by={"early_config_prune": _quant_block_k_pruner},
)
@triton.jit
def _mx_act_quant_kernel(
    X,
    PreQuantScale,
    Y,
    S,  # (T, K // SCALE_GROUP_K) row-major scales; None on the swizzled path
    SOut,  # flat SWIZZLE_32_4_4 scale buffer (1, n_tiles, cb, 2, 256); None on the plain path
    GatherIdx,  # (S,) int32 row -> source row of X (grouped: sorted position); None = the row itself
    ExpertStart,  # (NUM_EXPERTS_POW2 + 1,) int32 cumulative sorted-row starts; read iff GROUPED
    GlobalScale,  # fp32 NVFP4 second-level global, per tensor or per expert; None ⇒ single-level (arm folds out)
    # (T,) row -> expert map, for a per-expert global on the DENSE grid (the batched op's own expert_ids); None on
    # the grouped grid, whose tiles carry an expert
    GlobalIdx,
    ScaleRows,  # (T, SCALE_ROWS) dense row -> its rows of the swizzled scale tiles (-1 skips); None = the row itself
    stride_global,  # expert stride of GlobalScale (0 broadcasts a scalar)
    # index of GlobalScale's last entry — GlobalIdx is clamped to [0, last_global]: an EP sentinel row names an
    # off-rank expert (masked out of the GEMM, so any in-range global serves it)
    last_global,
    stride_x_t,
    stride_x_k,
    T,
    t_bucket,  # autotune key only (log2 token-count bucket); unused in body
    K: tl.constexpr,
    SCALE_GROUP_K: tl.constexpr,
    # dynamo's triton wrapper appends the tuner's config kwargs after the call kwargs
    # and requires signature order — the tuned axes stay LAST
    FORMAT: tl.constexpr = "mxfp8",
    SWIZZLED: tl.constexpr = False,
    GROUPED: tl.constexpr = True,  # grid: expert-sorted tiles (True) vs plain dense rows (False)
    NUM_EXPERTS_POW2: tl.constexpr = 1,  # always passed explicitly; see the dense launch
    # ScaleRows entries per row: top_k when a token's scales serve each of its routed rows
    SCALE_ROWS: tl.constexpr = 1,
    BLOCK_K: tl.constexpr = 32,
    BLOCK_T: tl.constexpr = 32,
    PDL: tl.constexpr = False,
):
    """One-pass activation quant, one launch per format (``mx_act_quant_inline`` does
    the math, so the offline and inline forms are bit-identical by construction): E4M3 +
    UE8M0 ("mxfp8"), packed E2M1 + UE8M0 ("mxfp4"), or packed E2M1 + E4M3 group-16
    ("nvfp4"). Group boundaries are identical across forms (SCALE_GROUP_K | BLOCK_K | K).
    Arbitrary input strides.

    Two independent axes. ``GROUPED`` picks the GRID: dense ``(cdiv(T, BLOCK_T), K // BLOCK_K)``
    over plain row tiles (the one-row-per-program form starved memory at 1.5-1.8 TB/s on the
    packed formats; the row tile coalesces), or ``(n_m_tiles, K // BLOCK_K)`` over the
    expert-sorted, 128-padded tile layout (``build_tile_layout``, so BLOCK_T is pinned there).
    A grouped program gathers its tile's source rows through ``GatherIdx`` (padding masked) and
    scatters the VALUES back to source row order — the GEMM still TMA-gathers them, and duplicate
    sorted->source writes store identical bytes — and its tile carries the expert a per-expert
    NVFP4 global is indexed by, which is why only the dense grid needs a row map for that.

    ``SWIZZLED`` picks the SCALE STORE: straight into the SWIZZLE_32_4_4 layout the grouped GEMM
    reads affine (the inverse of ``load_swizzled_scale``), so no post-quant gather/swizzle pass,
    or row-major ``S``. Padding-row scales are quantized zeros (harmless: the GEMM masks those
    rows' values to 0)."""
    if PDL:
        gdc_wait()
    kb = tl.program_id(1)
    if SWIZZLED:
        pid_m = tl.program_id(0)
        # scale output-row position (== source row on the dense path); the swizzled block index is
        # so // 128, valid for ANY BLOCK_T (no 128-row pin) so the dense grid autotunes BLOCK_T.
        so = pid_m * BLOCK_T + tl.arange(0, BLOCK_T)
    if GROUPED:
        exp_start, freqs, tile_start_excl, total_m_tiles, e_offs = build_tile_layout(
            ExpertStart, NUM_EXPERTS_POW2, BLOCK_T
        )
        expert_id, sorted_idx, row_mask = resolve_tile_inline(
            tl.program_id(0), exp_start, freqs, tile_start_excl, e_offs, BLOCK_T
        )
        if GatherIdx is not None:
            in_row = tl.load(GatherIdx + sorted_idx, mask=row_mask, other=0).to(tl.int64)
        else:
            in_row = sorted_idx.to(tl.int64)
        out_row = in_row
    else:
        expert_id = 0
        rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
        row_mask = rows < T
        out_row = rows.to(tl.int64)
        if GatherIdx is not None:
            in_row = tl.load(GatherIdx + rows, mask=row_mask, other=0).to(tl.int64)
        else:
            in_row = out_row
    offs = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    x = tl.load(
        X + in_row[:, None] * stride_x_t + offs[None, :] * stride_x_k,
        mask=row_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    if PreQuantScale is not None:
        # the smoothed input is rounded to the activation dtype before quantization, as the checkpoints' reference does
        x = (x * tl.load(PreQuantScale + offs)[None, :]).to(X.dtype.element_ty).to(tl.float32)
    if GlobalScale is not None:
        # NVFP4 two-level: normalize by the calibrated global before the block quant — block
        # scales are then amax/6 of x/g (the canonical two-step); the GEMM folds g back onto the
        # accumulator (g_a·g_b). A per-expert global is indexed by the tile's OWN expert, which
        # the grouped grid resolved for free — the rows of a tile belong to one expert; the dense
        # grid has no such layout and takes the caller's row map. None folds the arm out.
        if GlobalIdx is not None:
            e = tl.minimum(tl.maximum(tl.load(GlobalIdx + out_row, mask=row_mask, other=0), 0), last_global)
            x = x / tl.load(GlobalScale + e * stride_global).to(tl.float32)[:, None]
        else:
            x = x / tl.load(GlobalScale + expert_id * stride_global).to(tl.float32)
    y, s = mx_act_quant_inline(x, BLOCK_T, BLOCK_K, SCALE_GROUP_K, FORMAT)
    width: tl.constexpr = BLOCK_K // 2 if FORMAT != "mxfp8" else BLOCK_K
    y_row: tl.constexpr = K // (BLOCK_K // width)  # per-row element count of Y
    yo = kb * width + tl.arange(0, width)
    # values -> out_row: the source row on the grouped grid, the row itself on the dense one
    if PDL:
        gdc_launch_dependents()
    tl.store(Y + out_row[:, None] * y_row + yo[None, :], y, mask=row_mask[:, None])
    if SWIZZLED and ScaleRows is not None:
        for j in tl.static_range(SCALE_ROWS):
            dest = tl.load(ScaleRows + out_row * SCALE_ROWS + j, mask=row_mask, other=-1)
            store_mx_act_scales(
                S, SOut, dest, s, row_mask & (dest >= 0), kb, T, K, SCALE_GROUP_K, BLOCK_K, True, "rows"
            )
    elif SWIZZLED:
        store_mx_act_scales(
            S,
            SOut,
            so,
            s,
            row_mask,
            kb,
            T,
            K,
            SCALE_GROUP_K,
            BLOCK_K,
            True,
            "none" if GROUPED else "blocks",
        )
    else:
        store_mx_act_scales(S, SOut, out_row, s, row_mask, kb, T, K, SCALE_GROUP_K, BLOCK_K, False, "rows")


def mx_act_quant_grouped(
    x: torch.Tensor,
    activation_format: str,
    scale_group: int,
    scale_dtype: torch.dtype,
    gather_idx: torch.Tensor | None,
    expert_start: torch.Tensor,
    global_scale: torch.Tensor | None = None,
    swizzled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Offline MX act-quant on the GROUPED grid of ``_mx_act_quant_kernel``: one program per
    expert-sorted tile, so each tile knows its own expert and a per-expert NVFP4 global needs no
    per-row index. Returns ``(values, scales, num_m_tiles)`` — the values in source order (E4M3,
    or packed E2M1 uint8 for the fp4 formats) and the scales either as the ``(1, num_m_tiles, cb,
    2, 256)`` SWIZZLE_32_4_4 tensor the GEMM reads through a descriptor (``swizzled``) or
    row-major ``(T, K // scale_group)`` for the affine arm. Only the ``expert_start[-1]``
    scheduled rows are laid out; expert padding is per 128 (the ``BLOCK_T`` pin).

    ``n_m_tiles`` is a STATIC host-side upper bound (``S//128 + E``) on the padded tile count —
    never ``.item()`` (a CPU-GPU sync / cudagraph break). The buffer/grid over-allocate to it; the
    kernel writes only the real tiles (``build_tile_layout`` in-kernel), extra tile-programs mask
    out, and the GEMM reads only ``pid_m < total_m_tiles``. ``sum(ceil(freq/128)) <= S//128 + E``."""
    T, K = x.shape
    E = expert_start.numel() - 1
    S = gather_idx.numel() if gather_idx is not None else T
    n_m_tiles = S // 128 + E
    packed = activation_format != "mxfp8"
    y = torch.empty(T, K // 2 if packed else K, device=x.device, dtype=torch.uint8 if packed else FP8_DTYPE)
    scales = _empty_act_scales(T, K // scale_group, swizzled, scale_dtype, x.device, n_m_tiles)
    with device_context(x.device):
        compile_time_only_triton_wrap(_mx_act_quant_kernel)[lambda META: (n_m_tiles, K // META["BLOCK_K"])](
            x,
            None,  # PreQuantScale
            y,
            None if swizzled else scales,  # S: row-major scales, affine arm only
            scales if swizzled else None,  # SOut: SWIZZLE_32_4_4 buffer, swizzled arm only
            gather_idx,  # None = no gather (the is-not-None guard folds the load out)
            expert_start,
            global_scale,  # fp32 NVFP4 two-level global; None ⇒ single-level (arm folds out)
            None,  # GlobalIdx: the grouped tiles carry their own expert
            None,  # ScaleRows
            global_scale_stride(global_scale),
            0,  # last_global: unread without a row map
            x.stride(0),
            x.stride(1),
            T,
            T.bit_length(),
            K=K,
            SCALE_GROUP_K=scale_group,
            FORMAT=activation_format,
            SWIZZLED=swizzled,
            GROUPED=True,
            NUM_EXPERTS_POW2=E,
            **pdl_launch_kwargs(),
        )
    return y, scales, n_m_tiles


ROUTED_ROW_MAP_BLOCK = 32


@triton.jit
def _routed_row_map_kernel(
    ExpertStart,
    RowExpert,
    ScaleRows,
    ScatterIdx,
    S,
    NUM_EXPERTS_POW2: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """For each routed row (expert-sorted): its expert and its row in the grouped GEMM's padded
    128-row expert tiles (-1 past every expert, an EP sentinel). The tile row is stored at the
    routed row, or at its ``ScatterIdx`` slot (``t * top_k + j``), so token ``t``'s ``top_k`` entries
    name its routed rows' tiles."""
    if PDL:
        gdc_wait()
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < S
    exp_start, freqs, tile_start_excl, _, e_offs = build_tile_layout(ExpertStart, NUM_EXPERTS_POW2, 128)
    expert_id = tl.sum((rows[:, None] >= (exp_start + freqs)[None, :]).to(tl.int32), 1)
    if PDL:
        gdc_launch_dependents()
    if RowExpert is not None:
        tl.store(RowExpert + rows, expert_id, mask=mask)
    if ScaleRows is not None:
        in_expert = e_offs[None, :] == expert_id[:, None]
        tile_row = tl.sum(tl.where(in_expert, (tile_start_excl * 128 - exp_start)[None, :], 0), 1) + rows
        tile_row = tl.where(expert_id < NUM_EXPERTS_POW2, tile_row, -1)
        dest = tl.load(ScatterIdx + rows, mask=mask, other=0) if ScatterIdx is not None else rows
        tl.store(ScaleRows + dest, tile_row, mask=mask)


def mx_act_quant_routed_rows(
    x: torch.Tensor,
    activation_format: str,
    scale_group: int,
    scale_dtype: torch.dtype,
    gather_idx: torch.Tensor,
    expert_start: torch.Tensor,
    global_scale: torch.Tensor | None = None,
    swizzled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """The routed rows ``x[gather_idx]`` quantized in expert-sorted order, each against its own
    expert's global — what a per-expert NVFP4 global needs, since a token routed to several experts
    quantizes differently for each. One dense pass, with each row's expert and tile row resolved
    once up front; the scales land in the layout the grouped GEMM reads (SWIZZLE_32_4_4 tiles, or
    row-major ``(S, K // scale_group)``), and the GEMM reads the rows without a gather. Returns
    ``(values, scales, num_m_tiles)`` like ``mx_act_quant_grouped``."""
    K = x.shape[1]
    E = expert_start.numel() - 1
    S = gather_idx.numel()
    n_m_tiles = S // 128 + E
    packed = activation_format != "mxfp8"
    y = torch.empty(S, K // 2 if packed else K, device=x.device, dtype=torch.uint8 if packed else FP8_DTYPE)
    # the quant stores swizzled when each row's scales fill whole 4-column blocks; otherwise
    # row-major, for the swizzle pass to pad
    store_swizzled = swizzled and K % (4 * scale_group) == 0
    scales = _empty_act_scales(S, K // scale_group, store_swizzled, scale_dtype, x.device, n_m_tiles)
    per_expert = is_per_expert_global(global_scale)
    row_expert = torch.empty(S, device=x.device, dtype=torch.int32)
    scale_rows = torch.empty(S, device=x.device, dtype=torch.int32) if store_swizzled else None
    with device_context(x.device):
        compile_time_only_triton_wrap(_routed_row_map_kernel)[(triton.cdiv(S, ROUTED_ROW_MAP_BLOCK),)](
            expert_start,
            row_expert,
            scale_rows,
            None,
            S,
            NUM_EXPERTS_POW2=E,
            BLOCK=ROUTED_ROW_MAP_BLOCK,
            **pdl_launch_kwargs(),
        )
        compile_time_only_triton_wrap(_mx_act_quant_kernel)[
            lambda META: (triton.cdiv(S, META["BLOCK_T"]), K // META["BLOCK_K"])
        ](
            x,
            None,  # PreQuantScale
            y,
            None if store_swizzled else scales,
            scales if store_swizzled else None,
            gather_idx,
            expert_start,
            global_scale,
            row_expert if per_expert else None,
            scale_rows,
            global_scale_stride(global_scale),
            (global_scale.numel() - 1) if per_expert else 0,
            x.stride(0),
            x.stride(1),
            S,
            S.bit_length(),
            K=K,
            SCALE_GROUP_K=scale_group,
            FORMAT=activation_format,
            SWIZZLED=store_swizzled,
            GROUPED=False,
            NUM_EXPERTS_POW2=E,
            **pdl_launch_kwargs(),
        )
    if swizzled and not store_swizzled:
        scales, n_m_tiles = swizzle_grouped_mx_scales(scales, expert_start, None)
    return y, scales, n_m_tiles


# opaque, so torch.compile never reads the PDL inline asm, which its kernel analysis cannot parse
@compile_time_only_triton_op(add_op_namespace_prefix("mx_act_quant_routed_scales"), mutates_args=(), opaque=True)
def mx_act_quant_routed_scales(
    x: torch.Tensor,
    activation_format: str,
    scale_group: int,
    scale_dtype: torch.dtype,
    scatter_idx: torch.Tensor,
    expert_start: torch.Tensor,
    global_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each token of ``x`` quantized once against a shared global, its values in token order for
    the grouped GEMM to gather and its scales stored straight into every one of its routed rows'
    SWIZZLE_32_4_4 expert tiles — the scale gather+swizzle folded into the quant. ``scatter_idx``
    as ``compute_grouped_scheduling`` returns it. Returns ``(values, scales)``."""
    T, K = x.shape
    E = expert_start.numel() - 1
    S = scatter_idx.numel()
    top_k = S // T
    n_m_tiles = S // 128 + E
    packed = activation_format != "mxfp8"
    y = torch.empty(T, K // 2 if packed else K, device=x.device, dtype=torch.uint8 if packed else FP8_DTYPE)
    scales = _empty_act_scales(T, K // scale_group, True, scale_dtype, x.device, n_m_tiles)
    scale_rows = torch.empty(S, device=x.device, dtype=torch.int32)  # (T, top_k)
    with device_context(x.device):
        compile_time_only_triton_wrap(_routed_row_map_kernel)[(triton.cdiv(S, ROUTED_ROW_MAP_BLOCK),)](
            expert_start,
            None,
            scale_rows,
            scatter_idx,
            S,
            NUM_EXPERTS_POW2=E,
            BLOCK=ROUTED_ROW_MAP_BLOCK,
            **pdl_launch_kwargs(),
        )
        compile_time_only_triton_wrap(_mx_act_quant_kernel)[
            lambda META: (triton.cdiv(T, META["BLOCK_T"]), K // META["BLOCK_K"])
        ](
            x,
            None,  # PreQuantScale
            y,
            None,
            scales,
            None,  # GatherIdx: one row per token
            None,  # ExpertStart
            global_scale,
            None,  # GlobalIdx: a per-tensor global
            scale_rows,
            global_scale_stride(global_scale),
            0,
            x.stride(0),
            x.stride(1),
            T,
            T.bit_length(),
            K=K,
            SCALE_GROUP_K=scale_group,
            FORMAT=activation_format,
            SWIZZLED=True,
            GROUPED=False,
            NUM_EXPERTS_POW2=1,
            SCALE_ROWS=top_k,
            **pdl_launch_kwargs(),
        )
    return (y.view(torch.int8) if packed else y), scales


@triton.jit
def _swizzle_grouped_scales_kernel(
    SRC,  # (rows, cols) row-major pre-quantized group scales (uint8 / e8m0 / e4m3, 1 byte)
    DST,  # flat SWIZZLE_32_4_4 output buffer (1, n_tiles, NCB, 2, 256)
    GatherIdx,  # (S,) int sorted position -> source row of SRC; read only when not None
    ExpertStart,  # (NUM_EXPERTS_POW2 + 1,) cumulative sorted-row starts, S sentinel
    COLS,
    NCB,  # number of 4-wide column blocks (cols // 4)
    stride_src_m,
    NUM_EXPERTS_POW2: tl.constexpr,
):
    """Gather + expert-sorted 128-pad + swizzle a PRE-QUANTIZED grouped scale into the
    SWIZZLE_32_4_4 layout, in one launch — the padded tile layout is derived in-kernel from
    ``ExpertStart`` (``build_tile_layout``), so no torch index build. One 128x4 block per
    (M-tile, col-block): inverse of ``load_swizzled_scale``. Padding rows write quantized-zero
    scales (the GEMM masks those rows)."""
    exp_start, freqs, tile_start_excl, total_m_tiles, e_offs = build_tile_layout(ExpertStart, NUM_EXPERTS_POW2, 128)
    pid_m = tl.program_id(0)
    cb = tl.program_id(1)
    _, sorted_idx, row_mask = resolve_tile_inline(pid_m, exp_start, freqs, tile_start_excl, e_offs, 128)
    if GatherIdx is not None:
        src = tl.load(GatherIdx + sorted_idx, mask=row_mask, other=0)
    else:
        src = sorted_idx
    cj = cb * 4 + tl.arange(0, 4)
    s = tl.load(
        SRC + src[:, None] * stride_src_m + cj[None, :],
        mask=row_mask[:, None] & (cj[None, :] < COLS),
        other=0,
    )
    swizzle_store_block(DST, s, pid_m, cb, NCB)


def swizzle_grouped_mx_scales(
    scale: torch.Tensor,
    expert_start: torch.Tensor,
    gather_idx: torch.Tensor | None = None,
    pad_bm: int = 128,
) -> tuple[torch.Tensor, int]:
    """Fused gather + expert-sorted 128-pad + swizzle of a pre-quantized grouped scale (a
    down projection's externally supplied ``As``), one triton launch — the layout comes from
    ``expert_start`` in-kernel (no torch index build). Returns ``(swizzled_scale, num_m_tiles)``
    as the ``(1, num_m_tiles, cols // 4, 2, 256)`` tensor; the caller builds the GEMM's scale
    descriptor from it. ``gather_idx`` None = activations already expert-sorted.

    ``n_m_tiles`` is a STATIC host-side upper bound (``S//pad_bm + E``) — never ``.item()`` (a
    CPU-GPU sync / cudagraph break); the buffer/grid over-allocate and the extra tile-programs
    mask out (``sum(ceil(freq/pad_bm)) <= S//pad_bm + E``)."""
    E = expert_start.numel() - 1
    S = gather_idx.numel() if gather_idx is not None else scale.shape[0]
    n_m_tiles = S // pad_bm + E
    cols = scale.shape[1]
    cb = triton.cdiv(cols, 4)
    src = scale.view(torch.uint8)  # byte-level; the binder rejects e8m0/e4m3
    out = torch.empty(1, n_m_tiles, cb, 2, 256, device=scale.device, dtype=torch.uint8)
    with device_context(scale.device):
        compile_time_only_triton_wrap(_swizzle_grouped_scales_kernel)[(n_m_tiles, cb)](
            src,
            out,  # flat SWIZZLE_32_4_4 buffer (pointer store; no descriptor)
            gather_idx,  # None = no gather (the is-not-None guard folds the load out)
            expert_start,
            cols,
            cb,
            src.stride(0),
            NUM_EXPERTS_POW2=E,
        )
    return out.view(scale.dtype), n_m_tiles


def mxfp8_act_quant(
    x: torch.Tensor, swizzled: bool = False, row_multiple: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``(T, K)`` activations to MX once (E4M3 values + UE8M0 group-32 uint8 scales)
    instead of inline per weight-tile — the fused gate_up re-ran the inline quant per N-tile
    (16x redundant amax/convert ALU + 2x act bytes), which held it at ~380 TFLOPS while the
    pre-quantized down kernel ran at ~1080. One pass costs ~50µs at 8k tokens. Bit-exact with
    the inline form (same group boundaries). ``swizzled=True`` emits the scale directly in
    SWIZZLE_32_4_4 for the tcgen05 fast path (same dense grid, per-element store)."""
    return _launch_act_quant(x, "mxfp8", MX_SCALE_GROUP_K, torch.uint8, swizzled, row_multiple=row_multiple)


def mxfp4_act_quant(
    x: torch.Tensor, swizzled: bool = False, row_multiple: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``(T, K)`` activations to MXFP4 in one kernel pass: packed-E2M1 values
    (``(T, K//2)`` int8, two codes per byte, first value in the low nibble) + UE8M0
    group-32 uint8 scales (``(T, K//32)``, amax/6 ceil'd to a power of two). Bit-identical
    to the fused epilogues' inline form (shared ``mx_act_quant_inline`` arm). Feeds the
    W4A4 arm of the MX matmul ops; quantizing activations to fp4 at runtime is an
    accuracy call the caller owns — the ops never do it implicitly. ``swizzled=True`` emits the
    scale directly in SWIZZLE_32_4_4 for the tcgen05 fast path."""
    return _launch_act_quant(x, "mxfp4", MX_SCALE_GROUP_K, torch.uint8, swizzled, row_multiple=row_multiple)


def _launch_act_quant(
    x,
    activation_format,
    scale_group,
    scale_dtype,
    swizzled=False,
    global_scale=None,
    expert_index=None,
    gather_idx=None,
    pre_quant_scale=None,
    row_multiple=1,
):
    """One-pass activation quant for every format (``mxfp8`` = E4M3 values, else packed E2M1) and
    both scale layouts. ``swizzled=True`` writes the scale straight into the SWIZZLE_32_4_4 buffer
    ``(1, cdiv(T, 128), cb, 2, 256)`` (per-element ptr store, dense autotuned ``BLOCK_T`` — same grid
    as the affine path, just the store address flips); ``swizzled=False`` writes row-major
    ``(T, K // scale_group)``. ``global_scale`` (NVFP4 two-level, ``(1,)`` fp32) normalizes the
    values before the block quant. ``gather_idx`` quantizes ``x[gather_idx]``, one output row per
    entry, without materializing it — what per-expert globals need for routed rows of one token.
    ``row_multiple`` backs the value rows with storage rounded up to that many rows, as
    ``fp8_act_quant_tensor_wide``. Returns ``(values, scales)``."""
    K = x.shape[1]
    T = gather_idx.numel() if gather_idx is not None else x.shape[0]
    packed = activation_format != "mxfp8"
    per_expert = is_per_expert_global(global_scale)
    if packed:
        assert K % (2 * scale_group) == 0, f"K (={K}) must be a multiple of {2 * scale_group} to pack E2M1 pairs"
    values = row_padded_empty(T, K // 2 if packed else K, row_multiple, torch.uint8 if packed else FP8_DTYPE, x.device)
    scales = _empty_act_scales(T, K // scale_group, swizzled, scale_dtype, x.device)
    with device_context(x.device):
        compile_time_only_triton_wrap(_mx_act_quant_kernel)[
            lambda META: (triton.cdiv(T, META["BLOCK_T"]), K // META["BLOCK_K"])
        ](
            x,
            pre_quant_scale,  # PreQuantScale
            values,
            None if swizzled else scales,  # S: row-major scales, plain arm only
            scales if swizzled else None,  # SOut: SWIZZLE_32_4_4 buffer, swizzled arm only
            gather_idx,  # None = output row s reads source row s
            None,  # ExpertStart: no expert-sorted tiles on the dense grid
            global_scale,  # fp32 NVFP4 two-level global; None ⇒ single-level (arm folds out)
            expert_index if per_expert else None,  # row -> expert map, read iff the globals are per expert
            None,  # ScaleRows
            global_scale_stride(global_scale),
            (global_scale.numel() - 1) if per_expert else 0,
            x.stride(0),
            x.stride(1),
            T,
            T.bit_length(),
            K=K,
            SCALE_GROUP_K=scale_group,
            FORMAT=activation_format,
            SWIZZLED=swizzled,
            GROUPED=False,
            # explicit even though the dense grid never reads it: inductor's wrap_triton path
            # drops constexprs left to their default, and the arity mismatch that produces kills
            # the whole torch.compile launch ("launcher() missing 1 required positional argument")
            NUM_EXPERTS_POW2=1,
            **pdl_launch_kwargs(),
        )
    return (values.view(torch.int8) if packed else values), scales
