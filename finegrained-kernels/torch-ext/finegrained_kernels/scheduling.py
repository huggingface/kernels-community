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

import torch
import triton
import triton.language as tl

from ._ops import add_op_namespace_prefix
from .compat import compile_time_only_triton_op, compile_time_only_triton_wrap, device_context, is_sm10x


@triton.jit
def build_tile_layout(ExpertStart, NUM_EXPERTS: tl.constexpr, BLOCK_SIZE_M: tl.constexpr):
    """Load ``expert_start`` once and derive the per-BM tile layout vectors (kept in
    registers for the whole persistent loop): per-expert first sorted row, token count,
    exclusive tile-start cumsum, and the total M-tile count. ``ExpertStart`` is
    ``(NUM_EXPERTS + 1,)``, its last entry the local routed-row count (``S`` without EP sentinels)."""
    e_offs = tl.arange(0, NUM_EXPERTS)
    exp_start = tl.load(ExpertStart + e_offs)
    exp_end = tl.load(ExpertStart + e_offs + 1)
    freqs = exp_end - exp_start
    tiles_per_e = (freqs + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M
    tile_start_excl = tl.cumsum(tiles_per_e, 0) - tiles_per_e  # first tile index of expert e
    total_m_tiles = tl.sum(tiles_per_e, 0)
    return exp_start, freqs, tile_start_excl, total_m_tiles, e_offs


@triton.jit
def resolve_tile_inline(pid_m, exp_start, freqs, tile_start_excl, e_offs, BLOCK_SIZE_M: tl.constexpr):
    """Map an M-tile id to its owning expert + the tile's sorted row range, from the
    register-resident layout (no global loads). Returns ``(expert_id, sorted_indices,
    row_mask)``."""
    # Bucketize via the exclusive tile cumsum: #experts whose tile-start <= pid_m, minus 1.
    expert_id = tl.sum((tile_start_excl <= pid_m).to(tl.int32), 0) - 1
    sel = e_offs == expert_id  # scalar-index the E-vectors via mask-sum (no dynamic index)
    e_start = tl.sum(tl.where(sel, exp_start, 0), 0)
    e_tile_start = tl.sum(tl.where(sel, tile_start_excl, 0), 0)
    freq = tl.sum(tl.where(sel, freqs, 0), 0)
    within = pid_m - e_tile_start
    m_start = e_start + within * BLOCK_SIZE_M
    offs = tl.arange(0, BLOCK_SIZE_M)
    row_mask = offs < freq - within * BLOCK_SIZE_M
    sorted_indices = tl.max_contiguous(m_start + offs, BLOCK_SIZE_M)
    return expert_id, sorted_indices, row_mask


# Scatter tiles and the per-slot atomic fallback favor many small programs. Aggregated
# counting uses larger tiles to reduce global atomic traffic further.
_ROUTING_BLOCK_SIZE = 256
_AGGREGATE_COUNT_BLOCK_SIZE = 1024


@triton.jit
def is_off_rank(expert_id, num_experts):
    """An EP sentinel: any id outside ``[0, num_experts)`` routes to another rank's expert."""
    return (expert_id < 0) | (expert_id >= num_experts)


def off_rank(expert_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """``is_off_rank`` on the host."""
    return (expert_ids < 0) | (expert_ids >= num_experts)


@triton.jit
def _exclusive_offsets_kernel(ExpertFreq, ExpertStart, Counters, NUM_EXPERTS: tl.constexpr):
    """Exclusive cumsum of per-expert token counts → ``expert_start`` (leading 0, trailing the
    local count), and zero the scatter counters, the EP-sentinel bucket's included — one launch.
    ``Counters`` None (no scatter follows) skips them."""
    offs = tl.arange(0, NUM_EXPERTS)
    incl = tl.cumsum(tl.load(ExpertFreq + offs), 0)
    tl.store(ExpertStart, 0)
    tl.store(ExpertStart + 1 + offs, incl)
    if Counters is not None:
        tl.store(Counters + offs, tl.zeros([NUM_EXPERTS], tl.int32))
        tl.store(Counters + NUM_EXPERTS, 0)


@triton.jit
def _scatter_kernel(
    ExpertIds,
    Perm,
    PermToken,
    ExpertStart,
    Counters,
    S,
    NUM_TOP_K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    AGGREGATE: tl.constexpr = False,
):
    """Counting-sort scatter: reserve per-expert slots, aggregating reservations within a
    block for large routes. O(S), replaces an O(S·logS) argsort. Within-expert
    order is arbitrary — the per-token reduce is order-invariant. Slots whose
    expert is non-local (an ``is_off_rank`` EP sentinel) fill the tail past
    ``expert_start[E]``, one atomic per block, so every entry of both maps is a real slot / token
    and a consumer that runs over all ``S`` rows reads in bounds; the tiles never reach them."""
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_range = offs < S
    expert_id = tl.load(ExpertIds + offs, mask=in_range, other=NUM_EXPERTS)
    sentinel = in_range & is_off_rank(expert_id, NUM_EXPERTS)
    valid = in_range & ~sentinel
    if AGGREGATE:
        # Contiguous local expert runs reserve one range each, including the off-rank tail.
        expert_id = tl.where(valid, expert_id, NUM_EXPERTS)
        packed = tl.sort((expert_id.to(tl.uint64) << 32) | offs.to(tl.uint64), descending=False)
        expert_id, offs = (packed >> 32).to(tl.int32), packed.to(tl.uint32)
        # ids span 0..NUM_EXPERTS (the off-rank bucket): 2 * NUM_EXPERTS is the smallest power-of-2 bin count
        counts = tl.histogram(expert_id, 2 * NUM_EXPERTS, mask=offs < S)
        bins = tl.arange(0, 2 * NUM_EXPERTS)
        base = tl.atomic_add(Counters + bins, counts, mask=(bins <= NUM_EXPERTS) & (counts > 0), sem="relaxed")
        base += tl.load(ExpertStart + bins, mask=bins <= NUM_EXPERTS, other=0)
        base -= tl.cumsum(counts, 0) - counts
        dest = tl.gather(base, expert_id, axis=0) + tl.arange(0, BLOCK_SIZE)
        stored = offs < S
    else:
        local = tl.load(ExpertStart + expert_id, mask=valid, other=0) + tl.atomic_add(
            Counters + expert_id, 1, mask=valid, sem="relaxed"
        )
        dest = local
        n_sentinel = tl.sum(sentinel.to(tl.int32), 0)
        if n_sentinel > 0:  # without EP no block takes this branch
            rank = tl.cumsum(sentinel.to(tl.int32), 0) - sentinel.to(tl.int32)
            tail = tl.load(ExpertStart + NUM_EXPERTS) + tl.atomic_add(Counters + NUM_EXPERTS, n_sentinel, sem="relaxed")
            dest = tl.where(valid, local, tail + rank)
        stored = valid | sentinel
    tl.store(Perm + dest, offs, mask=stored)
    tl.store(PermToken + dest, offs // NUM_TOP_K, mask=stored)


@triton.jit
def _route_one_block_kernel(
    ExpertIds,
    Perm,
    PermToken,
    ExpertStart,
    S,
    NUM_TOP_K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The whole decode-sized routing in one program: count, exclusive offsets and the expert sort that
    ``_count_kernel`` + ``_exclusive_offsets_kernel`` + ``_scatter_kernel`` (and the counters' memset) build
    over four launches. One ``tl.sort`` on ``(expert << 32) | position`` orders the slots by expert; EP
    sentinels take key ``NUM_EXPERTS`` and so fill the tail past ``expert_start[E]``, as the scatter places
    them, and the padding sorts after them."""
    offs = tl.arange(0, BLOCK_SIZE)
    in_range = offs < S
    expert_id = tl.load(ExpertIds + offs, mask=in_range, other=0).to(tl.int32)  # top-k's int64 ids, read in place
    key = tl.where(in_range, tl.where(is_off_rank(expert_id, NUM_EXPERTS), NUM_EXPERTS, expert_id), NUM_EXPERTS + 1)
    counts = tl.histogram(key, NUM_EXPERTS, mask=key < NUM_EXPERTS)
    tl.store(ExpertStart, 0)
    tl.store(ExpertStart + 1 + tl.arange(0, NUM_EXPERTS), tl.cumsum(counts, 0))
    src = tl.sort((key.to(tl.uint64) << 32) | offs.to(tl.uint64)).to(tl.int32)  # the low word: the source row
    tl.store(Perm + offs, src, mask=in_range)
    tl.store(PermToken + offs, src // NUM_TOP_K, mask=in_range)


@triton.jit
def _count_kernel(
    ExpertIds,
    ExpertFreq,
    S,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    AGGREGATE: tl.constexpr = False,
):
    """Per-expert counts, aggregated locally before global atomics on large routes.
    Fixed ``(NUM_EXPERTS,)`` output stays graph friendly; ``ExpertFreq`` is pre-zeroed."""
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < S
    expert_id = tl.load(ExpertIds + offs, mask=mask, other=NUM_EXPERTS)
    valid = mask & ~is_off_rank(expert_id, NUM_EXPERTS)
    if AGGREGATE:
        counts = tl.histogram(expert_id, NUM_EXPERTS, mask=valid)
        tl.atomic_add(ExpertFreq + tl.arange(0, NUM_EXPERTS), counts, mask=counts > 0, sem="relaxed")
    else:
        tl.atomic_add(ExpertFreq + expert_id, 1, mask=valid, sem="relaxed")


def compute_grouped_scheduling(
    expert_ids: torch.Tensor, num_experts: int, num_top_k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """On-device routing: count, exclusive offsets and counting-sort scatter build an
    expert-sorted index without copying the activations (replaces host ``argsort``).
    Run it once per layer and pass the results to every grouped GEMM of that layer. Returns
    ``(expert_start, gather_idx, scatter_idx)``:

    - ``expert_start`` — ``(E+1,)`` cumulative sorted-row starts, the last the local routed-row count;
      the tiling schedule the kernels build their register-resident tile layout from. Under EP the
      sentinel routes follow it in both maps, so every one of their ``S`` entries is defined.
    - ``gather_idx`` — each sorted position's source row of hidden (``perm // num_top_k``,
      many-to-one for top_k > 1: the gather that reads hidden without replication). Pass as the
      GEMM's input map (``None`` = ``A`` already expert-sorted, e.g. the down projection).
    - ``scatter_idx`` — each sorted position's token-major routed destination row ``(t*K + j)``,
      the ``perm = torch.sort(expert_ids)`` indices (kernels un-permute by SCATTERING at store
      time, never materializing ``inv_perm``). Pass as the output map (``None`` = leave the output
      expert-sorted, e.g. the gate_up projection's intermediate).

    E must be a power of 2 (the scheduling kernels hold the per-expert vectors in one
    ``tl.arange`` block)."""
    # the scheduling kernels hold the (E,) frequency/offset vectors in one tl.arange
    # block, which requires a power of 2 — fail here with a clear message instead of a
    # Triton compile error from an internal kernel
    assert num_experts & (num_experts - 1) == 0, f"num_experts ({num_experts}) must be a power of 2"
    gather_idx, scatter_idx, expert_start = _compute_grouped_scheduling(expert_ids, num_experts, num_top_k)
    return expert_start, gather_idx, scatter_idx


def routed_expert_start(expert_ids: torch.Tensor, num_experts: int) -> torch.Tensor | None:
    """``expert_start`` of an unsorted (batched) routing: its consumers only need which experts
    have routed rows, to skip per-expert work on the rest, so only the count and offset launches
    run (no sort). ``None`` (every expert) when the expert count is not a power of 2, which the
    scheduling kernels cannot hold."""
    if num_experts & (num_experts - 1):
        return None
    return _compute_expert_start(expert_ids, num_experts)


# Routes up to this many slots are sorted by one program (``_route_one_block_kernel``).
_ONE_BLOCK_ROUTING_MAX_ROWS = 1024


def _aggregate_routing(num_routed_tokens: int, num_experts: int) -> bool:
    """Aggregate per block before the global atomics on large routes; the expert cap bounds the scatter's
    per-program histogram (``2 * num_experts`` bins) at 1024."""
    return num_routed_tokens >= 4096 and num_experts <= 2 * _ROUTING_BLOCK_SIZE


def _launch_expert_start(
    expert_ids: torch.Tensor, num_experts: int, counters: torch.Tensor | None = None
) -> torch.Tensor:
    """The count + exclusive-offset launches → ``expert_start``; ``counters`` (the scatter's
    per-expert cursors, when a sort follows) is zeroed in the same launch."""
    device = expert_ids.device
    num_routed_tokens = expert_ids.numel()  # S = num_tokens * num_top_k
    expert_freq = torch.zeros(num_experts, dtype=torch.int32, device=device)
    expert_start = torch.empty(num_experts + 1, dtype=torch.int32, device=device)
    # Bound local histogram storage; small routes and larger expert sets keep per-slot atomics.
    aggregate = _aggregate_routing(num_routed_tokens, num_experts)
    count_block = _AGGREGATE_COUNT_BLOCK_SIZE if aggregate else _ROUTING_BLOCK_SIZE
    with device_context(device):
        compile_time_only_triton_wrap(_count_kernel)[(triton.cdiv(num_routed_tokens, count_block),)](
            expert_ids,
            expert_freq,
            num_routed_tokens,
            NUM_EXPERTS=num_experts,
            BLOCK_SIZE=count_block,
            AGGREGATE=aggregate,
        )
        compile_time_only_triton_wrap(_exclusive_offsets_kernel)[(1,)](
            expert_freq,
            expert_start,
            counters,
            NUM_EXPERTS=num_experts,
        )
    return expert_start


@compile_time_only_triton_op(add_op_namespace_prefix("compute_expert_start"), mutates_args=(), opaque=True)
def _compute_expert_start(expert_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    return _launch_expert_start(expert_ids.int().contiguous(), num_experts)


@compile_time_only_triton_op(add_op_namespace_prefix("compute_grouped_scheduling"), mutates_args=(), opaque=True)
def _compute_grouped_scheduling(
    expert_ids: torch.Tensor, num_experts: int, num_top_k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = expert_ids.device
    num_routed_tokens = expert_ids.numel()  # S = num_tokens * num_top_k
    # routing kernels index expert_ids with unit stride
    if num_routed_tokens <= _ONE_BLOCK_ROUTING_MAX_ROWS:
        # the one-block kernel casts in registers: no int32 copy launch (Qwen3-30B-A3B T=64 on B200: 2.1 us)
        expert_ids = expert_ids.contiguous()
        # decode: one launch instead of a memset and three (Qwen3-30B-A3B T=1 on B200: 5.5 -> ~1.5 us of routing)
        expert_start = torch.empty(num_experts + 1, dtype=torch.int32, device=device)
        perm = torch.empty(num_routed_tokens, dtype=torch.int32, device=device)
        perm_token = torch.empty(num_routed_tokens, dtype=torch.int32, device=device)
        with device_context(device):
            compile_time_only_triton_wrap(_route_one_block_kernel)[(1,)](
                expert_ids,
                perm,
                perm_token,
                expert_start,
                num_routed_tokens,
                NUM_TOP_K=num_top_k,
                NUM_EXPERTS=num_experts,
                BLOCK_SIZE=max(triton.next_power_of_2(num_routed_tokens), 16),
            )
        return perm_token, perm, expert_start
    expert_ids = expert_ids.int().contiguous()
    counters = torch.empty(num_experts + 1, dtype=torch.int32, device=device)
    expert_start = _launch_expert_start(expert_ids, num_experts, counters)
    perm = torch.empty(num_routed_tokens, dtype=torch.int32, device=device)
    perm_token = torch.empty(num_routed_tokens, dtype=torch.int32, device=device)
    aggregate = _aggregate_routing(num_routed_tokens, num_experts)
    with device_context(device):
        compile_time_only_triton_wrap(_scatter_kernel)[(triton.cdiv(num_routed_tokens, _ROUTING_BLOCK_SIZE),)](
            expert_ids,
            perm,
            perm_token,
            expert_start,
            counters,
            num_routed_tokens,
            NUM_TOP_K=num_top_k,
            NUM_EXPERTS=num_experts,
            BLOCK_SIZE=_ROUTING_BLOCK_SIZE,
            AGGREGATE=aggregate,
        )
    return perm_token, perm, expert_start


# The Triton kernels' packed schedule exists for ONE tile size: BM=128, the only region the resolve trade wins
# (packed_schedule_scope_pruner); the Gluon grouped kernels build it at their own token tile. The table is a single
# section: header slot 0 = total_m_tiles, then (expert_id, m_start, row_end) per tile.
PACKED_SCHEDULE_BM = 128


def packed_schedule_capacity(num_routed_tokens: int, num_experts: int, block_m: int = PACKED_SCHEDULE_BM) -> int:
    """Worst-case M-tile count: every expert pads its own last tile, so
    ``cdiv(S, BM) + E`` bounds ``sum_e(cdiv(freq_e, BM))``. Fixed shape — graph-capturable."""
    return (num_routed_tokens + block_m - 1) // block_m + num_experts


def packed_schedule_buffer(
    num_routed_tokens: int, num_experts: int, device: torch.device, block_m: int = PACKED_SCHEDULE_BM
) -> torch.Tensor:
    """The packed tile schedule's buffer: fixed shape (graph-safe), shared by every config of a launch so the tuned
    configs see identical args; ``fill_packed_schedule`` writes it for the configs that read it."""
    capacity = packed_schedule_capacity(num_routed_tokens, num_experts, block_m)
    return torch.empty(1 + 3 * capacity, dtype=torch.int32, device=device)


def fill_packed_schedule_rows(expert_start: torch.Tensor, schedule: torch.Tensor, block_m: int) -> None:
    """Write the packed schedule of ``block_m``-row tiles into ``schedule`` (one launch), a buffer sized for that or a
    smaller tile (``packed_schedule_buffer``)."""
    pow2 = triton.next_power_of_2(expert_start.shape[0] - 1)
    with device_context(expert_start.device):
        compile_time_only_triton_wrap(_packed_schedule_kernel)[(pow2,)](
            expert_start, schedule, NUM_EXPERTS=pow2, BM=block_m
        )


def fill_packed_schedule(nargs):
    """Per-config pre_hook: build ``Schedule`` from ``ExpertStart`` (one launch) for a ``PACKED_SCHEDULE`` config.
    The other configs never read it, so their launches (every decode crown) carry no schedule kernel."""
    if not nargs.get("PACKED_SCHEDULE"):
        return
    expert_start = nargs["ExpertStart"]
    pow2 = triton.next_power_of_2(expert_start.shape[0] - 1)
    with device_context(expert_start.device):
        compile_time_only_triton_wrap(_packed_schedule_kernel)[(pow2,)](
            expert_start, nargs["Schedule"], NUM_EXPERTS=pow2
        )


@triton.jit
def _packed_schedule_kernel(ExpertStart, Schedule, NUM_EXPERTS: tl.constexpr, BM: tl.constexpr = 128):
    """Build the packed tile schedule in one launch: one program per expert writes its
    tiles' ``(expert_id, m_start, row_end)`` triples (header slot 0 = total tile count,
    written by expert 0 from the full cumsum). Replaces the kernels' O(E)
    register-resident tile layout with O(1) loads — the packed-schedule tuner axis
    (register relief; wins at the pressure-walled BM=128 configs)."""
    e = tl.program_id(0)
    e_start = tl.load(ExpertStart + e)
    e_end = tl.load(ExpertStart + e + 1)
    offs = tl.arange(0, NUM_EXPERTS)
    starts = tl.load(ExpertStart + offs)
    ends = tl.load(ExpertStart + offs + 1)
    tiles_per = (ends - starts + BM - 1) // BM
    before = tl.sum(tl.where(offs < e, tiles_per, 0), 0)
    if e == 0:
        tl.store(Schedule, tl.sum(tiles_per, 0))  # header: total_m_tiles
    n_tiles = (e_end - e_start + BM - 1) // BM
    for t in range(n_tiles):
        base = 1 + (before + t) * 3
        tl.store(Schedule + base, e)
        tl.store(Schedule + base + 1, e_start + t * BM)
        tl.store(Schedule + base + 2, e_end)


@triton.jit
def load_packed_schedule(Schedule, BLOCK_SIZE_M: tl.constexpr):
    """The packed counterpart of ``build_tile_layout``: read the header (total_m_tiles).
    The schedule is built for BM=128 only — the sole region the packed resolve wins (see
    ``packed_schedule_scope_pruner``); the static_assert is the self-fence."""
    tl.static_assert(BLOCK_SIZE_M == 128, "the packed schedule is built for BM=128")
    return tl.load(Schedule)


@triton.jit
def grouped_tile_order(tile_id, num_m_tiles, num_n_tiles, GROUP_SIZE_M: tl.constexpr = 8):
    """Reuse each weight tile across up to ``GROUP_SIZE_M`` adjacent M-tiles before advancing N. ``GROUP_SIZE_M=1`` is
    the row-major tile id, returned as is (chosen per config by ``tile_order_pruner``)."""
    if GROUP_SIZE_M == 1:
        return tile_id
    group_first_m = tile_id // (GROUP_SIZE_M * num_n_tiles) * GROUP_SIZE_M
    # Keep a trailing prefetch past the M-grid well-defined.
    group_size_m = tl.maximum(1, tl.minimum(GROUP_SIZE_M, num_m_tiles - group_first_m))
    group_offset = tile_id - group_first_m * num_n_tiles
    # Every group but the last is full: dividing by the constexpr size compiles to shifts, not a second runtime
    # division.
    if group_size_m == GROUP_SIZE_M:
        pid_m = group_first_m + group_offset % GROUP_SIZE_M
        pid_n = group_offset // GROUP_SIZE_M
    else:
        pid_m = group_first_m + group_offset % group_size_m
        pid_n = group_offset // group_size_m
    return pid_m * num_n_tiles + pid_n


@triton.jit
def prefetch_packed_entry(Schedule, pid_m, total_m_tiles):
    """Issue a future M-tile's ``(expert_id, m_start, row_end)`` loads (masked past the
    schedule end). Consumed by ``resolve_grouped_tile_packed`` one persistent iteration
    later, so the entry's dependent-load latency hides under the current tile's K-loop
    instead of serializing into every tile (~300ns/tile, the packed arm's whole overhead)."""
    m = pid_m < total_m_tiles
    entry = Schedule + 1 + pid_m * 3
    return (tl.load(entry, mask=m, other=0), tl.load(entry + 1, mask=m, other=0), tl.load(entry + 2, mask=m, other=0))


@triton.jit
def resolve_grouped_tile_packed(
    tile_id,
    num_n_tiles,
    prefetched,
    GatherIdx,
    ScatterIdx,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    GATE: tl.constexpr = False,
):
    """``resolve_grouped_tile`` with the M-tile resolved from the packed schedule —
    consuming the triple ``prefetch_packed_entry`` issued last iteration (zero dependent
    loads on this tile's critical path).
    Same return contract; bit-identical tiles."""
    pid_n = tile_id % num_n_tiles
    expert_id, tile_row0, row_end = prefetched
    offs_global_m = tl.max_contiguous(tile_row0 + tl.arange(0, BLOCK_SIZE_M), BLOCK_SIZE_M)
    row_mask = offs_global_m < row_end
    if GatherIdx is not None:
        in_row = tl.load(GatherIdx + offs_global_m, mask=row_mask, other=0)
    else:
        in_row = offs_global_m
    if ScatterIdx is not None:
        out_row = tl.load(ScatterIdx + offs_global_m, mask=row_mask, other=0)
    else:
        out_row = offs_global_m
    expert_id64 = expert_id.to(tl.int64)
    WEIGHT_ROWS: tl.constexpr = 2 * BLOCK_SIZE_N if GATE else BLOCK_SIZE_N
    offs_bn = pid_n * WEIGHT_ROWS + tl.arange(0, WEIGHT_ROWS)
    row0 = expert_id64.to(tl.int32)
    n_off = pid_n * WEIGHT_ROWS
    m_start = tl.min(in_row).to(tl.int32)
    return pid_n, expert_id, expert_id64, in_row, out_row, row_mask, offs_bn, row0, n_off, m_start


@triton.jit
def resolve_grouped_tile(
    tile_id,
    num_n_tiles,
    exp_start,
    freqs,
    tile_start_excl,
    e_offs,
    GatherIdx,
    ScatterIdx,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    GATE: tl.constexpr = False,
):
    """One persistent grouped tile: split the flat ``tile_id`` into (M-tile, N-tile), map
    the M-tile to its expert + rows via ``resolve_tile_inline`` (on the register-resident
    layout ``build_tile_layout`` builds once per program, passed in), and apply the virtual
    sort — rows load from ``in_row`` and store to ``out_row``, mapped by ``GatherIdx`` /
    ``ScatterIdx`` when present (``None`` = expert-sorted, the position itself; the ``None``
    check folds at trace time, so no separate has-gather/has-scatter flag is needed).

    Returns ``(pid_n, expert_id, expert_id64, in_row, out_row, row_mask, offs_bn, row0, n_off,
    m_start)`` — both expert-id widths (``expert_id`` int32 for TMA descriptor row indices,
    ``expert_id64`` int64 for byte-offset pointer arithmetic that overflows int32 at full expert
    counts), plus the tile's derived load coordinates every grouped K-loop needs: ``row0`` (the
    weight descriptor's expert-slab row base, ×2 under GATE for the gate|up stack), ``n_off`` (the
    N-tile byte offset), and ``m_start`` (the contiguous sorted-row box start — ``min(in_row)``,
    exact because a no-gather tile's rows are contiguous). Shared by the base grouped GEMMs and the
    fused kernels; callers ``_``-ignore whichever fields they don't use."""
    pid_m = tile_id // num_n_tiles
    pid_n = tile_id % num_n_tiles
    expert_id, offs_global_m, row_mask = resolve_tile_inline(
        pid_m, exp_start, freqs, tile_start_excl, e_offs, BLOCK_SIZE_M
    )
    if GatherIdx is not None:
        in_row = tl.load(GatherIdx + offs_global_m, mask=row_mask, other=0)
    else:
        in_row = offs_global_m
    if ScatterIdx is not None:
        out_row = tl.load(ScatterIdx + offs_global_m, mask=row_mask, other=0)
    else:
        out_row = offs_global_m
    expert_id64 = expert_id.to(tl.int64)
    WEIGHT_ROWS: tl.constexpr = 2 * BLOCK_SIZE_N if GATE else BLOCK_SIZE_N
    offs_bn = pid_n * WEIGHT_ROWS + tl.arange(0, WEIGHT_ROWS)
    row0 = expert_id64.to(tl.int32)
    n_off = pid_n * WEIGHT_ROWS
    m_start = tl.min(in_row).to(tl.int32)
    return pid_n, expert_id, expert_id64, in_row, out_row, row_mask, offs_bn, row0, n_off, m_start


# ``PIPELINE`` names the loop the compiler software-pipelines, and warp-specializes under ``WARP_SPEC``:
# - ``"k_loop"``: each output tile's K loop;
# - ``"tile_loop"``: a persistent kernel's loop over output tiles, so the next tile's loads stream while this one's
#   MMAs run;
# - ``"flattened"``: the tile loop with the K loop flattened into it (``tl.range(flatten=True)``).


@triton.constexpr_function
def specialize_tile_loop(pipeline, warp_spec):
    """Whether the persistent tile loop is warp-specialized: ``WARP_SPEC`` under a tile-loop ``PIPELINE``."""
    return warp_spec and pipeline != "k_loop"


@triton.constexpr_function
def single_buffered_acc(pipeline, acc_cols):
    """Whether a pipelined tile loop keeps a single accumulator: double-buffered, a 256-column one (a stacked gate|up
    tile) plus its scales would need 576 of the 512 tensor-memory columns, so the epilogue waits instead."""
    return pipeline != "k_loop" and acc_cols > 128


@triton.jit
def grouped_tile_schedule(
    Schedule,
    ExpertStart,
    start_pid,
    N,
    NUM_EXPERTS_POW2: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    PACKED_SCHEDULE: tl.constexpr,
    PIPELINE: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """The persistent grouped loop's schedule: ``(num_n_tiles, total_m_tiles, layout, prefetched)``. ``layout`` is
    ``build_tile_layout``'s ``(exp_start, freqs, tile_start_excl, e_offs)``, or placeholders under ``PACKED_SCHEDULE``,
    which reads the packed header instead. ``prefetched`` is the first tile's packed entry when the K loop is the
    pipelined one (``PIPELINE == "k_loop"``), carried through the loop by ``grouped_schedule_tile``; a placeholder
    otherwise."""
    num_n_tiles = tl.cdiv(N, BLOCK_SIZE_N)
    prefetched = (0, 0, 0)
    if PACKED_SCHEDULE:
        total_m_tiles = load_packed_schedule(Schedule, BLOCK_SIZE_M)
        layout = (0, 0, 0, 0)
        if PIPELINE == "k_loop":
            first_m = (
                grouped_tile_order(start_pid, total_m_tiles, num_n_tiles, GROUP_SIZE_M=GROUP_SIZE_M) // num_n_tiles
            )
            prefetched = prefetch_packed_entry(Schedule, first_m, total_m_tiles)
    else:
        exp_start, freqs, tile_start_excl, total_m_tiles, e_offs = build_tile_layout(
            ExpertStart, NUM_EXPERTS_POW2, BLOCK_SIZE_M
        )
        layout = (exp_start, freqs, tile_start_excl, e_offs)
    return num_n_tiles, total_m_tiles, layout, prefetched


@triton.jit
def grouped_schedule_tile(
    logical_tile_id,
    prefetched,
    Schedule,
    layout,
    num_n_tiles,
    total_m_tiles,
    num_programs,
    GatherIdx,
    ScatterIdx,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    GATE: tl.constexpr,
    PACKED_SCHEDULE: tl.constexpr,
    PIPELINE: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """One persistent iteration's tile: ``(pid_m, pid_n, expert_id64, in_row, out_row, row_mask, offs_bn, row0, n_off,
    m_start, prefetched)`` for logical tile ``logical_tile_id`` in ``grouped_tile_order``. Under ``PACKED_SCHEDULE`` the
    tile-loop pipelines load their entry here (their loads already overlap the previous tile), while the K-loop one
    consumes the entry prefetched last iteration and issues the next program's, so the dependent loads hide under this
    tile's K loop."""
    tile_id = grouped_tile_order(logical_tile_id, total_m_tiles, num_n_tiles, GROUP_SIZE_M=GROUP_SIZE_M)
    if PACKED_SCHEDULE:
        if PIPELINE == "k_loop":
            entry = prefetched
        else:
            entry = prefetch_packed_entry(Schedule, tile_id // num_n_tiles, total_m_tiles)
        pid_n, _, expert_id64, in_row, out_row, row_mask, offs_bn, row0, n_off, m_start = resolve_grouped_tile_packed(
            tile_id,
            num_n_tiles,
            entry,
            GatherIdx,
            ScatterIdx,
            BLOCK_SIZE_N,
            BLOCK_SIZE_M,
            GATE,
        )
        if PIPELINE == "k_loop":
            next_m = (
                grouped_tile_order(
                    logical_tile_id + num_programs, total_m_tiles, num_n_tiles, GROUP_SIZE_M=GROUP_SIZE_M
                )
                // num_n_tiles
            )
            prefetched = prefetch_packed_entry(Schedule, next_m, total_m_tiles)
    else:
        exp_start, freqs, tile_start_excl, e_offs = layout
        pid_n, _, expert_id64, in_row, out_row, row_mask, offs_bn, row0, n_off, m_start = resolve_grouped_tile(
            tile_id,
            num_n_tiles,
            exp_start,
            freqs,
            tile_start_excl,
            e_offs,
            GatherIdx,
            ScatterIdx,
            BLOCK_SIZE_N,
            BLOCK_SIZE_M,
            GATE,
        )
    return (
        tile_id // num_n_tiles,
        pid_n,
        expert_id64,
        in_row,
        out_row,
        row_mask,
        offs_bn,
        row0,
        n_off,
        m_start,
        prefetched,
    )


@triton.jit
def _gather_local_rows_kernel(
    Src, Dst, GatherIdx, ExpertStart, row_words, NUM_EXPERTS: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr
):
    """``Dst[r] = Src[GatherIdx[r]]`` for ``BLOCK_R`` routed rows per program, in machine words; the
    EP-sentinel tail past ``expert_start[E]`` is never read, so a program wholly inside it returns."""
    local = tl.load(ExpertStart + NUM_EXPERTS)
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    if tl.program_id(0) * BLOCK_R >= local:
        return
    row_mask = rows < local
    src = tl.load(GatherIdx + rows, mask=row_mask, other=0).to(tl.int64)
    for c in range(0, row_words, BLOCK_C):
        cols = c + tl.arange(0, BLOCK_C)
        mask = row_mask[:, None] & (cols < row_words)[None, :]
        vals = tl.load(Src + src[:, None] * row_words + cols[None, :], mask=mask)
        tl.store(Dst + rows.to(tl.int64)[:, None] * row_words + cols[None, :], vals, mask=mask, cache_modifier=".cs")


def _gather_local_rows(x, gather_idx, expert_start, num_experts):
    """``x[gather_idx]`` over the local routed rows only (the expansion's copy). 4 rows x 256 words per
    program: 18-71% under torch's index copy without EP (32k rows, bf16 / packed fp4 / scales), and the
    off-rank tail skipped under it."""
    S = gather_idx.shape[0]
    row_bytes = x[0].numel() * x.element_size()
    word = next(w for w in (torch.int64, torch.int32, torch.int16, torch.uint8) if row_bytes % w.itemsize == 0)
    rows = x.contiguous().view(x.shape[0], -1).view(word)
    out = torch.empty(S, rows.shape[1], device=x.device, dtype=word)
    with device_context(x.device):
        compile_time_only_triton_wrap(_gather_local_rows_kernel)[(triton.cdiv(S, 4),)](
            rows,
            out,
            gather_idx,
            expert_start,
            rows.shape[1],
            NUM_EXPERTS=num_experts,
            BLOCK_R=4,
            BLOCK_C=256,
            num_warps=4,
        )
    return out.view(x.dtype).view(S, *x.shape[1:])


def expand_gather_below_parity(vals, scales, gather_idx, num_experts, expert_start):
    """Trade an in-kernel activation gather for one contiguous copy of the (packed) rows +
    scales, when the copy beats what gathering can offer: on sm_10x the gathered descriptor
    arm is tma gather4, MONOTONIC in tokens/expert (2x loss at 32/expert, parity ~1024 — the
    measured law in ``smem_pruner``'s gather clause), so expand below parity; every other
    arch has no gather TMA and forfeits descriptor-A entirely under a gather, so any large-S
    gather expands. Small S (decode) keeps the gather — nothing to amortize, pointer-A wins.
    Call AFTER the activation quant: expanding packed rows costs a fraction of raw bf16 and
    leaves the quant at (num_tokens, K) instead of top_k times that.
    Returns ``(vals, scales, gather_idx)`` with ``gather_idx=None`` when expanded."""
    if gather_idx is None:
        return vals, scales, gather_idx
    if expand_regime(gather_idx.shape[0], num_experts):
        vals = _gather_local_rows(vals, gather_idx, expert_start, num_experts)
        if scales is not None and scales.ndim == 2:  # row-major per-row scales follow the rows
            scales = _gather_local_rows(scales, gather_idx, expert_start, num_experts)
        gather_idx = None
    return vals, scales, gather_idx


def expand_regime(S_rows: int, num_experts: int) -> bool:
    """Where one contiguous copy of the routed rows beats in-kernel gathering: prefill row
    counts (S >= 4096 amortizes the copy) below the sm_10x tma-gather4 parity (~1024
    tokens/expert — gather4's 1-row box is MONOTONIC in tokens/expert; every other arch has
    no gather TMA at all, so any large-S gather expands).

    The copy wins on every arm (B200, T=8192, full fused MoE, one process, graphs interleaved,
    bit-identical; Triton 3.9): DeepSeek-V3 FP8 block-dynamic 6533 -> 5713us, GLM-5.2 bf16
    7474 -> 6170, DeepSeek-V4 bf16 3854 -> 3644. The swizzled MX arm takes the routed-rows quant
    instead of a copy (``mx_dynamic_matmul_grouped``): DeepSeek-V4 W4A8 gate|up T=2048 605 -> 538us,
    T=8192 1085 -> 967."""
    return S_rows >= 4096 and (not is_sm10x() or S_rows < 1024 * num_experts)
