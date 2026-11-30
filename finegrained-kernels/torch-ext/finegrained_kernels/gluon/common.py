"""Pieces the persistent grouped Gluon kernels share: the item schedule, the token-tile load (a box, or a row gather
straight from the unsorted activations) and the tuning hooks."""

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import mbarrier, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from ..scheduling import fill_packed_schedule_rows, packed_schedule_buffer

GL_DTYPES = {
    torch.uint8: gl.uint8,
    torch.float8_e4m3fn: gl.float8e4nv,
    torch.bfloat16: gl.bfloat16,
    torch.float16: gl.float16,
    torch.int32: gl.int32,
}


def token_tile_schedules(expert_start: torch.Tensor, num_routed_rows: int) -> tuple[torch.Tensor, int]:
    """The packed schedule of every tuned token tile, one row each (``TOKEN_TILES`` order), and the row stride: the
    kernels pick theirs by ``BT`` (``token_tile_schedule``)."""
    num_experts = expert_start.shape[0] - 1
    rows = packed_schedule_buffer(num_routed_rows, num_experts, expert_start.device, min(TOKEN_TILES)).numel()
    schedules = torch.empty(len(TOKEN_TILES), rows, dtype=torch.int32, device=expert_start.device)
    for row, bt in enumerate(TOKEN_TILES):
        fill_packed_schedule_rows(expert_start, schedules[row], bt)
    return schedules, rows


def weight_descriptor(B: torch.Tensor, gate: bool, block_n: int, block_k: int) -> TensorDescriptor:
    """The ``[block_n, block_k]`` weight box over the ``B`` (E, 2N|N, K) stack. Under gate|up the stack is viewed
    (E, N, 2, K), so the gate (even) and up (odd) rows are one strided box each."""
    E, rows, K = B.shape
    view, box = (B.view(E, rows // 2, 2, K), [1, block_n, 1, block_k]) if gate else (B, [1, block_n, block_k])
    return TensorDescriptor.from_tensor(view, box, gl.NVMMASharedLayout.get_default_for(box, GL_DTYPES[B.dtype]))


def token_tile_descriptor(A: torch.Tensor, block_t: int, block_k: int, gather: bool) -> TensorDescriptor:
    """The activation operand's descriptor: a ``[block_t, block_k]`` box over expert-sorted rows, or a one-row box
    (laid out as the full tile) that ``tma.async_gather`` repeats over a tile's gathered rows."""
    layout = gl.NVMMASharedLayout.get_default_for([block_t, block_k], GL_DTYPES[A.dtype])
    return TensorDescriptor.from_tensor(A, [1 if gather else block_t, block_k], layout)


@gluon.jit
def token_tile_schedule(Schedules, schedule_stride, BT: gl.constexpr):
    """The packed schedule of ``BT``-row tiles in ``token_tile_schedules``' buffer (``TOKEN_TILES`` = 16, 32)."""
    return Schedules + (BT // 16 - 1) * schedule_stride


@gluon.jit
def schedule_item(it, Schedule, NB: gl.constexpr):
    """Item ``it``'s (expert, first sorted row, row end, weight block) from the packed schedule."""
    m = it // NB
    entry = Schedule + 1 + m * 3
    return gl.load(entry), gl.load(entry + 1), gl.load(entry + 2), it % NB


@gluon.jit
def gather_rows(GatherIdx, m_start, row_end, num_rows, BT: gl.constexpr):
    """An item's source rows of the activations, for ``tma.async_gather``: rows past the expert point past the end,
    which TMA fills with zeros. The gather wants 4 contiguous offsets per thread."""
    layout: gl.constexpr = gl.SliceLayout(0, gl.BlockedLayout([1, 4], [32, 1], [1, gl.num_warps()], [1, 0]))
    r = m_start + gl.arange(0, BT, layout=layout)
    return gl.load(GatherIdx + r, mask=r < row_end, other=num_rows)


@gluon.jit
def barriers(n: gl.constexpr, count: gl.constexpr = 1):
    """``n`` mbarriers, each initialised to expect ``count`` arrivals."""
    bars = mbarrier.allocate_mbarrier(batch=n)
    for i in gl.static_range(n):
        mbarrier.init(bars.index(i), count=count)
    return bars


@gluon.jit
def destination_rows(ScatterIdx, rows, valid):
    """Where an item's output rows go: the ``ScatterIdx`` targets, or the sorted rows themselves."""
    if ScatterIdx is not None:
        dst = gl.load(ScatterIdx + rows, mask=valid, other=0)
    else:
        dst = rows
    return dst


@gluon.jit
def load_token_tile(a_desc, src_rows, m_start, k_off, bar, buf, GATHER: gl.constexpr):
    """The ``[BT, BK]`` token tile at ``k_off``: gathered rows (``src_rows``), or the box at sorted row ``m_start``."""
    if GATHER:
        tma.async_gather(a_desc, src_rows, k_off, bar, buf)
    else:
        tma.async_load(a_desc, [m_start, k_off], bar, buf)


@gluon.jit
def grouped_loader(
    w_desc,
    a_desc,
    w_bufs,
    u_bufs,
    a_bufs,
    ready,
    slot_free,
    GatherIdx,
    Schedule,
    n_items,
    k_steps,
    NB: gl.constexpr,
    BN: gl.constexpr,
    BT: gl.constexpr,
    W_STEP: gl.constexpr,
    A_STEP: gl.constexpr,
    NS: gl.constexpr,
    GATE: gl.constexpr,
):
    """The loader warp: per item, ``k_steps`` stages of an ``NS``-deep TMA ring, each the weight box (gate|up: one
    strided box per projection, ``weight_descriptor``) ``W_STEP`` stored elements along K further, and the token tile
    ``A_STEP`` columns further."""
    GATHER: gl.constexpr = GatherIdx is not None
    nbytes: gl.constexpr = (2 if GATE else 1) * w_desc.block_type.nbytes + (
        BT if GATHER else 1
    ) * a_desc.block_type.nbytes
    c = 0
    for it in range(gl.program_id(0), n_items, gl.num_programs(0)):
        expert, m_start, row_end, nb = schedule_item(it, Schedule, NB)
        if GATHER:
            src_rows = gather_rows(GatherIdx, m_start, row_end, a_desc.shape[0], BT)
        else:
            src_rows = m_start
        for k in range(k_steps):
            s = c % NS
            mbarrier.wait(slot_free.index(s), ((c // NS) & 1) ^ 1)
            mbarrier.expect(ready.index(s), nbytes)
            if GATE:
                tma.async_load(w_desc, [expert, nb * BN, 0, k * W_STEP], ready.index(s), w_bufs.index(s))
                tma.async_load(w_desc, [expert, nb * BN, 1, k * W_STEP], ready.index(s), u_bufs.index(s))
            else:
                tma.async_load(w_desc, [expert, nb * BN, k * W_STEP], ready.index(s), w_bufs.index(s))
            load_token_tile(a_desc, src_rows, m_start, k * A_STEP, ready.index(s), a_bufs.index(s), GATHER)
            c += 1


# Tuned token tiles: 16 rows fill the 64-token batches (a few routed rows per expert), 32 halve the weight re-reads
# once experts hold more.
TOKEN_TILES = (16, 32)
# B200's 227 KB per CTA, less room for barriers and the epilogues' layout conversions.
SMEM_BUDGET = 216 * 1024


def grouped_pre_hook(
    desc_name: str,
    weight_desc_name: str | None = None,
    weight_values_per_element: int = 1,
    k_key: str = "BK",
    token_box_k: bool = True,
):
    """Per config, as at launch: the token tile's box over ``desc_name`` for the config's ``BT``. Host-only (the
    tuner runs it on its precompile threads, on private descriptor copies). A config that tunes the K width of a
    load (``k_key``)
    also gets it on that box and on the weight box over ``weight_desc_name``, whose elements pack
    ``weight_values_per_element`` values along K; ``token_box_k=False`` keeps the token box's K, for a kernel that
    loads one token tile per K step of a wider weight load."""

    def hook(nargs):
        bt = nargs["BT"]
        desc = nargs[desc_name]
        block_k = nargs.get(k_key, desc.block_shape[-1])
        token_k = block_k if token_box_k else desc.block_shape[-1]
        desc.block_shape = [1 if nargs["GatherIdx"] is not None else bt, token_k]
        desc.layout = gl.NVMMASharedLayout.get_default_for([bt, token_k], GL_DTYPES[desc.base.dtype])
        if weight_desc_name is not None and k_key in nargs:
            w_desc = nargs[weight_desc_name]
            w_desc.block_shape = [*w_desc.block_shape[:-1], block_k // weight_values_per_element]
            w_desc.layout = gl.NVMMASharedLayout.get_default_for(w_desc.block_shape, GL_DTYPES[w_desc.base.dtype])

    return hook


def smem_fit_pruner(stage_bytes):
    """``early_config_prune`` keeping the configs whose ``NS``-stage ring fits shared memory; ``stage_bytes(kwargs,
    gate)`` is one stage of the kernel's ring."""

    def prune(configs, named_args, **kwargs):
        gate = kwargs.get("GATE", named_args.get("GATE"))
        return [c for c in configs if c.kwargs["NS"] * stage_bytes(c.kwargs, gate) <= SMEM_BUDGET]

    return prune
