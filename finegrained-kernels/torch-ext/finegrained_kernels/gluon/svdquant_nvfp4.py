"""Two-CTA NVFP4 GEMM with SVDQuant's low-rank correction, for prefill: the contract of ``mx_dynamic_matmul``'s
SVDQuant arm (dense, no GLU or requant) on the paired-CTA ``tcgen05`` MMA that Triton 3.9 cannot lower for
``dot_scaled``.

- a CTA pair owns a 256-row output tile and loops persistently over tiles in a tuned snake order;
- loader (1 warp): a TMA ring of the packed E2M1 operands and their swizzled E4M3 scales, then the tile's LoRA rows
  (the ``(M, rank)`` down projection and the ``lora_b`` rows of each half of the tile);
- MMA (1 warp): the scaled MMAs into the tensor-memory accumulator, then one rank-``R`` MMA per half of the tile
  into its own tensor memory, so ``lora_b`` is used as stored (no fold of the global scales into it);
- epilogue (default, 4 warps): global scales, bias, the correction (rounded as ``add_low_rank`` rounds it), all
  subtiles read before the accumulator is released, then the stores overlap the next tile's K loop.

Gemma-4-31B SVDQuant r32 prefill (8192 tokens), B200, CUDA graphs, op times with the activation prep (Triton kernel in
brackets): up (N=21504, K=5376) 393 (474) us, down (N=5376, K=21504) 498 (556) us."""
import itertools
from typing import List

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (TensorMemoryLayout, TensorMemoryScalesLayout,
                                                                 allocate_tensor_memory, mbarrier, tcgen05_commit,
                                                                 tcgen05_copy, tcgen05_mma, tcgen05_mma_barrier_count,
                                                                 tcgen05_mma_scaled, tma)
from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor

from .._ops import add_op_namespace_prefix
from ..bayesian_autotuner import bayesian_autotune
from ..compat import compile_time_only_triton_op, compile_time_only_triton_wrap, device_context, launches_skipped, sm_count
from .common import SMEM_BUDGET

BLOCK_M = gl.constexpr(256)  # output rows per CTA pair (128 per CTA: the paired MMA's M)
EPILOGUE_N = gl.constexpr(64)  # output columns per epilogue subtile
CGA = gl.constexpr(((1, 0),))  # the pair splits the M (and the B rows') dimension
_GL_DTYPES = {torch.uint8: gl.uint8, torch.float8_e4m3fn: gl.float8e4nv, torch.bfloat16: gl.bfloat16,
              torch.float16: gl.float16}


@gluon.jit
def _snake(tile, m_tiles, n_tiles, MINOR_DIM: gl.constexpr, TILE_WIDTH: gl.constexpr):
    """Tile ``tile``'s (pid_m, pid_n): bands of ``TILE_WIDTH`` along the minor dimension, walked back and forth along
    the major one, so consecutive tiles share operand rows in L2."""
    major_size = n_tiles if MINOR_DIM == 0 else m_tiles
    minor_size = m_tiles if MINOR_DIM == 0 else n_tiles
    full_size = (minor_size // TILE_WIDTH) * TILE_WIDTH
    band = tile // (TILE_WIDTH * major_size)
    width = gl.where(tile < full_size * major_size, TILE_WIDTH, gl.maximum(minor_size - full_size, 1))
    within = tile - band * TILE_WIDTH * major_size
    minor = band * TILE_WIDTH + within % width
    major = (within // width) % major_size
    major = gl.where(band % 2 == 0, major, major_size - 1 - major)
    if MINOR_DIM == 0:
        return minor, major
    return major, minor


@gluon.aggregate
class Counter:
    """A ring slot and its mbarrier phase."""
    index: gl.tensor
    phase: gl.tensor
    num_barriers: gl.constexpr

    @gluon.jit
    def create(phase, num_barriers: gl.constexpr):
        return Counter(gl.to_tensor(0), gl.to_tensor(phase), num_barriers)

    @gluon.must_use_result
    @gluon.jit
    def next(self):
        incr = self.index + 1
        rollover = incr == self.num_barriers
        return Counter(gl.where(rollover, 0, incr), gl.where(rollover, self.phase ^ 1, self.phase), self.num_barriers)


@gluon.jit
def _scales_tmem_view(smem, BLOCK_MN: gl.constexpr, BK: gl.constexpr):
    """A SWIZZLE_32_4_4 scale box as the ``[rows, K // 16]`` operand ``tcgen05_mma_scaled`` reads."""
    smem = smem.reshape((smem.shape[1], smem.shape[2], 32, 4, 4))
    return smem.permute((0, 3, 2, 1, 4)).reshape((BLOCK_MN, BK // 16))


@gluon.jit
def _scaled_mma(a_smem, b_smem, as_smem, bs_smem, acc, slot_free, use_acc):
    BM: gl.constexpr = a_smem.shape[0]
    BN: gl.constexpr = b_smem.shape[0]
    BK: gl.constexpr = a_smem.shape[1] * 2
    a_scale = _scales_tmem_view(as_smem, BM, BK)
    b_scale = _scales_tmem_view(bs_smem, BN, BK)
    a_scale_tmem = allocate_tensor_memory(a_scale.dtype, a_scale.type.shape, TensorMemoryScalesLayout(cga_layout=[[1, 0]]))
    b_scale_tmem = allocate_tensor_memory(b_scale.dtype, b_scale.type.shape, TensorMemoryScalesLayout(cga_layout=[[0, 0]]))
    tcgen05_copy(a_scale, a_scale_tmem)
    tcgen05_copy(b_scale, b_scale_tmem)
    tcgen05_mma_scaled(a_smem, b_smem.permute((1, 0)), acc, a_scale_tmem, b_scale_tmem, "e2m1", "e2m1",
                       use_acc=use_acc, multicast=True, mbarriers=[slot_free])


@gluon.jit
def _loader(a_desc, b_desc, as_desc, bs_desc, d_desc, lb_desc, a_bufs, b_bufs, as_bufs, bs_bufs, d_buf, lb_bufs,
            ready, slot_free, lora_ready, lora_free, m_tiles, n_tiles, K, BN: gl.constexpr, BK: gl.constexpr,
            NS: gl.constexpr, MINOR_DIM: gl.constexpr, TILE_WIDTH: gl.constexpr):
    slot = Counter.create(1, NS)
    lora = Counter.create(1, 1)
    for tile in range(gl.program_id(0), m_tiles * n_tiles, gl.num_programs(0)):
        pid_m, pid_n = _snake(tile, m_tiles, n_tiles, MINOR_DIM, TILE_WIDTH)
        for k in range(0, K, BK):
            mbarrier.wait(slot_free.index(slot.index), slot.phase)
            bar = ready.index(slot.index)
            mbarrier.expect(bar, a_desc.nbytes_per_cta + b_desc.nbytes_per_cta + as_desc.nbytes_per_cta
                            + bs_desc.nbytes_per_cta)
            tma.async_load(a_desc, [pid_m * BLOCK_M, k // 2], bar, a_bufs.index(slot.index), multicast=True)
            tma.async_load(b_desc, [pid_n * BN, k // 2], bar, b_bufs.index(slot.index), multicast=True)
            tma.async_load(as_desc, [0, pid_m * (BLOCK_M // 128), k // 64, 0, 0], bar, as_bufs.index(slot.index),
                           multicast=True)
            tma.async_load(bs_desc, [0, pid_n * (BN // 128), k // 64, 0, 0], bar, bs_bufs.index(slot.index),
                           multicast=True)
            slot = slot.next()
        mbarrier.wait(lora_free.index(0), lora.phase)
        bar = lora_ready.index(0)
        mbarrier.expect(bar, d_desc.nbytes_per_cta + 2 * lb_desc.nbytes_per_cta)
        tma.async_load(d_desc, [pid_m * BLOCK_M, 0], bar, d_buf, multicast=True)
        tma.async_load(lb_desc, [pid_n * BN, 0], bar, lb_bufs.index(0), multicast=True)
        tma.async_load(lb_desc, [pid_n * BN + BN // 2, 0], bar, lb_bufs.index(1), multicast=True)
        lora = lora.next()


@gluon.jit
def _mma(a_bufs, b_bufs, as_bufs, bs_bufs, d_buf, lb_bufs, acc_bufs, low_rank, ready, slot_free, acc_ready, acc_free,
         lora_ready, lora_free, low_rank_ready, low_rank_free, m_tiles, n_tiles, K, BN: gl.constexpr,
         BK: gl.constexpr, NS: gl.constexpr):
    slot = Counter.create(0, NS)
    acc = Counter.create(1, acc_bufs.shape[0])
    lora = Counter.create(0, 1)
    half = Counter.create(1, low_rank.shape[0])
    for tile in range(gl.program_id(0), m_tiles * n_tiles, gl.num_programs(0)):
        mbarrier.wait(acc_free.index(acc.index), acc.phase)
        acc_buf = acc_bufs.index(acc.index)
        use_acc = False
        for k in range(0, K, BK):
            mbarrier.wait(ready.index(slot.index), slot.phase)
            _scaled_mma(a_bufs.index(slot.index), b_bufs.index(slot.index), as_bufs.index(slot.index),
                        bs_bufs.index(slot.index), acc_buf, slot_free.index(slot.index), use_acc)
            use_acc = True
            slot = slot.next()
        tcgen05_commit(acc_ready.index(acc.index))
        acc = acc.next()
        # the correction of each half of the tile: down (BM x R) @ lora_b rows (R x BN/2), unscaled, in its own buffer
        mbarrier.wait(lora_ready.index(0), lora.phase)
        mbarrier.wait(low_rank_free.index(half.index), half.phase)
        tcgen05_mma(d_buf, lb_bufs.index(0).permute((1, 0)), low_rank.index(half.index), use_acc=False,
                    multicast=True, mbarriers=[low_rank_ready.index(half.index)])
        half = half.next()
        mbarrier.wait(low_rank_free.index(half.index), half.phase)
        tcgen05_mma(d_buf, lb_bufs.index(1).permute((1, 0)), low_rank.index(half.index), use_acc=False,
                    multicast=True, mbarriers=[low_rank_ready.index(half.index), lora_free.index(0)])
        half = half.next()
        lora = lora.next()


@gluon.jit
def _subtile(acc_buf, correction_buf, s: gl.constexpr, off_n, Bias, N, AsGlobal, BsGlobal,
             SIMULATE_UNFUSED: gl.constexpr, OUT_DTYPE: gl.constexpr):
    """Output subtile ``s`` in registers: ``acc * g_b * g_a + bias``, plus its slice of the correction half
    ``correction_buf`` (each rounded to the output dtype first under ``SIMULATE_UNFUSED``, as ``add_low_rank`` does)."""
    out = acc_buf.slice(s * EPILOGUE_N, EPILOGUE_N).load()
    if BsGlobal is not None:
        out = out * gl.load(BsGlobal)
    if AsGlobal is not None:
        out = out * gl.load(AsGlobal)
    if Bias is not None:
        cols = off_n + s * EPILOGUE_N + gl.arange(0, EPILOGUE_N, layout=gl.SliceLayout(0, out.type.layout))
        out = out + gl.load(Bias + cols, mask=cols < N, other=0.0).to(gl.float32)[None, :]
    per_half: gl.constexpr = correction_buf.shape[1] // EPILOGUE_N
    correction = correction_buf.slice((s % per_half) * EPILOGUE_N, EPILOGUE_N).load(out.type.layout)
    if SIMULATE_UNFUSED:
        out = out.to(OUT_DTYPE).to(gl.float32)
        correction = correction.to(OUT_DTYPE).to(gl.float32)
    return (out + correction).to(OUT_DTYPE)


@gluon.jit
def _store_subtile(c_desc, c_bufs, slot, out, off_m, off_n):
    c_buf = c_bufs.index(slot.index)
    tma.store_wait(pendings=1)
    c_buf.store(out)
    tma.async_store(c_desc, [off_m, off_n], c_buf)
    return slot.next()


@gluon.jit
def _ring_slot(count, SLOTS: gl.constexpr):
    """``count``'s slot in a ring of ``SLOTS`` tensor-memory buffers, kept a runtime value even for one slot: Triton 3.9
    CSEs two loads of the same tensor-memory address across the mbarrier wait between them, so the second half's
    correction would reuse the first's registers."""
    if SLOTS == 1:
        return gl.minimum(count, 0)
    return count % SLOTS


@gluon.jit
def _epilogue(c_desc, acc_bufs, low_rank, acc_ready, acc_free, low_rank_ready, low_rank_free, Bias, AsGlobal, BsGlobal,
              N, m_tiles, n_tiles, BN: gl.constexpr, MINOR_DIM: gl.constexpr, TILE_WIDTH: gl.constexpr,
              SIMULATE_UNFUSED: gl.constexpr):
    gl.static_assert(BN == 2 * EPILOGUE_N or BN == 4 * EPILOGUE_N)
    OUT_DTYPE: gl.constexpr = c_desc.dtype
    HALVES: gl.constexpr = low_rank.shape[0]
    c_bufs = gl.allocate_shared_memory(OUT_DTYPE, [2, BLOCK_M, EPILOGUE_N], c_desc.layout)
    acc = Counter.create(0, acc_bufs.shape[0])
    store = Counter.create(0, 2)
    halves_done = 0  # correction halves consumed so far: their ring slot and phase
    for tile in range(gl.program_id(0), m_tiles * n_tiles, gl.num_programs(0)):
        pid_m, pid_n = _snake(tile, m_tiles, n_tiles, MINOR_DIM, TILE_WIDTH)
        off_m = pid_m * BLOCK_M
        off_n = pid_n * BN
        mbarrier.wait(acc_ready.index(acc.index), acc.phase)
        acc_buf = acc_bufs.index(acc.index)
        # every subtile is read before the accumulator goes back to the MMA warp, so the stores overlap its next tile
        lo = low_rank.index(_ring_slot(halves_done, HALVES))
        mbarrier.wait(low_rank_ready.index(halves_done % HALVES), (halves_done // HALVES) & 1)
        if BN == 4 * EPILOGUE_N:
            c0 = _subtile(acc_buf, lo, 0, off_n, Bias, N, AsGlobal, BsGlobal, SIMULATE_UNFUSED, OUT_DTYPE)
            c1 = _subtile(acc_buf, lo, 1, off_n, Bias, N, AsGlobal, BsGlobal, SIMULATE_UNFUSED, OUT_DTYPE)
        else:
            c0 = _subtile(acc_buf, lo, 0, off_n, Bias, N, AsGlobal, BsGlobal, SIMULATE_UNFUSED, OUT_DTYPE)
        mbarrier.arrive(low_rank_free.index(halves_done % HALVES), count=1)
        halves_done += 1
        hi = low_rank.index(_ring_slot(halves_done, HALVES))
        mbarrier.wait(low_rank_ready.index(halves_done % HALVES), (halves_done // HALVES) & 1)
        if BN == 4 * EPILOGUE_N:
            c2 = _subtile(acc_buf, hi, 2, off_n, Bias, N, AsGlobal, BsGlobal, SIMULATE_UNFUSED, OUT_DTYPE)
            c3 = _subtile(acc_buf, hi, 3, off_n, Bias, N, AsGlobal, BsGlobal, SIMULATE_UNFUSED, OUT_DTYPE)
        else:
            c1 = _subtile(acc_buf, hi, 1, off_n, Bias, N, AsGlobal, BsGlobal, SIMULATE_UNFUSED, OUT_DTYPE)
        mbarrier.arrive(low_rank_free.index(halves_done % HALVES), count=1)
        halves_done += 1
        mbarrier.arrive(acc_free.index(acc.index), count=1)
        acc = acc.next()
        store = _store_subtile(c_desc, c_bufs, store, c0, off_m, off_n)
        store = _store_subtile(c_desc, c_bufs, store, c1, off_m, off_n + EPILOGUE_N)
        if BN == 4 * EPILOGUE_N:
            store = _store_subtile(c_desc, c_bufs, store, c2, off_m, off_n + 2 * EPILOGUE_N)
            store = _store_subtile(c_desc, c_bufs, store, c3, off_m, off_n + 3 * EPILOGUE_N)
    tma.store_wait(0)


def _stage_bytes(kwargs):
    """One ring stage per CTA: half of the A and B boxes (packed E2M1), A's scale half, B's whole scale box."""
    bn, bk = kwargs["BN"], kwargs["BK"]
    return (BLOCK_M.value // 2) * (bk // 2) + (bn // 2) * (bk // 2) + (bk // 64) * 512 + (bn // 128) * (bk // 64) * 512


def _fixed_bytes(kwargs, rank=32):
    """Per CTA outside the ring: the two output subtile buffers and the tile's LoRA rows."""
    return 2 * (BLOCK_M.value // 2) * EPILOGUE_N.value * 2 + (BLOCK_M.value // 2) * rank * 2 + kwargs["BN"] // 2 * rank * 2


def _smem_fit(configs, named_args, **kwargs):
    return [c for c in configs if c.kwargs["NS"] * _stage_bytes(c.kwargs) + _fixed_bytes(c.kwargs) <= SMEM_BUDGET]


def _pre_hook(nargs):
    """Per config: the A/B/scale boxes for its ``BN`` x ``BK``, the ``lora_b`` subtile and down boxes, the output
    subtile, each laid out over the CTA pair (host-only, on the tuner's descriptor copies)."""
    bn, bk = nargs["BN"], nargs["BK"]
    rank = nargs["d_desc"].base.shape[1]
    boxes = {"a_desc": [BLOCK_M.value, bk // 2], "b_desc": [bn, bk // 2], "d_desc": [BLOCK_M.value, rank],
             "lb_desc": [bn // 2, rank], "c_desc": [BLOCK_M.value, EPILOGUE_N.value]}
    for name, box in boxes.items():
        desc = nargs[name]
        desc.block_shape = box
        desc.layout = gl.NVMMASharedLayout.get_default_for(box, _GL_DTYPES[desc.base.dtype], cga_layout=CGA.value)
    nargs["as_desc"].block_shape = [1, BLOCK_M.value // 128, bk // 64, 2, 256]
    nargs["bs_desc"].block_shape = [1, bn // 128, bk // 64, 2, 256]
    nargs["as_desc"].layout = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=8, rank=5,
                                                   cga_layout=[[0, 1, 0, 0, 0]])
    nargs["bs_desc"].layout = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=8, rank=5,
                                                   cga_layout=[[0, 0, 0, 0, 0]])


def _configs():
    """Weight rows per tile x K step x ring depth x tile order. Snake bands of 8-32 tiles along M or N keep a band's
    operand rows in L2 (up M=8192: 32 along M, 393 us; down: 8 along N, 384 us, against 421 us with the up's order)."""
    return [triton.Config(dict(BN=bn, BK=bk, NS=ns, MINOR_DIM=minor, TILE_WIDTH=tw), num_warps=4, num_ctas=2,
                          pre_hook=_pre_hook)
            for bn, bk, ns, minor, tw in itertools.product((256, 128), (256, 128), (3, 4, 5), (0, 1), (8, 16, 32))]


@bayesian_autotune(
    _configs(),
    ["N", "K", "m_bit_length", "SIMULATE_UNFUSED"],
    n_trials=24,
    prune_configs_by={"early_config_prune": _smem_fit},
)
@gluon.jit
def svdquant_nvfp4_kernel(a_desc, b_desc, as_desc, bs_desc, d_desc, lb_desc, c_desc, Bias, AsGlobal, BsGlobal, M, N, K,
                          m_bit_length, SIMULATE_UNFUSED: gl.constexpr, BN: gl.constexpr,
                          BK: gl.constexpr, NS: gl.constexpr, MINOR_DIM: gl.constexpr, TILE_WIDTH: gl.constexpr):
    m_tiles = gl.cdiv(M, BLOCK_M)
    n_tiles = gl.cdiv(N, BN)
    a_bufs = gl.allocate_shared_memory(gl.uint8, [NS] + a_desc.block_shape, a_desc.layout)
    b_bufs = gl.allocate_shared_memory(gl.uint8, [NS] + b_desc.block_shape, b_desc.layout)
    as_bufs = gl.allocate_shared_memory(as_desc.dtype, [NS] + as_desc.block_shape, as_desc.layout)
    bs_bufs = gl.allocate_shared_memory(bs_desc.dtype, [NS] + bs_desc.block_shape, bs_desc.layout)
    d_buf = gl.allocate_shared_memory(d_desc.dtype, d_desc.block_shape, d_desc.layout)
    lb_bufs = gl.allocate_shared_memory(lb_desc.dtype, [2] + lb_desc.block_shape, lb_desc.layout)  # the two halves
    # one accumulator at BN=256 (two would leave no tensor memory for the scales and the correction)
    ACC_BUFS: gl.constexpr = 1 if BN == 256 else 2
    acc_bufs = allocate_tensor_memory(gl.float32, [ACC_BUFS, BLOCK_M, BN],
                                      TensorMemoryLayout([BLOCK_M // 2, BN], col_stride=1, cga_layout=CGA,
                                                         two_ctas=True))
    # the correction in halves of the tile: one buffer at BN=256 (all tensor memory left), two at BN=128
    low_rank = allocate_tensor_memory(gl.float32, [ACC_BUFS, BLOCK_M, BN // 2],
                                      TensorMemoryLayout([BLOCK_M // 2, BN // 2], col_stride=1, cga_layout=CGA,
                                                         two_ctas=True))
    mma_arrivals: gl.constexpr = tcgen05_mma_barrier_count([a_bufs.index(0), b_bufs.index(0), as_bufs.index(0),
                                                            bs_bufs.index(0)], multicast=True, two_ctas=True)
    lora_arrivals: gl.constexpr = tcgen05_mma_barrier_count([d_buf, lb_bufs.index(0)], multicast=True, two_ctas=True)
    ready = mbarrier.allocate_mbarrier(batch=NS, two_ctas=True)
    slot_free = mbarrier.allocate_mbarrier(batch=NS)
    lora_ready = mbarrier.allocate_mbarrier(batch=1, two_ctas=True)
    lora_free = mbarrier.allocate_mbarrier(batch=1)
    acc_ready = mbarrier.allocate_mbarrier(batch=ACC_BUFS)
    acc_free = mbarrier.allocate_mbarrier(batch=ACC_BUFS, two_ctas=True)
    low_rank_ready = mbarrier.allocate_mbarrier(batch=ACC_BUFS)
    low_rank_free = mbarrier.allocate_mbarrier(batch=ACC_BUFS, two_ctas=True)
    for i in gl.static_range(NS):
        mbarrier.init(ready.index(i), count=1)
        mbarrier.init(slot_free.index(i), count=mma_arrivals)
    mbarrier.init(lora_ready.index(0), count=1)
    mbarrier.init(lora_free.index(0), count=lora_arrivals)
    for i in gl.static_range(ACC_BUFS):
        mbarrier.init(acc_ready.index(i), count=1)
        mbarrier.init(acc_free.index(i), count=1)
    for i in gl.static_range(ACC_BUFS):
        mbarrier.init(low_rank_ready.index(i), count=lora_arrivals)
        mbarrier.init(low_rank_free.index(i), count=1)
    gl.warp_specialize([
        (_epilogue, (c_desc, acc_bufs, low_rank, acc_ready, acc_free, low_rank_ready, low_rank_free,
                     Bias, AsGlobal, BsGlobal, N, m_tiles, n_tiles, BN, MINOR_DIM, TILE_WIDTH,
                     SIMULATE_UNFUSED)),
        (_mma, (a_bufs, b_bufs, as_bufs, bs_bufs, d_buf, lb_bufs, acc_bufs, low_rank, ready, slot_free, acc_ready,
                acc_free, lora_ready, lora_free, low_rank_ready, low_rank_free, m_tiles, n_tiles, K, BN, BK, NS)),
        (_loader, (a_desc, b_desc, as_desc, bs_desc, d_desc, lb_desc, a_bufs, b_bufs, as_bufs, bs_bufs, d_buf, lb_bufs,
                   ready, slot_free, lora_ready, lora_free, m_tiles, n_tiles, K, BN, BK, NS, MINOR_DIM, TILE_WIDTH)),
    ], [1, 1], [24, 24])


def _placeholder_descriptor(t, box):
    """A descriptor over ``t`` whose box and layout ``_pre_hook`` rebinds per config. Byte-wide operands (packed E2M1
    values, E4M3 scales) take an unswizzled placeholder layout."""
    layout = (gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=8, rank=len(box)) if t.element_size() == 1
              else gl.NVMMASharedLayout.get_default_for(box, _GL_DTYPES[t.dtype]))
    return TensorDescriptor.from_tensor(t, box, layout)


@compile_time_only_triton_op(add_op_namespace_prefix("nvfp4_svdquant_matmul_gluon"), opaque=True)
def nvfp4_svdquant_matmul_gluon(
    A: torch.Tensor,
    As: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    lora_input: torch.Tensor,
    lora_b: torch.Tensor,
    a_global_scale: torch.Tensor | None = None,
    b_global_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.bfloat16,
    simulate_unfused: bool = False,
) -> List[torch.Tensor]:
    """``A @ B.T * g_a * g_b + bias + lora_input @ lora_b.T`` on the two-CTA kernel, from SVDQuant's prepared
    activations: packed E2M1 ``A`` (M, K // 2) with SWIZZLE_32_4_4 E4M3 scales ``As``, the NVFP4 weight ``B``
    (N, K // 2) with swizzled ``Bs``, and the ``(M, rank)`` down projection ``lora_input``. Per-tensor globals."""
    M, N = A.shape[0], B.shape[0]
    K = A.shape[1] * 2
    C = A.new_empty(M, N, dtype=output_dtype)
    if launches_skipped():  # an opaque op's fake impl: descriptors need real pointers
        return [C]
    a_desc = _placeholder_descriptor(A.view(torch.uint8), [1, 16])
    b_desc = _placeholder_descriptor(B.view(torch.uint8), [1, 16])
    as_desc = _placeholder_descriptor(As, [1, 1, 1, 2, 256])  # SWIZZLE_32_4_4 (1, row blocks, K // 64, 2, 256)
    bs_desc = _placeholder_descriptor(Bs, [1, 1, 1, 2, 256])
    d_desc = _placeholder_descriptor(lora_input, [1, lora_input.shape[1]])
    lb_desc = _placeholder_descriptor(lora_b, [1, lora_b.shape[1]])
    c_desc = _placeholder_descriptor(C, [1, 8])
    with device_context(A.device):
        compile_time_only_triton_wrap(svdquant_nvfp4_kernel)[
            lambda meta: (min(triton.cdiv(M, BLOCK_M.value) * triton.cdiv(N, meta["BN"]), sm_count(A.device.index) // 2),)
        ](
            a_desc, b_desc, as_desc, bs_desc, d_desc, lb_desc, c_desc, bias, a_global_scale, b_global_scale, M, N, K,
            int(M).bit_length(), SIMULATE_UNFUSED=simulate_unfused,
        )
    return [C]
