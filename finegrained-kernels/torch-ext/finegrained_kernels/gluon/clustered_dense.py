"""A two-CTA warp-specialized K loop for the linked dense proof."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    mbarrier,
    tcgen05_commit,
    tcgen05_mma,
    tcgen05_mma_barrier_count,
    tma,
)


@gluon.jit
def _load(ad, bd, a_slots, b_slots, ready, free, m, n, K, BK: gl.constexpr, SLOTS: gl.constexpr):
    bytes_per_cta: gl.constexpr = ad.nbytes_per_cta + bd.nbytes_per_cta
    for step in range(gl.cdiv(K, BK)):
        slot = step % SLOTS
        mbarrier.wait(free.index(slot), ((step // SLOTS) & 1) ^ 1, pred=step >= SLOTS)
        bar = ready.index(slot)
        mbarrier.expect(bar, bytes_per_cta)
        tma.async_load(ad, [m, step * BK], bar, a_slots.index(slot), multicast=True)
        tma.async_load(bd, [n, step * BK], bar, b_slots.index(slot), multicast=True)


@gluon.jit
def _multiply(a_slots, b_slots, ready, free, acc, done, K, BK: gl.constexpr, SLOTS: gl.constexpr):
    for step in range(gl.cdiv(K, BK)):
        slot = step % SLOTS
        mbarrier.wait(ready.index(slot), (step // SLOTS) & 1)
        tcgen05_mma(
            a_slots.index(slot), b_slots.index(slot).permute((1, 0)), acc,
            use_acc=step > 0, multicast=True, mbarriers=[free.index(slot)],
        )
    tcgen05_commit(done, descs=[a_slots.index(0), b_slots.index(0)])


@gluon.jit
def _load_acc(acc, done):
    mbarrier.wait(done, 0)
    return acc.load()


@gluon.jit(noinline=True)
def gluon_loop_cluster(
    A, B, pid_m, pid_n, M, N, K,
    BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, SLOTS: gl.constexpr,
):
    CGA: gl.constexpr = ((1, 0),)
    a_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BK], A.dtype.element_ty, cga_layout=CGA)
    b_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BN, BK], B.dtype.element_ty, cga_layout=CGA)
    ad = tma.make_tensor_descriptor(A, [M, K], [K, 1], [BM, BK], a_layout)
    bd = tma.make_tensor_descriptor(B, [N, K], [K, 1], [BN, BK], b_layout)
    a_slots = gl.allocate_shared_memory(ad.dtype, (SLOTS, BM, BK), ad.layout)
    b_slots = gl.allocate_shared_memory(bd.dtype, (SLOTS, BN, BK), bd.layout)
    tmem: gl.constexpr = TensorMemoryLayout([BM // 2, BN], col_stride=1, cga_layout=CGA, two_ctas=True)
    acc = allocate_tensor_memory(gl.float32, (BM, BN), tmem)
    ready = mbarrier.allocate_mbarrier(batch=SLOTS, two_ctas=True)
    free = mbarrier.allocate_mbarrier(batch=SLOTS)
    done = mbarrier.allocate_mbarrier()
    arrivals: gl.constexpr = tcgen05_mma_barrier_count(
        [a_slots.index(0), b_slots.index(0)], multicast=True, two_ctas=True
    )
    for i in gl.static_range(SLOTS):
        mbarrier.init(ready.index(i), count=1)
        mbarrier.init(free.index(i), count=arrivals)
    mbarrier.init(done, count=arrivals)
    return gl.warp_specialize(
        [
            (_load_acc, (acc, done)),
            (_load, (ad, bd, a_slots, b_slots, ready, free, pid_m * BM, pid_n * BN, K, BK, SLOTS)),
            (_multiply, (a_slots, b_slots, ready, free, acc, done, K, BK, SLOTS)),
        ],
        [1, 1],
        [24, 24],
    )


@gluon.jit
def loop_module_cluster(A, B, Out, M, N, K, BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, SLOTS: gl.constexpr):
    output = gluon_loop_cluster(A, B, gl.program_id(0), gl.program_id(1), M, N, K, BM, BN, BK, SLOTS)
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0], cga_layout=((1, 0),))
    rows = gl.arange(0, BM, layout=gl.SliceLayout(1, layout))
    cols = gl.arange(0, BN, layout=gl.SliceLayout(0, layout))
    gl.store(Out + rows[:, None] * BN + cols[None, :], gl.convert_layout(output, layout))
