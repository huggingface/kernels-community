"""Pipelined Gluon K loop linked into the dense Triton GEMM."""

from functools import cached_property
from hashlib import sha256
from inspect import getsource
from pathlib import Path

import torch

from triton import jit
from triton import language as tl
from triton._C.libtriton import ir, passes
from triton.compiler.compiler import ASTSource, make_backend
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    mbarrier,
    tcgen05_mma,
)
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared
from triton.runtime._allocation import NullAllocator, _allocator
from triton.runtime.cache import get_cache_manager
from triton.runtime.jit import JITFunction

from . import ttgir
from .clustered_dense import loop_module_cluster


@gluon.jit
def _prefetch(a, b, a_ring, b_ring, slot, step, steps, BK: gl.constexpr):
    copy = step < steps
    async_copy.async_load(a_ring.index(slot), a + step * BK, mask=copy)
    async_copy.async_load(b_ring.index(slot), b + step * BK, mask=copy)
    async_copy.commit_group()


@gluon.jit(noinline=True)
def gluon_loop(A, B, pid_m, pid_n, M, N, K, BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, SLOTS: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    rows = (pid_m * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, layout))) % M
    cols = (pid_n * BN + gl.arange(0, BN, layout=gl.SliceLayout(1, layout))) % N
    kk = gl.arange(0, BK, layout=gl.SliceLayout(0, layout))
    a = A + rows[:, None] * K + kk[None, :]
    b = B + cols[:, None] * K + kk[None, :]
    steps = K // BK
    if BM >= 64:
        a_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BK], A.dtype.element_ty)
        b_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BN, BK], B.dtype.element_ty)
        a_ring = gl.allocate_shared_memory(A.dtype.element_ty, (SLOTS, BM, BK), a_layout)
        b_ring = gl.allocate_shared_memory(B.dtype.element_ty, (SLOTS, BN, BK), b_layout)
        tmem_layout: gl.constexpr = TensorMemoryLayout([BM, BN], col_stride=1)
        acc = allocate_tensor_memory(gl.float32, (BM, BN), tmem_layout)
        done = mbarrier.allocate_mbarrier()
        mbarrier.init(done, count=1)
        for step in gl.static_range(SLOTS - 1):
            _prefetch(a, b, a_ring, b_ring, step, step, steps, BK)
        for step in range(steps):
            future = step + SLOTS - 1
            _prefetch(a, b, a_ring, b_ring, future % SLOTS, future, steps, BK)
            async_copy.wait_group(SLOTS - 1)
            fence_async_shared()
            slot = step % SLOTS
            tcgen05_mma(
                a_ring.index(slot), b_ring.index(slot).permute((1, 0)), acc, use_acc=step != 0, mbarriers=[done]
            )
            # The next iteration can reuse this slot and the epilogue reads tensor memory after the final step.
            mbarrier.wait(done, step & 1)
        mbarrier.invalidate(done)
        async_copy.wait_group(0)
        return acc.load()
    else:
        smem: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8, [1, 0])
        mma: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[1, 4], instr_shape=[16, 8])
        lhs: gl.constexpr = gl.DotOperandLayout(0, mma, 2)
        rhs: gl.constexpr = gl.DotOperandLayout(1, mma, 2)
        a_ring = gl.allocate_shared_memory(A.dtype.element_ty, (SLOTS, BM, BK), smem)
        b_ring = gl.allocate_shared_memory(B.dtype.element_ty, (SLOTS, BN, BK), smem)
        acc = gl.zeros((BM, BN), gl.float32, mma)
        for step in gl.static_range(SLOTS):
            _prefetch(a, b, a_ring, b_ring, step, step, steps, BK)
        for step in range(steps):
            slot = step % SLOTS
            async_copy.wait_group(SLOTS - 1)
            av = a_ring.index(slot).load(lhs)
            bv = b_ring.index(slot).permute((1, 0)).load(rhs)
            _prefetch(a, b, a_ring, b_ring, slot, step + SLOTS, steps, BK)
            acc = mma_v2(av, bv, acc)
        async_copy.wait_group(0)
        return acc


@gluon.jit
def _loop_module(A, B, Out, M, N, K, BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, SLOTS: gl.constexpr):
    acc = gluon_loop(A, B, gl.program_id(0), gl.program_id(1), M, N, K, BM, BN, BK, SLOTS)
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    row = gl.arange(0, BM, layout=gl.SliceLayout(1, layout))
    col = gl.arange(0, BN, layout=gl.SliceLayout(0, layout))
    gl.store(Out + row[:, None] * BN + col[None, :], gl.convert_layout(acc, layout))


@jit(noinline=True)
def loop_stub(A, B, pid_m, pid_n, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Keep the same typed boundary as the donor until the TTGIR linker replaces this body.
    rows = (pid_m * BM + tl.arange(0, BM)) % M
    cols = (pid_n * BN + tl.arange(0, BN)) % N
    kk = tl.arange(0, BK)
    a = A + rows[:, None] * K + kk[None, :]
    b = B + kk[:, None] + cols[None, :] * K
    acc = tl.zeros((BM, BN), tl.float32)
    for step in range(K // BK):
        acc = tl.dot(tl.load(a + step * BK), tl.load(b + step * BK), acc)
    return acc


class LinkedDenseSource(ASTSource):
    """Give the compiler a linked TTGIR module at its LLVM lowering stage."""

    def __init__(self, fn, signature, constexprs=None, attrs=None):
        super().__init__(fn, signature, constexprs, attrs)
        option = (fn.arg_names.index("GLUON_K_LOOP"),)
        self.use_gluon = bool(self.constants.get(option))
        if self.use_gluon:
            self.ext = "llir"

    def make_ir(self, target, options, codegen_fns, module_map, context):
        host = super().make_ir(target, options, codegen_fns, module_map, context)
        if not self.use_gluon:
            return host

        backend = make_backend(target)
        capability = int(options.arch.removeprefix("sm").removesuffix("a"))
        meta = {}
        host = backend.make_ttir(host, meta, options, capability)
        host = backend.make_ttgir(host, meta, options, capability)

        names = self.fn.arg_names
        tile = {f"B{axis}": self.constants[(names.index(f"BLOCK_SIZE_{axis}"),)] for axis in "MNK"}
        constants = {**tile, "SLOTS": options.num_stages - (tile["BM"] < 64)}
        donor_module = loop_module_cluster if options.num_ctas == 2 else _loop_module
        donor_names = donor_module.arg_names
        signature = {"A": self.signature["A"], "B": self.signature["B"], "Out": "*fp32"}
        attrs = {(0,): self.attrs.get((names.index("A"),), []), (1,): self.attrs.get((names.index("B"),), [])}
        for dim in "MNK":
            idx = (names.index(dim),)
            if idx in self.constants:
                constants[dim] = self.constants[idx]
            else:
                signature[dim] = self.signature[dim]
                attrs[(donor_names.index(dim),)] = self.attrs.get(idx, [])
        signature.update(dict.fromkeys(constants, "constexpr"))
        signature = {name: signature[name] for name in donor_names}
        donor = GluonASTSource(donor_module, signature, constexprs=constants, attrs=attrs)
        module = donor.make_ir(target, options, codegen_fns, module_map, context)
        module = backend.gluon_to_ttgir(module, {}, options, capability)
        donor_name = "gluon_loop_cluster" if options.num_ctas == 2 else "gluon_loop"
        linked = ttgir.linked_module(str(host), str(module), donor_name)
        cache = get_cache_manager(sha256(linked.encode()).hexdigest())
        path = cache.put(linked, "dense_linked.ttgir")
        result = ir.parse_mlir_module(path, context)
        result.context = context
        pm = ir.pass_manager(context)
        passes.gluon.add_inliner(pm)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        pm.run(result, "link_dense_k_loop")
        return result


class DenseLoopJITFunction(JITFunction):
    @cached_property
    def _linker_key(self):
        source = getsource(LinkedDenseSource) + Path(ttgir.__file__).read_text()
        return sha256(source.encode()).hexdigest() + _loop_module.cache_key + loop_module_cluster.cache_key

    @property
    def cache_key(self):
        return super().cache_key + self._linker_key

    def run(self, *args, **kwargs):
        if not kwargs.get("GLUON_K_LOOP"):
            return super().run(*args, **kwargs)

        # The donors take pointers, so omit the full kernel's unused host descriptors.
        args = list(args)
        for name in ("ADescriptor", "BDescriptor"):
            index = self.arg_names.index(name)
            if index < len(args):
                args[index] = None
            else:
                kwargs[name] = None

        if kwargs.get("num_ctas", 1) == 1 or not isinstance(_allocator.get(), NullAllocator):
            return super().run(*args, **kwargs)

        # Device-built TMA maps need 256 scratch bytes per CTA. A caller-provided allocator takes precedence.
        if kwargs.get("warmup"):
            return super().run(*args, **kwargs)

        device = args[0].device if args else kwargs["A"].device

        def allocate(size, align, stream):
            return torch.empty(size, dtype=torch.int8, device=device)

        token = _allocator.set(allocate)
        try:
            return super().run(*args, **kwargs)
        finally:
            _allocator.reset(token)

    def create_binder(self):
        result = super().create_binder()
        self.ASTSource = LinkedDenseSource
        return result
