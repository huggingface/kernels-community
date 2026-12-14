"""Compare a TTGIR-linked Gluon K loop with the stack's dense BF16 tile on B200.

Set LOCAL_KERNELS to the staged finegrained-kernels build and use an exclusive GPU
for --timing. The linked arm is a compiler experiment in this process.
"""

import argparse
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl
from triton import knobs
from triton._C.libtriton import ir
from triton.experimental import gluon as gl
from triton.experimental.gluon import language as glx
from triton.experimental.gluon.language.nvidia.ampere import mma_v2
from kernels import get_kernel
from dense_gluon_ttgir import linked_module

kernel = get_kernel("kernels-community/finegrained-kernels", version=0)
stack = kernel._private_for_testing.matmul.full_precision_matmul_2d_kernel
store_masked = kernel._private_for_testing.epilogue.store_masked

@gl.jit(noinline=True)
def gluon_loop(A, B, m, n, M, N, K, BM: glx.constexpr, BN: glx.constexpr, BK: glx.constexpr):
    layout: glx.constexpr = glx.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    mma: glx.constexpr = glx.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[2, 2], instr_shape=[16, 8])
    lhs: glx.constexpr = glx.DotOperandLayout(0, mma, 2)
    rhs: glx.constexpr = glx.DotOperandLayout(1, mma, 2)
    rows = (m * BM + glx.arange(0, BM, layout=glx.SliceLayout(1, layout))) % M
    cols = (n * BN + glx.arange(0, BN, layout=glx.SliceLayout(1, layout))) % N
    kk = glx.arange(0, BK, layout=glx.SliceLayout(0, layout))
    a = A + rows[:, None] * K + kk[None, :]
    b = B + cols[:, None] * K + kk[None, :]
    acc = glx.zeros((BM, BN), glx.float32, mma)
    for k in range(K // BK):
        av = glx.convert_layout(glx.load(a + k * BK), lhs)
        bv = glx.convert_layout(glx.load(b + k * BK).T, rhs)
        acc = mma_v2(av, bv, acc)
    return acc

@gl.jit
def donor(A, B, C, M, N, K, BM: glx.constexpr, BN: glx.constexpr, BK: glx.constexpr):
    m, n = glx.program_id(0), glx.program_id(1)
    acc = gluon_loop(A, B, m, n, M, N, K, BM, BN, BK)
    layout: glx.constexpr = glx.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    rows = glx.arange(0, BM, layout=glx.SliceLayout(1, layout))
    cols = glx.arange(0, BN, layout=glx.SliceLayout(0, layout))
    glx.store(C + rows[:, None] * N + cols[None, :], glx.convert_layout(acc, layout))

@triton.jit(noinline=True)
def loop_stub(A, B, m, n, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    r = (m * BM + tl.arange(0, BM)) % M
    c = (n * BN + tl.arange(0, BN)) % N
    k = tl.arange(0, BK)
    a = A + r[:, None] * K + k[None, :]
    b = B + c[:, None] * K + k[None, :]
    acc = tl.full((BM, BN), 0, tl.float32)
    for i in range(K // BK):
        acc = tl.dot(tl.load(a + i * BK), tl.load(b + i * BK).T, acc)
    return acc

@triton.jit
def host(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, LINK: tl.constexpr):
    # LINK specializes the JIT cache key because the TTGIR hook rewrites only the linked arm.
    m, n = tl.program_id(0), tl.program_id(1)
    out = loop_stub(A, B, m, n, M, N, K, BM, BN, BK)
    store_masked(C, out, m, n, M, N, N, 1, BM, BN)

def launch_stack(a, b, c, bm, bn, bk, stages, grid, warmup=False):
    m, k = a.shape
    n = b.shape[0]
    return stack.fn.run(
        a, None, b, None, c, None, None,
        m, n, k, m.bit_length(), k, 1, 1, k, n, 1, 0, 0, 0, 0,
        bm, bn, bk, num_warps=4, num_stages=stages, grid=grid, warmup=warmup,
    )

def cold_times(arms, repeats=41):
    flush = torch.empty(512 * 1024**2, device="cuda", dtype=torch.int8)
    graphs = {}
    for name, launch in arms.items():
        launch()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
        graphs[name] = graph
    stats = {name: [[], []] for name in arms}
    for _ in range(repeats):
        for name, launch in arms.items():
            for i, run in enumerate((launch, graphs[name].replay)):
                flush.zero_()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                run()
                end.record()
                end.synchronize()
                stats[name][i].append(start.elapsed_time(end) * 1000)
    return {name: tuple(median(mode) for mode in times) for name, times in stats.items()}

def probe(m, artifacts, timing):
    n, k = 4096, 4096
    bm, bn, bk = 32, 64, 64
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
    c = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    plain_out, linked_out = torch.empty_like(c), torch.empty_like(c)
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    opts = dict(num_warps=4, num_stages=3)
    donor_kernel = donor.warmup(a, b, c, m, n, k, bm, bn, bk, grid=(1,), **opts)

    def hook(*args):
        if not args:
            return "dense_gluon_link_v1", donor_kernel.hash
        _, stages, _, _, _ = args
        ttgir = stages["ttgir"]

        def link(src, metadata):
            mod = ttgir(src, metadata)
            if "loop_stub" not in str(mod):
                return mod
            path = artifacts / f"{m}_linked.ttgir"
            path.write_text(linked_module(str(mod), donor_kernel.asm["ttgir"]))
            result = ir.parse_mlir_module(str(path), mod.context)
            result.context = mod.context
            return result

        stages["ttgir"] = link

    def run_stack():
        return launch_stack(a, b, c, bm, bn, bk, 3, grid)

    def run_plain():
        return host[grid](a, b, plain_out, m, n, k, bm, bn, bk, False, **opts)

    def run_linked():
        return host[grid](a, b, linked_out, m, n, k, bm, bn, bk, True, **opts)

    base, plain = run_stack(), run_plain()
    previous_hook = knobs.runtime.add_stages_inspection_hook
    knobs.runtime.add_stages_inspection_hook = hook
    try:
        combined = run_linked()
        torch.cuda.synchronize()
        reference = (a.float() @ b.float().T).to(c.dtype)
        for out in (c, plain_out, linked_out):
            torch.testing.assert_close(out, reference, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(linked_out, c, rtol=1e-2, atol=2e-2)
        device = torch.cuda.get_device_name()
        for name, compiled in (("stack", base), ("triton_call", plain), ("gluon_link", combined)):
            ptx = compiled.asm["ptx"]
            (artifacts / f"{m}_{name}.ptx").write_text(ptx)
            print(
                f"{device} M={m} {name}: registers={compiled.n_regs} spills={compiled.n_spills} "
                f"shared={compiled.metadata.shared} cp.async={ptx.count('cp.async.')} "
                f"mma.sync={ptx.count('mma.sync.')}",
                flush=True,
            )
        if timing:
            arms = {"stack": run_stack, "triton_call": run_plain, "gluon_link": run_linked}
            for name, (eager, graph) in cold_times(arms).items():
                print(f"{device} M={m} {name}: eager={eager:.2f} us graph={graph:.2f} us", flush=True)
    finally:
        knobs.runtime.add_stages_inspection_hook = previous_hook


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    for tokens in (16, 256, 4096):
        probe(tokens, args.artifacts, args.timing)
