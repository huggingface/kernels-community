"""Compare the matrix-multiplication tutorial's K tiles and load masks on sm_80.

The default mode compiles for sm_80 without a GPU. Run with --timing on an
exclusive A100 for an eager and CUDA-graph A/B with cold weights.
"""

import argparse
from statistics import median

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def matmul(A, B, C, M, N, K, stride_a, stride_b, stride_c,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, MASK_K: tl.constexpr):
    # Compare both kernels against the same row-major A and B, computing A @ B.T.
    tile = tl.program_id(0)
    tiles_m, tiles_n = tl.cdiv(M, BM), tl.cdiv(N, BN)
    grouped = 8 * tiles_n
    first_m = tile // grouped * 8
    extent_m = tl.minimum(tiles_m - first_m, 8)
    m = first_m + tile % grouped % extent_m
    n = tile % grouped // extent_m
    tl.assume(m >= 0)
    tl.assume(n >= 0)
    tl.assume(stride_a > 0)
    tl.assume(stride_b > 0)
    tl.assume(stride_c > 0)
    rows = m * BM + tl.arange(0, BM)
    cols = n * BN + tl.arange(0, BN)
    reduction = tl.arange(0, BK)
    a = A + (rows % M)[:, None] * stride_a + reduction[None, :]
    b = B + (cols % N)[None, :] * stride_b + reduction[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for step in range(tl.cdiv(K, BK)):
        if MASK_K:
            remaining = K - step * BK
            av = tl.load(a, reduction[None, :] < remaining, 0)
            bv = tl.load(b, reduction[:, None] < remaining, 0)
        else:
            av = tl.load(a)
            bv = tl.load(b)
        acc = tl.dot(av, bv, acc)
        a += BK
        b += BK
    out = C + rows[:, None] * stride_c + cols[None, :]
    tl.store(out, acc.to(C.dtype.element_ty), (rows[:, None] < M) & (cols[None, :] < N))


# Match the tile for the mask A/B, then keep output geometry fixed while changing the K tile.
CASES = (
    (128, 256, 64, 3, 8, True),
    (128, 256, 64, 3, 8, False),
    (128, 128, 64, 4, 4, False),
    (128, 128, 32, 4, 4, False),
    (32, 64, 32, 5, 2, False),
)


def compile_sm80(config):
    bm, bn, bk, stages, warps, mask = config
    constants = dict(BM=bm, BN=bn, BK=bk, MASK_K=mask)
    signature = {
        name: "constexpr" if name in constants else "*bf16" if name in ("A", "B", "C") else "i32"
        for name in matmul.arg_names
    }
    attrs = {(i,): [["tt.divisibility", 16]] for i, name in enumerate(matmul.arg_names) if name not in constants}
    return triton.compile(
        ASTSource(matmul, signature, constexprs=constants, attrs=attrs),
        target=GPUTarget("cuda", 80, 32),
        options={"num_stages": stages, "num_warps": warps},
    )


def time_cases(m, n=4096, k=4096):
    if torch.cuda.get_device_capability() != (8, 0):
        raise RuntimeError("the timing comparison requires sm_80")
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
    c = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    ref = (a.float() @ b.float().T).to(c.dtype)
    cold = torch.empty(512 * 1024**2, device="cuda", dtype=torch.int8)

    def launch(config):
        bm, bn, bk, stages, warps, mask = config
        assert mask or k % bk == 0
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        return matmul[grid](a, b, c, m, n, k, k, k, n, bm, bn, bk, mask, num_stages=stages, num_warps=warps)

    graphs = {}
    for cfg in CASES:
        compiled = launch(cfg)
        torch.testing.assert_close(c, ref, rtol=1e-2, atol=2e-2)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch(cfg)
        graphs[cfg] = graph
        print(f"{torch.cuda.get_device_name()} M={m} {cfg}: registers={compiled.n_regs}, spills={compiled.n_spills}")
    timings = {cfg: ([], []) for cfg in CASES}
    for _ in range(31):
        for cfg in CASES:
            for mode in (0, 1):
                cold.zero_()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                if mode == 0:
                    launch(cfg)
                else:
                    graphs[cfg].replay()
                end.record()
                end.synchronize()
                timings[cfg][mode].append(start.elapsed_time(end) * 1000)
    for cfg, (eager, graph) in timings.items():
        print(f"{torch.cuda.get_device_name()} M={m} {cfg}: eager={median(eager):.2f} us, graph={median(graph):.2f} us")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    if args.timing:
        torch.manual_seed(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        for tokens in (16, 256, 4096):
            time_cases(tokens)
    else:
        for config in CASES:
            kernel = compile_sm80(config)
            ptx = kernel.asm["ptx"]
            print(
                f"sm_80 {config}: shared={kernel.metadata.shared}, "
                f"cp.async={ptx.count('cp.async.')}, mma.sync={ptx.count('mma.sync.')}"
            )
