"""Measure the dense Triton GEMM with and without its linked Gluon K loop.

Set LOCAL_KERNELS to a build containing the linked loop. Pass --timing on
an exclusive B200 to measure eager launches and CUDA graphs with cold weights.
"""

import argparse
from pathlib import Path
from statistics import median

import torch
import triton
from kernels import get_kernel


kernel = get_kernel("kernels-community/finegrained-kernels", version=0)
tuner = kernel._private_for_testing.matmul.full_precision_matmul_2d_kernel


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

def probe(m, bm, bn, artifacts, timing):
    n, k, bk, stages = 4096, 4096, 64, 3
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
    baseline, linked = (torch.empty((m, n), device="cuda", dtype=torch.bfloat16) for _ in range(2))
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))

    def launch(out, use_gluon):
        return tuner.fn[grid](
            a, None, b, None, out, None, m, n, k, m.bit_length(),
            k, 1, 1, k, n, 1, 0, 0, bm, bn, bk,
            GLUON_K_LOOP=use_gluon, LINKED_K_LOOP_INPUTS=True,
            num_warps=4, num_stages=stages, enable_fp_fusion=True,
        )

    ref = (a.float() @ b.float().T).to(baseline.dtype)
    kernels = {"triton": launch(baseline, False), "linked_gluon": launch(linked, True)}
    for out in (baseline, linked):
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(linked, baseline, rtol=1e-2, atol=2e-2)
    device = torch.cuda.get_device_name()
    label = f"{device} M={m} tile={bm}x{bn}x{bk}"
    for name, compiled in kernels.items():
        ptx = compiled.asm["ptx"]
        (artifacts / f"{m}_{bm}_{bn}_{name}.ptx").write_text(ptx)
        print(
            f"{label} {name}: registers={compiled.n_regs} spills={compiled.n_spills} "
            f"shared={compiled.metadata.shared} cp.async={ptx.count('cp.async.')} "
            f"mma.sync={ptx.count('mma.sync.')} tcgen05={ptx.count('tcgen05.mma.')}",
            flush=True,
        )
    if timing:
        arms = {"triton": lambda: launch(baseline, False), "linked_gluon": lambda: launch(linked, True)}
        for name, (eager, graph) in cold_times(arms).items():
            print(f"{label} {name}: eager={eager:.2f} us graph={graph:.2f} us", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    for tokens in (16, 256, 4096):
        probe(tokens, 32, 64, args.artifacts, args.timing)
        probe(tokens, 128, 128, args.artifacts, args.timing)
