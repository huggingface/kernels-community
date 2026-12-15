"""Capture public GEMM launches and verify their compiled shared-memory allocations."""

import math
import re
from collections import Counter, defaultdict
from itertools import product
from typing import NamedTuple
from unittest.mock import patch

import torch
from triton import knobs
from triton._C.libtriton import ir, nvidia, passes
from triton.backends.nvidia.compiler import get_ptx_version_from_options
from triton.compiler import ASTSource, make_backend
from triton.runtime.driver import driver
from triton.runtime.jit import create_function_from_signature

from utils import finegrained_kernels, internals, sweep_configs


dense = internals.pruning.dense
shared = internals.pruning.shared
tensor_kernel = internals.matmul.w8a8_tensor_dynamic_fp8_matmul_kernel
EPILOGUES = tuple(product((False, True), (False, True), (torch.bfloat16, torch.float32)))


class CaptureLaunch(Exception):
    pass


class Allocation(NamedTuple):
    shared: int
    tmem: int
    ttgir: str


def capture_launch(kernel, op, *args, **kwargs):
    launch = {}

    def capture(configs, named_args, **launch_kwargs):
        launch.update(kernel.launch_snapshot({**named_args, **launch_kwargs}))
        raise CaptureLaunch

    with patch.object(kernel, "cache", {}), patch.object(kernel, "early_config_prune", capture):
        try:
            op(*args, **kwargs)
        except CaptureLaunch:
            pass
        else:
            raise AssertionError(f"{kernel.fn_name} did not reach its pruner")
    launch.pop("grid")
    launch.pop("warmup")
    return launch


def tensor_launch(gate, with_bias, dtype, *, m=256, n=1024, k=2048, weight_layout="row_major", row_padding=0):
    rows = n * (2 if gate else 1)
    a = torch.empty((math.ceil(m / 128) * 128, k + row_padding), device="cuda", dtype=torch.float8_e4m3fn)[:m, :k]
    if weight_layout == "transposed":
        b = torch.empty((k, rows), device="cuda", dtype=torch.float8_e4m3fn).T
    elif weight_layout == "offset":
        b = torch.empty(rows * k + 1, device="cuda", dtype=torch.float8_e4m3fn)[1:].view(rows, k)
    else:
        b = torch.empty((rows, k), device="cuda", dtype=torch.float8_e4m3fn)
    a_scale = torch.ones(m, device="cuda")
    b_scale = torch.ones((rows, 1), device="cuda")
    bias = torch.zeros(rows, device="cuda", dtype=torch.bfloat16) if with_bias else None
    with patch.object(internals.matmul.w8a8_tensor_dynamic_fp8_matmul.paths, "forced", "triton"):
        return capture_launch(
            tensor_kernel, finegrained_kernels.matmul_2d, a, b, a_scale, b_scale,
            gate=gate, bias=bias, output_dtype=dtype,
        )


def configs_without_shared_memory_pruning(kernel, launch):
    """Keep production geometry and tensor-memory filters on during the allocation audit."""
    with patch.object(shared, "sm_shared_memory_limit", return_value=float("inf")):
        configs = kernel.early_config_prune(kernel.configs, launch)
    return sweep_configs(configs)


def allocation_cases(configs, launch, model, limit=None):
    """Take two tiles per lowering, covering the allocation range or the fit boundary."""
    cases = defaultdict(list)
    for config in configs:
        meta = config.kwargs
        bm = shared.config_dim(config, launch, "BLOCK_SIZE_M")
        bn = shared.config_dim(config, launch, "BLOCK_SIZE_N")
        m_side = shared.weight_rows(launch, bn) if meta.get("SWAP_AB") else bm
        mma = shared.tcgen05_dot(m_side, config.num_warps)
        choices = tuple((name, value) for name, value in sorted(meta.items()) if type(value) not in (int, float))
        split = (meta.get("K_SLICES", 1) > 1, meta.get("SPLIT_K", 1) > 1)
        size = model(config, launch)
        cases[choices, mma, config.num_ctas, split].append((size, config))

    for tiles in cases.values():
        smallest = min(tiles, key=lambda tile: tile[0])
        largest = max(tiles, key=lambda tile: tile[0])
        if limit is not None:
            smallest = max((tile for tile in tiles if tile[0] <= limit), key=lambda tile: tile[0], default=smallest)
            largest = min((tile for tile in tiles if tile[0] > limit), key=lambda tile: tile[0], default=largest)
        yield smallest[1]
        if smallest[1] is not largest[1]:
            yield largest[1]


def config_args(kernel, config, launch):
    full = {**kernel.launch_snapshot(launch), **config.all_kwargs()}
    if config.pre_hook:
        config.pre_hook(full)
    return full


def compile_config(kernel, config, launch):
    return kernel.fn.run(**config_args(kernel, config, launch), grid=(1,), warmup=True)


def allocate_config(kernel, config, launch, *, target=None):
    """Run the CUDA allocation passes and return annotated TTGIR and resource totals."""
    full = config_args(kernel, config, launch)
    fn = kernel.fn
    target = target or driver.active.get_current_target()
    backend = make_backend(target)
    full["debug"] = full.get("debug", fn.debug) or knobs.runtime.debug
    full["instrumentation_mode"] = knobs.compilation.instrumentation_mode
    if hasattr(knobs.compilation, "fpsan_homomorphic_casts"):
        full["fpsan_homomorphic_casts"] = knobs.compilation.fpsan_homomorphic_casts
    binder = create_function_from_signature(fn.signature, fn.params, backend)
    bound_args, specialization, options = binder(**full)
    options, signature, constants, attrs = fn._pack_args(backend, full, bound_args, specialization, options)
    src = ASTSource(fn, signature, constants, attrs)
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    mod = src.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(), ctx)
    metadata = {}
    stages = {}
    backend.add_stages(stages, options, src.language)
    for name, stage in stages.items():
        if name == "llir":
            break
        mod = stage(mod, metadata)

    # Follow the CUDA backend through the allocation passes and the later
    # barrier passes that can still change the shared-memory total.
    arch = target.arch
    ptx = get_ptx_version_from_options(options, arch)
    pm = ir.pass_manager(mod.context)
    instrumentation = options.instrumentation_mode
    consan = "consan" in instrumentation
    if "gsan" in instrumentation:
        passes.ttgpuir.add_global_sanitizer(pm)
    passes.ttgpuir.add_combine_tensor_select_and_if(pm)
    if shared.is_triton_greater_or_equal("3.8"):
        passes.ttgpuir.add_allocate_warp_groups(pm, consan)
    else:
        passes.ttgpuir.add_allocate_warp_groups(pm)
    passes.convert.add_scf_to_cf(pm)
    passes.gluon.add_inliner(pm)
    if consan and shared.is_triton_greater_or_equal("3.8"):
        passes.ttgpuir.add_prepare_consan_captures(pm, "nvidia")
    nvidia.passes.ttgpuir.add_allocate_shared_memory_nv(pm, arch, ptx)
    nvidia.passes.ttnvgpuir.add_allocate_tensor_memory(pm)
    if not shared.is_triton_greater_or_equal("3.9"):
        nvidia.passes.ttnvgpuir.add_check_matmul_two_cta(pm)
    nvidia.passes.ttnvgpuir.add_proxy_fence_insertion(pm, arch)
    if shared.is_triton_greater_or_equal("3.8"):
        nvidia.passes.ttnvgpuir.add_tmem_barrier_insertion(pm)
    if shared.is_triton_greater_or_equal("3.9"):
        nvidia.passes.ttgpuir.add_membar(pm, arch, ptx)
        nvidia.passes.ttnvgpuir.add_tmem_wait_insertion(pm)
        nvidia.passes.ttnvgpuir.add_cluster_barrier_mbar_allocator(pm)
        if options.min_shared_mem is not None:
            nvidia.passes.ttgpuir.add_set_minimum_shared_memory(pm, options.min_shared_mem)
    pm.run(mod, "gemm_allocation")
    return Allocation(mod.get_int_attr("ttg.shared") or 0, mod.get_int_attr("ttg.tensor_memory_size") or 0, str(mod))


def assert_compiled_shared_limit(kernel, launch, model):
    limit = shared.sm_shared_memory_limit()
    configs = configs_without_shared_memory_pruning(kernel, launch)
    sampled = list(allocation_cases(configs, launch, model, limit))
    kept = {repr(config) for config in kernel.early_config_prune(kernel.configs, launch)}
    assert sampled
    for config in sampled:
        actual = allocate_config(kernel, config, launch).shared
        predicted = model(config, launch)
        assert predicted == actual, (str(config), predicted, actual)
        assert (repr(config) in kept) == (actual <= limit), str(config)


def measure_tensor_shared(config, launch):
    compiled = allocate_config(tensor_kernel, config, launch)
    rings, barriers = dense.tensor_2d_buffers(config, launch)
    assert_shared_allocations(compiled, config, rings, barriers)
    return compiled.shared


def assert_shared_allocations(compiled, config, rings, barriers):
    expected = Counter([("operand", size) for size in rings] + [("barrier", size) for size in barriers])
    actual = Counter()
    for op in re.findall(r"ttg\.local_alloc[^\n]*", compiled.ttgir):
        match = re.search(r"-> !ttg\.memdesc<((?:\d+x)+)(\w+),", op)
        assert match is not None, op
        shape, dtype = match.groups()
        width = {"i8": 1, "f8E4M3FN": 1, "f16": 2, "bf16": 2, "i32": 4, "f32": 4, "i64": 8}[dtype]
        kind = "barrier" if dtype == "i64" else "operand"
        actual[kind, math.prod(map(int, shape.rstrip("x").split("x"))) * width] += 1
    assert actual == expected, f"{config}: TTGIR {actual} != modeled {expected}"
