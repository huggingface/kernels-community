"""Capture public GEMM launches and verify their compiled shared-memory allocations."""

import math
import re
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import cache
from itertools import product
from typing import NamedTuple
from unittest.mock import patch

import torch
import triton
from triton import knobs
from triton._C.libtriton import ir, nvidia, passes
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptx_version_from_options
from triton.compiler import ASTSource, make_backend
from triton.language import constexpr
from triton.runtime.driver import driver
from triton.runtime.jit import JITFunction, create_function_from_signature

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


class OfflineCUDA:
    # Shared-memory limits in bytes and SM counts for representative devices.
    properties = {
        80: (166912, 108),  # A100
        89: (101376, 128),  # RTX 4090
        90: (232448, 132),  # H100
        100: (232448, 148),  # B200
        120: (101376, 170),  # RTX 5090
        121: (101376, 48),  # GB10
    }

    def __init__(self, arch):
        self.target = GPUTarget("cuda", arch, 32)
        self.utils = self

    def get_current_target(self):
        return self.target

    def get_active_torch_device(self):
        return torch.device("cuda")

    def get_device_properties(self, device_index):
        shared_limit, sm_count = self.properties[self.target.arch]
        return {"max_shared_mem": shared_limit, "multiprocessor_count": sm_count}


def expert_starts(expert_ids, num_experts):
    local = expert_ids[(expert_ids >= 0) & (expert_ids < num_experts)].long()
    counts = torch.bincount(local, minlength=num_experts)
    return torch.nn.functional.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))


def grouped_indices(expert_ids, num_experts, num_top_k):
    local_ids = expert_ids.where((expert_ids >= 0) & (expert_ids < num_experts), num_experts)
    scatter = local_ids.argsort(stable=True).to(torch.int32)
    return scatter // num_top_k, scatter, expert_starts(expert_ids, num_experts)


@cache
def grouped_grids(arch):
    """Cache the production grouped grids built under each offline target."""
    kernels = internals.grouped
    configs = internals.pruning.grouped
    return {
        kernels.w8a8_block_dynamic_fp8_matmul_grouped_kernel: configs.block_dynamic_fp8_grouped_configs(),
        kernels.w8a8_block_static_fp8_matmul_grouped_kernel: configs.block_fp8_grouped_configs(),
        kernels.w8a8_tensor_dynamic_fp8_matmul_grouped_kernel: configs.tensor_grouped_configs(),
        kernels.mx_dynamic_matmul_grouped_kernel: configs.mx_grouped_configs(),
        kernels.mx_weight_only_matmul_grouped_kernel: configs.mx_weight_only_grouped_configs(),
        kernels.int_weight_only_matmul_grouped_kernel: configs.int_grouped_configs(),
        kernels.block_fp8_weight_only_matmul_grouped_kernel: configs.block_fp8_weight_only_grouped_configs(),
        kernels.full_precision_matmul_grouped_kernel: configs.full_precision_grouped_configs(),
    }


@contextmanager
def offline_cuda(arch, monkeypatch):
    import test_ops
    import utils

    compat = internals.compat
    cached = (
        compat.is_nvidia, compat.is_sm10x, compat.is_sm90, compat.is_blackwell,
        compat.sm_count, compat.sm_shared_memory_limit, compat.persistent_program_count, compat._pdl_capable,
        dense._tensor_2d_cuda_arch,
    )
    major = arch // 10
    # Match the constexprs that production initializes when it imports on the target GPU.
    target_constants = {
        "SM10X": constexpr(major == 10),
        "_E2M1_HW_CVT": constexpr(major in (10, 11, 12)),
        "_HAS_PACKED_BF16_MUL": constexpr(major >= 9),
    }
    capture_scope = JITFunction.get_capture_scope

    def target_scope(fn):
        scope = capture_scope(fn)
        constants = {name: value for name, value in target_constants.items() if name in scope}
        return scope | constants if constants else scope

    def offline_path(tuner, _key, offered=None):
        offered = tuner.paths if offered is None else tuple(offered)
        return tuner.forced if tuner.forced in offered else offered[0]

    with monkeypatch.context() as patch:
        patch.setattr(driver, "_active", OfflineCUDA(arch))
        patch.setattr(torch.cuda, "is_available", lambda: True)
        patch.setattr(torch.cuda, "get_device_capability", lambda device=None: divmod(arch, 10))
        patch.setattr(torch.cuda, "current_device", lambda: 0)
        patch.setattr(internals.path.PathAutotuner, "choose", offline_path)
        patch.setattr(torch.accelerator, "current_stream", lambda device=None: None)
        patch.setattr(internals.matmul, "_SPLIT_K_WORKSPACES", {})
        patch.setattr(test_ops, "TEST_DEVICE", "cpu")
        patch.setattr(utils, "TEST_DEVICE", "cpu")
        patch.setattr(test_ops, "SUPPORTS_SWIZZLED_SCALES", arch // 10 == 10)
        patch.setattr(internals.scheduling, "_compute_expert_start", expert_starts)
        patch.setattr(internals.scheduling, "_compute_grouped_scheduling", grouped_indices)
        # Auxiliary launches allocate their normal output tensors. Only shape, strides,
        # and alignment reach the compiler. The routing maps above also supply counts.
        patch.setattr(JITFunction, "run", lambda *args, **kwargs: None)
        patch.setattr(JITFunction, "get_capture_scope", target_scope)
        patch.setattr(type(tensor_kernel), "run", lambda *args, **kwargs: None)
        for query in cached:
            query.cache_clear()
        try:
            # The grouped decorators build target-dependent grids at import time.
            for kernel, configs in grouped_grids(arch).items():
                patch.setattr(kernel, "configs", configs)
            yield
        finally:
            for query in cached:
                query.cache_clear()


def capture_launch(kernel, op, *args, **kwargs):
    launch = {}

    def capture(*positional, **named):
        launch.update(kernel.launch_snapshot({**dict(zip(kernel.arg_names, positional)), **named}))
        launch.setdefault("enable_fp_fusion", True)
        raise CaptureLaunch

    with patch.object(kernel, "run", capture):
        try:
            op(*args, **kwargs)
        except CaptureLaunch:
            pass
        else:
            raise AssertionError(f"the wrapper did not reach {kernel.fn_name}")
    launch.pop("grid")
    launch.pop("warmup")
    return launch


def tensor_launch(
    gate, with_bias, dtype, *, m=256, n=1024, k=2048, weight_layout="row_major", row_padding=0,
    act_fn="silu", save_pre_activation=False,
):
    rows = n * (2 if gate else 1)
    a = torch.empty((math.ceil(m / 128) * 128, k + row_padding), device="cpu", dtype=torch.float8_e4m3fn)[:m, :k]
    if weight_layout == "transposed":
        b = torch.empty((k, rows), device="cpu", dtype=torch.float8_e4m3fn).T
    elif weight_layout == "offset":
        b = torch.empty(rows * k + 1, device="cpu", dtype=torch.float8_e4m3fn)[1:].view(rows, k)
    else:
        b = torch.empty((rows, k), device="cpu", dtype=torch.float8_e4m3fn)
    a_scale = torch.ones(m, device="cpu")
    b_scale = torch.ones((rows, 1), device="cpu")
    bias = torch.zeros(rows, device="cpu", dtype=torch.bfloat16) if with_bias else None
    wrapper = internals.matmul.w8a8_tensor_dynamic_fp8_matmul
    with patch.object(wrapper.paths, "forced", "triton"):
        if save_pre_activation:
            return capture_launch(
                tensor_kernel, wrapper, a, b, b_scale, a_scale, gate=gate, bias=bias, output_dtype=dtype,
                act_fn=act_fn, save_pre_activation=True,
            )
        return capture_launch(
            tensor_kernel, finegrained_kernels.matmul_2d, a, b, a_scale, b_scale,
            gate=gate, bias=bias, output_dtype=dtype, act_fn=act_fn,
        )


def configs_without_shared_memory_pruning(kernel, launch):
    """Keep production geometry and tensor-memory filters on during the allocation audit."""
    with patch.object(shared, "sm_shared_memory_limit", return_value=float("inf")):
        configs = kernel.early_config_prune(kernel.configs, launch)
    return sweep_configs(configs)


def allocation_cases(configs, launch, model, limit=None, *, mma_path=None):
    """Take two tiles per lowering, covering the allocation range or the fit boundary."""
    cases = defaultdict(list)
    for config in configs:
        meta = config.kwargs
        bm = shared.config_dim(config, launch, "BLOCK_SIZE_M")
        bn = shared.config_dim(config, launch, "BLOCK_SIZE_N")
        m_side = shared.weight_rows(launch, bn) if meta.get("SWAP_AB") else bm
        mma = shared.tcgen05_dot(m_side, config.num_warps) if mma_path is None else mma_path(config)
        choices = tuple((name, value) for name, value in sorted(meta.items()) if type(value) not in (int, float))
        split = (meta.get("K_SLICES", 1) > 1, meta.get("SPLIT_K", 1) > 1)
        ordered = (meta.get("GROUP_SIZE_M") or 1) > 1
        size = model(config, launch)
        assert size is not None, f"{model.__name__} is missing an allocation formula for {config}"
        cases[choices, mma, config.num_ctas, split, ordered, meta.get("N_SUBTILES", 1)].append((size, config))

    for tiles in cases.values():
        smallest = min(tiles, key=lambda tile: tile[0])
        largest = max(tiles, key=lambda tile: tile[0])
        if limit is not None:
            smallest = max((tile for tile in tiles if tile[0] <= limit), key=lambda tile: tile[0], default=smallest)
            largest = min((tile for tile in tiles if tile[0] > limit), key=lambda tile: tile[0], default=largest)
        yield smallest[1]
        if smallest[1] is not largest[1]:
            yield largest[1]


def config_source(kernel, config, launch, target):
    full = {**kernel.launch_snapshot(launch), **config.all_kwargs()}
    if config.pre_hook:
        config.pre_hook(full)
    fn = kernel.fn
    backend = make_backend(target)
    full["debug"] = full.get("debug", fn.debug) or knobs.runtime.debug
    full["instrumentation_mode"] = knobs.compilation.instrumentation_mode
    if hasattr(knobs.compilation, "fpsan_homomorphic_casts"):
        full["fpsan_homomorphic_casts"] = knobs.compilation.fpsan_homomorphic_casts
    binder = create_function_from_signature(fn.signature, fn.params, backend)
    bound_args, specialization, options = binder(**full)
    options, signature, constants, attrs = fn._pack_args(backend, full, bound_args, specialization, options)
    return backend, ASTSource(fn, signature, constants, attrs), options


def compile_config(kernel, config, launch):
    target = driver.active.get_current_target()
    _, src, options = config_source(kernel, config, launch, target)
    return triton.compile(src, target=target, options=vars(options))


def allocate_config(kernel, config, launch, *, target=None):
    """Run the CUDA allocation passes and return annotated TTGIR and resource totals."""
    target = target or driver.active.get_current_target()
    backend, src, options = config_source(kernel, config, launch, target)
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


def assert_compiled_shared_limit(kernel, launch, model, *, configs=None, tensor_memory=None, mma_path=None):
    limit = shared.sm_shared_memory_limit()
    if configs is None:
        if tensor_memory is None:
            configs = configs_without_shared_memory_pruning(kernel, launch)
        else:
            with patch.object(shared, "TMEM_COLUMNS", float("inf")):
                configs = configs_without_shared_memory_pruning(kernel, launch)
    sampled = {repr(config): config for config in allocation_cases(configs, launch, model, limit, mma_path=mma_path)}
    if tensor_memory is not None:
        for config in allocation_cases(configs, launch, tensor_memory, shared.TMEM_COLUMNS, mma_path=mma_path):
            sampled.setdefault(repr(config), config)
    kept = {repr(config) for config in kernel.early_config_prune(kernel.configs, launch)}
    assert sampled
    for config in sampled.values():
        actual = allocate_config(kernel, config, launch)
        predicted = model(config, launch)
        assert predicted == actual.shared, (str(config), predicted, actual.shared)
        if tensor_memory is not None:
            predicted_columns = tensor_memory(config, launch)
            assert predicted_columns == actual.tmem, (str(config), predicted_columns, actual.tmem)
        fits_tensor_memory = tensor_memory is None or actual.tmem <= shared.TMEM_COLUMNS
        assert (repr(config) in kept) == (actual.shared <= limit and fits_tensor_memory), str(config)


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
