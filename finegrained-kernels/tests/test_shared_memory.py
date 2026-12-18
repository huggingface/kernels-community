"""Check the shared-memory models against compiled GEMMs."""


import pytest
import torch

from shared_memory import (
    allocate_config,
    allocation_cases,
    assert_compiled_shared_limit,
    assert_shared_allocations,
    capture_launch,
    configs_without_shared_memory_pruning,
    offline_cuda,
    shared,
)
from test_ops import (
    Problem,
    _make_weights,
    _op,
    _routed,
)
from utils import WEIGHTS, internals


pytestmark = pytest.mark.cpu_only
requires_triton_38 = pytest.mark.skipif(
    not shared.is_triton_greater_or_equal("3.8"), reason="requires Triton 3.8+",
)
requires_triton_39 = pytest.mark.skipif(
    not shared.is_triton_greater_or_equal("3.9"), reason="requires Triton 3.9+",
)
sm121 = pytest.param(121, marks=requires_triton_39, id="sm121")


@pytest.fixture
def cuda_arch():
    return 100


@pytest.fixture(autouse=True)
def offline_target(cuda_arch, monkeypatch):
    with offline_cuda(cuda_arch, monkeypatch):
        yield


@pytest.mark.slow
@requires_triton_38
@pytest.mark.parametrize("dtype", (torch.float8_e4m3fn, torch.bfloat16))
@pytest.mark.parametrize("gate", (False, True))
@pytest.mark.parametrize("cuda_arch", (89, 90, 100, 120, sm121))
@pytest.mark.parametrize("offset", ("", "A", "B"))
def test_tensor_batched_shared_matches_compiled_kernel(dtype, gate, cuda_arch, offset):
    experts, m, n, k = 4, 32, 1024, 2048
    rows = n * (1 + gate)
    a = torch.empty((m, k), device="cpu", dtype=dtype)
    b = torch.empty((experts, rows, k), device="cpu", dtype=torch.float8_e4m3fn)
    if offset == "A":
        a = a.new_empty(a.numel() + 1)[1:].view_as(a)
    if offset == "B":
        b = b.new_empty(b.numel() + 1)[1:].view_as(b)
    a_scale = torch.ones(m if dtype == torch.float8_e4m3fn else experts, device="cpu")
    b_scale = torch.ones((experts, rows, 1), device="cpu")
    ids = torch.arange(m, device="cpu", dtype=torch.int32) % experts
    kernel = internals.batched.w8a8_tensor_dynamic_fp8_matmul_batched_kernel
    launch = capture_launch(
        kernel, internals.batched.w8a8_tensor_dynamic_fp8_matmul_batched,
        a, b, a_scale, b_scale, ids, gate=gate,
    )
    batched = internals.pruning.batched
    model = batched.tensor_batched_smem
    limit = shared.sm_shared_memory_limit()
    configs = configs_without_shared_memory_pruning(kernel, launch)
    kept = {repr(c) for c in kernel.early_config_prune(kernel.configs, launch)}
    assert {c.kwargs["SWAP_AB"] for c in configs} == {False, True}
    for c in allocation_cases(configs, launch, model, limit):
        compiled = allocate_config(kernel, c, launch)
        if cuda_arch == 100 and not offset:
            rings, barriers, _ = batched.tensor_batched_buffers(c, launch)
            assert_shared_allocations(compiled, c, rings, barriers)
        assert model(c, launch) == compiled.shared, (str(c), model(c, launch), compiled.shared)
        assert (repr(c) in kept) == (compiled.shared <= limit), str(c)


@pytest.mark.slow
@requires_triton_38
@pytest.mark.parametrize("weights", ("mxfp4", "mxfp8", "nvfp4"))
def test_mx_batched_scaled_shared_matches_compiled_kernel(weights):
    problem = Problem(weights=weights, gate=True, swizzled=weights == "nvfp4", S=32, N=512, K=1024)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    kernel = internals.batched.mx_dynamic_matmul_batched_kernel
    launch = capture_launch(kernel, _op, problem, "batched", a, ids, b, scales, global_scale)
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs["COMPUTE_MODE"] == "dot_scaled" and c.num_stages in (2, 5)
        and c.kwargs["BLOCK_SIZE_N"] in (32, 128) and c.kwargs["BLOCK_SIZE_K"] in (256, 512)
    ]
    assert configs
    for config in configs:
        compiled = allocate_config(kernel, config, launch)
        predicted = internals.pruning.batched.mx_batched_smem(config, launch)
        assert predicted == compiled.shared, (str(config), predicted, compiled.shared)


@pytest.mark.slow
@requires_triton_38
@pytest.mark.parametrize("weights", ("mxfp4", "mxfp8"))
def test_mx_batched_short_scale_shared_matches_compiled_kernel(weights):
    problem = Problem(weights=weights, S=32, N=512, K=1024)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    kernel = internals.batched.mx_dynamic_matmul_batched_kernel
    launch = capture_launch(kernel, _op, problem, "batched", a, ids, b, scales, global_scale)
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs["COMPUTE_MODE"] == "dot_scaled" and c.num_stages in (2, 6)
        and c.kwargs["BLOCK_SIZE_N"] in (32, 128, 256)
        and (c.kwargs["BLOCK_SIZE_K"], c.num_warps) in ((128, 8), (256, 4), (512, 4))
    ]
    assert {c.kwargs["SWAP_AB"] for c in configs} == {False, True}
    for config in configs:
        compiled = allocate_config(kernel, config, launch)
        predicted = internals.pruning.batched.mx_batched_smem(config, launch)
        assert predicted == compiled.shared, (str(config), predicted, compiled.shared)


@requires_triton_38
@pytest.mark.parametrize("weights", ("mxfp4", "mxfp8", "nvfp4"))
@pytest.mark.parametrize("swizzled", (False, True))
@pytest.mark.parametrize("gate", (False, True))
def test_mx_batched_scalar_shared_matches_compiled_limit(weights, swizzled, gate):
    problem = Problem(
        weights=weights, activation_format=weights, swizzled=swizzled, gate=gate, S=32, N=1024, K=2048,
    )
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    kernel = internals.batched.mx_dynamic_matmul_batched_kernel
    launch = capture_launch(kernel, _op, problem, "batched", a, ids, b, scales, global_scale)
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch) if c.kwargs["COMPUTE_MODE"] == "scalar"
    ]
    assert_compiled_shared_limit(kernel, launch, internals.pruning.batched.mx_batched_smem, configs=configs)


@pytest.mark.slow
@requires_triton_38
def test_int_batched_dot_shared_matches_compiled_kernel():
    problem = Problem(weights="int4", zero_points=True, S=32, N=512, K=1024)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[problem.weights], problem.E)
    kernel = internals.batched.int_weight_only_matmul_batched_kernel
    launch = capture_launch(kernel, _op, problem, "batched", a, ids, b, scales, global_scale)
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs["COMPUTE_MODE"] == "dot" and c.num_stages in (2, 5) and c.num_warps in (4, 16)
        and c.kwargs["BLOCK_SIZE_N"] == 128 and c.kwargs["BLOCK_SIZE_K"] in (64, 512)
    ]
    assert configs
    for config in configs:
        compiled = allocate_config(kernel, config, launch)
        predicted = internals.pruning.batched.int_weight_only_batched_smem(config, launch)
        assert predicted == compiled.shared, (str(config), predicted, compiled.shared)


@pytest.mark.slow
@requires_triton_38
@pytest.mark.parametrize("weights", ("int2", "int4", "int8", "mxfp4", "mxfp8", "nvfp4"))
def test_batched_scalar_shared_matches_compiled_kernel(weights):
    integer = weights.startswith("int")
    problem = Problem(weights=weights, gate=True, swizzled=weights == "nvfp4", zero_points=integer, S=32, N=512, K=1024)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    if integer:
        kernel = internals.batched.int_weight_only_matmul_batched_kernel
        model = internals.pruning.batched.int_weight_only_batched_smem
    else:
        kernel = internals.batched.mx_dynamic_matmul_batched_kernel
        model = internals.pruning.batched.mx_batched_smem
    launch = capture_launch(kernel, _op, problem, "batched", a, ids, b, scales, global_scale)
    configs = [
        config for config in configs_without_shared_memory_pruning(kernel, launch)
        if config.kwargs["COMPUTE_MODE"] == "scalar" and config.num_stages == 2
        and (config.kwargs["BLOCK_SIZE_N"], config.kwargs["BLOCK_SIZE_K"], config.num_warps)
        in ((32, 64, 8), (128, 512, 4))
    ]
    assert {config.kwargs["B_MEMORY_MODE"] for config in configs} == {"pointer", "host_descriptor"}
    for config in configs:
        compiled = allocate_config(kernel, config, launch)
        assert model(config, launch) == compiled.shared, str(config)


@pytest.mark.parametrize("cuda_arch", (
    pytest.param(80, marks=requires_triton_38), pytest.param(89, marks=requires_triton_38),
    pytest.param(90, marks=requires_triton_38), 100, pytest.param(120, marks=requires_triton_38), sm121,
))
@pytest.mark.parametrize("weights, dtype", (("bf16", torch.bfloat16), ("fp16", torch.float16)))
@pytest.mark.parametrize("gate", (False, True))
@pytest.mark.parametrize("offset", (None, "activation", "weight"))
def test_full_precision_batched_shared_matches_compiled_limit(weights, dtype, gate, offset):
    problem = Problem(weights=weights, dtype=dtype, gate=gate, S=64, N=2048, K=2048)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    if offset == "activation":
        a = a.new_empty(a.numel() + 1)[1:].view_as(a)
    elif offset == "weight":
        b = b.new_empty(b.numel() + 1)[1:].view_as(b)
    kernel = internals.batched.full_precision_matmul_batched_kernel
    model = internals.pruning.batched.full_precision_batched_smem
    launch = capture_launch(kernel, _op, problem, "batched", a, ids, b, scales, global_scale)
    limit = shared.sm_shared_memory_limit()
    configs = configs_without_shared_memory_pruning(kernel, launch)
    kept = {repr(c) for c in kernel.early_config_prune(kernel.configs, launch)}
    fit = set()
    for c in allocation_cases(configs, launch, model, limit):
        actual = allocate_config(kernel, c, launch).shared
        assert model(c, launch) == actual, (str(c), actual)
        assert (repr(c) in kept) == (actual <= limit), str(c)
        fit.add(actual <= limit)
    assert True in fit
    if offset != "weight":
        assert False in fit


@requires_triton_38
@pytest.mark.parametrize("static", (False, True))
@pytest.mark.parametrize("weights", ("fp8_128x128", "fp8_128x128_ue8m0"))
@pytest.mark.parametrize("gate", (False, True))
@pytest.mark.parametrize(
    "cuda_arch,offset,block_k",
    [(arch, "", 128) for arch in (89, 90, 100, 120)] + [pytest.param(121, "", 128, marks=requires_triton_39)]
    + [(arch, offset, 128) for arch in (89, 90, 100, 120) for offset in ("A", "B", "AB")]
    + [(100, "", 64), (100, "", 256)],
)
def test_block_fp8_batched_shared_matches_compiled_kernel(static, weights, gate, cuda_arch, offset, block_k):
    dtype = torch.float32 if static and gate else torch.bfloat16
    problem = Problem(weights=weights, static=static, gate=gate, S=64, N=384, K=1024, dtype=dtype)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    if block_k != 128:
        scales = scales.new_empty((*scales.shape[:-1], problem.K // block_k))
    if "B" in offset:
        b = b.new_empty(b.numel() + 1)[1:].view_as(b)
    a_scale = None
    if "A" in offset:
        if not static:
            a = a.to(torch.float8_e4m3fn)
            scale_dtype = torch.uint8 if weights.endswith("ue8m0") else torch.float32
            a_scale = torch.empty((a.shape[0], problem.K // block_k), dtype=scale_dtype, device=a.device)
        a = a.new_empty(a.numel() + 1)[1:].view_as(a)
    kernels = internals.batched
    kernel = (kernels.w8a8_block_static_fp8_matmul_batched_kernel if static
              else kernels.w8a8_block_dynamic_fp8_matmul_batched_kernel)
    launch = capture_launch(kernel, _op, problem, "batched", a, ids, b, scales, global_scale, As=a_scale)
    model = internals.pruning.batched.block_fp8_batched_smem
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if (c.num_stages, c.num_warps) in ((2, 2), (5, 4), (6, 16))
    ]
    assert {bool(c.kwargs.get("SWAP_AB")) for c in configs} == {False, True}
    limit = shared.sm_shared_memory_limit()
    kept = {repr(c) for c in kernel.early_config_prune(kernel.configs, launch)}
    for c in configs:
        compiled = allocate_config(kernel, c, launch)
        predicted = model(c, launch)
        assert predicted == compiled.shared, (str(c), predicted, compiled.shared)
        assert (repr(c) in kept) == (compiled.shared <= limit), str(c)


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (89, 90, 100, 120, sm121))
@pytest.mark.parametrize("weights", ("fp8_128x128", "fp8_128x128_ue8m0"))
@pytest.mark.parametrize(
    "gate,offset,k",
    (
        (False, "", 2048), (True, "B", 2048), (False, "A", 2048),
        (False, "", 1024), (False, "A", 1024), (True, "A4", 1024), (True, "", 128),
    ),
)
def test_block_fp8_weight_only_batched_shared_matches_compiled_limit(weights, gate, offset, k):
    problem = Problem(weights=weights, activation_format="bf16", gate=gate, S=256, N=2048, K=k)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    if offset.startswith("A"):
        elements = 4 // a.element_size() if offset == "A4" else 1
        a = torch.empty(a.numel() + elements, dtype=a.dtype, device=a.device)[elements:].view_as(a).copy_(a)
    if offset == "B":
        b = torch.empty(b.numel() + 1, dtype=b.dtype, device=b.device)[1:].view_as(b).copy_(b)
    kernel = internals.batched.block_fp8_weight_only_matmul_batched_kernel
    launch = capture_launch(kernel, _op, problem, "batched", a, ids, b, scales, global_scale)
    assert_compiled_shared_limit(kernel, launch, internals.pruning.batched.block_fp8_weight_only_batched_smem)
