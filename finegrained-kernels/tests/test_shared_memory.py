"""Check the shared-memory models against compiled GEMMs."""

from itertools import product
from unittest.mock import patch

import pytest
import torch

from shared_memory import (
    EPILOGUES,
    allocate_config,
    allocation_cases,
    assert_compiled_shared_limit,
    assert_shared_allocations,
    capture_launch,
    compile_config,
    configs_without_shared_memory_pruning,
    dense,
    measure_tensor_shared,
    offline_cuda,
    shared,
    tensor_kernel,
    tensor_launch,
)
from test_ops import (
    Problem,
    _make_weights,
    _op,
    _routed,
    block_fp8_weight_only_matmul_grouped_kernel,
    int_weight_only_matmul_2d_kernel,
    swizzle_mx_scales,
)
from utils import WEIGHTS, finegrained_kernels, internals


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


@requires_triton_38
@pytest.mark.parametrize("ws", (False, True))
def test_allocation_passes_match_full_compilation(ws):
    launch = tensor_launch(False, False, torch.bfloat16)
    candidates = [
        conf for conf in configs_without_shared_memory_pruning(tensor_kernel, launch)
        if conf.kwargs["WARP_SPEC"] == ws and not conf.kwargs.get("SWAP_AB")
        and shared.tcgen05_dot(conf.kwargs["BLOCK_SIZE_M"], conf.num_warps)
        and conf.kwargs["A_MEMORY_MODE"] == conf.kwargs["B_MEMORY_MODE"] == "host_descriptor"
        and conf.kwargs.get("PIPELINE", "k_loop") == "k_loop"
    ]
    assert candidates
    config = min(candidates, key=lambda c: dense.tensor_2d_smem(c, launch))
    allocation = allocate_config(tensor_kernel, config, launch)
    compiled = compile_config(tensor_kernel, config, launch)
    assert (allocation.shared, allocation.tmem) == (compiled.metadata.shared, compiled.metadata.tmem_size)
    assert "allocation.offset" in allocation.ttgir
    assert "tensor_memory_col_offset" in allocation.ttgir


@pytest.mark.slow
@requires_triton_38
@pytest.mark.parametrize("epilogue", EPILOGUES)
def test_tensor_2d_shared_matches_compiled_kernel(epilogue):
    launch = tensor_launch(*epilogue)
    configs = configs_without_shared_memory_pruning(tensor_kernel, launch)
    plain_k_loop = [config for config in configs if not config.kwargs["WARP_SPEC"]]
    assert {config.num_warps for config in plain_k_loop} == {2, 4, 8, 16}
    assert {config.kwargs["BLOCK_SIZE_N"] for config in plain_k_loop} == {32, 64, 128, 256}
    assert {config.kwargs["BLOCK_SIZE_K"] for config in plain_k_loop} == {64, 128, 256, 512}
    assert {config.kwargs["PIPELINE"] for config in configs} == {"k_loop", "tile_loop", "flattened"}
    configs = list(allocation_cases(configs, launch, dense.tensor_2d_smem))
    for config in configs:
        compiled = measure_tensor_shared(config, launch)
        predicted = dense.tensor_2d_smem(config, launch)
        assert predicted == compiled, (str(config), predicted, compiled)


@pytest.mark.slow
@requires_triton_38
@pytest.mark.parametrize("m", (1, 16))
@pytest.mark.parametrize("gate", (False, True))
def test_tensor_2d_swapped_shared_matches_compiled_kernel(m, gate):
    launch = tensor_launch(gate, False, torch.bfloat16, m=m)
    configs = [c for c in configs_without_shared_memory_pruning(tensor_kernel, launch) if c.kwargs["SWAP_AB"]]
    assert configs
    configs = list(allocation_cases(configs, launch, dense.tensor_2d_smem))
    for config in configs:
        compiled = measure_tensor_shared(config, launch)
        predicted = dense.tensor_2d_smem(config, launch)
        assert predicted == compiled, (str(config), predicted, compiled)


@pytest.mark.slow
@requires_triton_38
@pytest.mark.parametrize("epilogue", ((False, False, torch.bfloat16), (True, True, torch.float32)))
@pytest.mark.parametrize("weight_layout", ("row_major", "offset", "transposed"))
def test_tensor_2d_pruning_matches_compiled_limit(epilogue, weight_layout):
    launch = tensor_launch(*epilogue, m=272, weight_layout=weight_layout)
    limit = shared.sm_shared_memory_limit()
    configs = configs_without_shared_memory_pruning(tensor_kernel, launch)
    candidates = list(allocation_cases(configs, launch, dense.tensor_2d_smem, limit))
    assert candidates
    kept = {repr(c) for c in tensor_kernel.early_config_prune(tensor_kernel.configs, launch)}
    for config in candidates:
        compiled = measure_tensor_shared(config, launch)
        predicted = dense.tensor_2d_smem(config, launch)
        assert predicted == compiled, (str(config), predicted, compiled)
        assert (repr(config) in kept) == (compiled <= limit), str(config)


@pytest.mark.parametrize("cuda_arch", (89, 90, 120, sm121))
@pytest.mark.parametrize(
    "m, gate, bias, layout, padding",
    (
        (1, False, False, "row_major", 0),
        (16, True, True, "row_major", 0),
        (33, False, True, "offset", 1),
        (33, False, True, "transposed", 0),
        (256, True, False, "row_major", 16),
    ),
)
def test_tensor_2d_warp_mma_shared_matches_compiled_limit(m, gate, bias, layout, padding):
    launch = tensor_launch(
        gate, bias, torch.float32 if bias else torch.bfloat16, m=m, weight_layout=layout, row_padding=padding
    )
    assert_compiled_shared_limit(tensor_kernel, launch, dense.tensor_2d_smem)


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (89,))
def test_tensor_2d_strided_gate_shared_matches_compiled_limit():
    launch = tensor_launch(True, True, torch.float32, n=1025, row_padding=1, save_pre_activation=True)
    assert_compiled_shared_limit(tensor_kernel, launch, dense.tensor_2d_smem)


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (120, sm121))
@pytest.mark.parametrize("act_fn, save_pre_activation", ((None, False), ("silu", True)))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
def test_tensor_2d_persistent_gate_store_shared(act_fn, save_pre_activation, dtype):
    launch = tensor_launch(
        True, True, dtype, act_fn=act_fn, save_pre_activation=save_pre_activation,
    )
    assert (launch["PreAct"] is not None) == save_pre_activation
    configs = [
        c for c in configs_without_shared_memory_pruning(tensor_kernel, launch)
        if c.kwargs["PIPELINE"] != "k_loop" and c.kwargs["A_MEMORY_MODE"] == "host_descriptor"
        and c.kwargs["WARP_SPEC"] and c.num_warps == 4
    ]
    assert {c.kwargs["PIPELINE"] for c in configs} == {"tile_loop", "flattened"}
    limit = shared.sm_shared_memory_limit()
    kept = {repr(c) for c in tensor_kernel.early_config_prune(tensor_kernel.configs, launch)}
    for c in allocation_cases(configs, launch, dense.tensor_2d_smem, limit):
        actual = allocate_config(tensor_kernel, c, launch).shared
        assert dense.tensor_2d_smem(c, launch) == actual, (str(c), actual)
        assert (repr(c) in kept) == (actual <= limit), str(c)


@pytest.mark.slow
@requires_triton_38
@pytest.mark.parametrize("row_padding", (1, 16))
def test_tensor_2d_strided_shared_matches_compiled_kernel(row_padding):
    launch = tensor_launch(False, True, torch.float32, m=33, n=1025, k=1024, row_padding=row_padding)
    assert launch["stride_a_m"] == 1024 + row_padding
    assert (launch["ADescriptor"] is not None) == (row_padding == 16)
    configs = [
        c for c in configs_without_shared_memory_pruning(tensor_kernel, launch)
        if c.num_stages in (2, 5) and c.kwargs["BLOCK_SIZE_N"] in (64, 256)
        and c.kwargs["BLOCK_SIZE_K"] == 64
    ]
    assert configs
    for config in configs:
        compiled = measure_tensor_shared(config, launch)
        predicted = dense.tensor_2d_smem(config, launch)
        assert predicted == compiled, (str(config), predicted, compiled)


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


@requires_triton_38
@pytest.mark.parametrize("static", (False, True))
def test_tensor_grouped_swapped_shared_matches_compiled_kernel(static):
    problem = Problem(weights="fp8_tensor", static=static, S=64, N=1024, K=1024)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[problem.weights], problem.E)
    kernel = internals.grouped.w8a8_tensor_dynamic_fp8_matmul_grouped_kernel
    launch = capture_launch(kernel, _op, problem, "grouped", a, ids, b, scales, global_scale)
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs["SWAP_AB"] and c.kwargs["BLOCK_SIZE_M"] == 32 and c.kwargs["BLOCK_SIZE_N"] == 128
    ]
    assert configs
    for config in configs:
        compiled = allocate_config(kernel, config, launch)
        predicted = shared.fp8_dot_smem(config, launch)
        assert predicted == compiled.shared, (str(config), predicted, compiled.shared)


@pytest.mark.slow
@requires_triton_38
def test_tensor_grouped_tma_shared_matches_compiled_kernel():
    problem = Problem(weights="fp8_rowwise", gate=True, bias=True, S=64, N=1024, K=2048)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[problem.weights], problem.E)
    kernel = internals.grouped.w8a8_tensor_dynamic_fp8_matmul_grouped_kernel
    launch = capture_launch(kernel, _op, problem, "grouped", a, ids, b, scales, global_scale)
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs["WARP_SPEC"] and c.kwargs["BLOCK_SIZE_M"] == 128
        and c.kwargs["BLOCK_SIZE_N"] == c.kwargs["BLOCK_SIZE_K"] == 128
        and "host_descriptor" in (c.kwargs["A_MEMORY_MODE"], c.kwargs["B_MEMORY_MODE"])
        and c.num_stages in (3, 4)
    ]
    assert {c.kwargs["PIPELINE"] for c in configs} == {"k_loop", "tile_loop", "flattened"}
    for config in configs:
        compiled = allocate_config(kernel, config, launch)
        predicted = shared.fp8_dot_smem(config, launch)
        assert predicted == compiled.shared, (str(config), predicted, compiled.shared)


@requires_triton_39
def test_tensor_grouped_synchronous_mma_shared_matches_compiled_kernel():
    problem = Problem(weights="fp8_rowwise", gate=True, S=64, N=1024, K=2048)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[problem.weights], problem.E)
    kernel = internals.grouped.w8a8_tensor_dynamic_fp8_matmul_grouped_kernel
    launch = capture_launch(kernel, _op, problem, "grouped", a, ids, b, scales, global_scale)
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs["WARP_SPEC"] and not c.kwargs["SWAP_AB"]
        and c.kwargs["BLOCK_SIZE_M"] == 16 and c.kwargs["BLOCK_SIZE_N"] == 32
        and c.kwargs["BLOCK_SIZE_K"] == 64 and c.num_stages in (2, 4)
        and c.kwargs["A_MEMORY_MODE"] == c.kwargs["B_MEMORY_MODE"] == "pointer"
    ]
    assert {c.num_warps for c in configs} >= {4, 16}
    for config in configs:
        compiled = allocate_config(kernel, config, launch)
        predicted = shared.fp8_dot_smem(config, launch)
        assert predicted == compiled.shared, (str(config), predicted, compiled.shared)


@requires_triton_38
@pytest.mark.parametrize(
    "cuda_arch,offset,tokens",
    (
        (89, "", 64), (89, "A", 64), (89, "B", 64), (89, "", 4096),
        (90, "", 64), (120, "", 64), (120, "A", 64), (120, "B", 64),
        pytest.param(121, "", 64, marks=requires_triton_39),
        pytest.param(121, "A", 64, marks=requires_triton_39),
        pytest.param(121, "B", 64, marks=requires_triton_39),
    ),
)
@pytest.mark.parametrize("act_fn", ("silu", None))
@pytest.mark.parametrize("static, gathered", ((False, False), (False, True), (True, False), (True, True)))
def test_tensor_grouped_shared_matches_compiled_limit(static, gathered, act_fn, cuda_arch, offset, tokens):
    problem = Problem(weights="fp8_rowwise", gate=True, S=tokens, N=1024, K=2048)
    a, ids = _routed(problem)
    b, scales, _ = _make_weights(problem, WEIGHTS[problem.weights], problem.E)
    start, gather, scatter = internals.scheduling.compute_grouped_scheduling(ids, problem.E, 1)
    if not gathered:
        a = a.index_select(0, gather.long())
        gather = scatter = None
    if static:
        a_scales = torch.ones(problem.E, device=a.device)
    else:
        a = a.to(torch.float8_e4m3fn)
        a_scales = torch.ones(a.shape[0], device=a.device)
    if offset == "A":
        a = a.new_empty(a.numel() + 1)[1:].view_as(a)
    if offset == "B":
        b = b.new_empty(b.numel() + 1)[1:].view_as(b)
    kernel = internals.grouped.w8a8_tensor_dynamic_fp8_matmul_grouped_kernel
    launch = capture_launch(
        kernel, internals.grouped.w8a8_tensor_dynamic_fp8_matmul_grouped, a, b, a_scales, scales, start,
        gate=True, act_fn=act_fn, gather_idx=gather, scatter_idx=scatter,
        output_dtype=torch.float32 if act_fn is None else torch.bfloat16,
    )
    assert_compiled_shared_limit(kernel, launch, shared.fp8_dot_smem)


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (90,))
@pytest.mark.parametrize("weights", ("mxfp4", "mxfp8"))
@pytest.mark.parametrize("gate", (False, True))
def test_hopper_dense_mx_warpgroup_shared_matches_compiled_limit(cuda_arch, weights, gate):
    problem = Problem(weights=weights, gate=gate, bias=gate, N=1024, K=2048, S=128)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    kernel = internals.matmul.mx_dynamic_matmul_kernel
    launch = capture_launch(kernel, _op, problem, "matmul", a, ids, b, scales, global_scale)
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs["COMPUTE_MODE"] == "dot_scaled" and not c.kwargs.get("WARP_SPEC")
        and not c.kwargs.get("PERSISTENT") and c.kwargs["BLOCK_SIZE_M"] in (64, 128) and c.num_warps >= 4
    ]
    assert_compiled_shared_limit(
        kernel, launch, dense.mx_dynamic_2d_smem, configs=configs,
        mma_path=lambda c: (c.num_warps, c.kwargs["BLOCK_SIZE_M"], c.num_stages == 2),
    )


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (90,))
@pytest.mark.parametrize("weights", ("mxfp4", "mxfp8"))
@pytest.mark.parametrize(("gate", "requant"), ((False, False), (True, False), (True, True)))
@pytest.mark.parametrize("gathered", (False, True))
def test_hopper_grouped_mx_warpgroup_shared_matches_compiled_limit(cuda_arch, weights, gate, requant, gathered):
    problem = Problem(
        weights=weights, activation_format=weights, gate=gate, bias=gate, quantize_output=requant,
        N=1024, K=2048, S=128,
    )
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    kernel = internals.grouped.mx_dynamic_matmul_grouped_kernel
    if gathered:
        launch = capture_launch(kernel, _op, problem, "grouped", a, ids, b, scales, global_scale)
    else:
        expert_start, gather, _ = internals.scheduling.compute_grouped_scheduling(ids, problem.E, 1)
        launch = capture_launch(
            kernel, finegrained_kernels.matmul_grouped, a.index_select(0, gather.long()), b, None, scales,
            expert_start=expert_start, gate=gate, activation_format=weights, quantize_output=requant,
        )
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs["COMPUTE_MODE"] == "dot_scaled" and c.kwargs["BLOCK_SIZE_M"] >= 64
        and c.num_warps >= 4 and not c.kwargs.get("WARP_SPEC")
    ]
    assert_compiled_shared_limit(
        kernel, launch, internals.pruning.grouped.mx_grouped_smem, configs=configs,
        mma_path=lambda c: (c.num_warps, c.kwargs["BLOCK_SIZE_M"], c.kwargs["BLOCK_SIZE_K"]),
    )


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (90,))
@pytest.mark.parametrize("weights", ("mxfp4", "mxfp8"))
@pytest.mark.parametrize("gate", (False, True))
@pytest.mark.parametrize("gathered", (False, True))
def test_hopper_grouped_mx_weight_only_shared_matches_compiled_limit(cuda_arch, weights, gate, gathered):
    problem = Problem(weights=weights, activation_format="bf16", gate=gate, bias=gate, N=1024, K=2048, S=128)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    kernel = internals.grouped.mx_weight_only_matmul_grouped_kernel
    if gathered:
        launch = capture_launch(kernel, _op, problem, "grouped", a, ids, b, scales, global_scale)
    else:
        start, gather, _ = internals.scheduling.compute_grouped_scheduling(ids, problem.E, 1)
        launch = capture_launch(
            kernel, finegrained_kernels.matmul_grouped, a.index_select(0, gather.long()), b, None, scales,
            expert_start=start, gate=gate, activation_format="bf16",
        )
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs["COMPUTE_MODE"] == "dot" and c.kwargs["BLOCK_SIZE_M"] >= 64
        and c.num_warps in (4, 8) and not c.kwargs["WARP_SPEC"] and not c.kwargs.get("SWAP_AB")
    ]
    assert_compiled_shared_limit(
        kernel, launch, internals.pruning.grouped.mx_weight_only_grouped_smem, configs=configs,
        mma_path=lambda c: (c.num_warps, c.kwargs["BLOCK_SIZE_M"], c.num_stages == 2),
    )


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
@pytest.mark.parametrize(
    ("weights", "activation_format"),
    (("mxfp4", "mxfp4"), ("mxfp8", "mxfp8"), ("nvfp4", "nvfp4"), ("mxfp4", "mxfp8"), ("mxfp8", "mxfp4")),
)
def test_mx_grouped_affine_shared_matches_compiled_kernel(weights, activation_format):
    problem = Problem(weights=weights, activation_format=activation_format, S=128, E=4, N=1024, K=2048)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    kernel = internals.grouped.mx_dynamic_matmul_grouped_kernel
    launch = capture_launch(kernel, _op, problem, "grouped", a, ids, b, scales, global_scale)
    candidates = configs_without_shared_memory_pruning(kernel, launch)
    if weights == "mxfp8" and activation_format == "mxfp4":
        assert launch["GatherIdx"] is not None
        assert all(
            not (c.kwargs["COMPUTE_MODE"] == "dot_scaled" and c.kwargs["A_MEMORY_MODE"] == "host_descriptor"
                 and c.kwargs["BLOCK_SIZE_M"] >= 128 and c.num_warps in (4, 8))
            for c in candidates if not c.kwargs["SWAP_AB"]
        )
    configs = [
        c for c in candidates
        if c.kwargs["COMPUTE_MODE"] == "dot_scaled" and not c.kwargs["SWAP_AB"]
        and not c.kwargs["WARP_SPEC"] and not c.kwargs["PACKED_SCHEDULE"]
        and c.kwargs["BLOCK_SIZE_M"] in (16, 64, 128)
        and c.kwargs["BLOCK_SIZE_N"] in (32, 64, 128) and c.kwargs["BLOCK_SIZE_K"] in (128, 512)
        and c.num_warps in (2, 4, 8, 16) and c.num_stages == 3
    ]
    assert configs
    for config in configs:
        compiled = allocate_config(kernel, config, launch)
        predicted = internals.pruning.grouped.mx_grouped_smem(config, launch)
        assert predicted == compiled.shared, (str(config), predicted, compiled.shared)
        assert internals.pruning.grouped.mx_grouped_tmem(config, launch) == compiled.tmem, str(config)


@pytest.mark.slow
@requires_triton_38
@pytest.mark.parametrize(("weights", "swizzled"), (("mxfp4", False), ("mxfp8", False), ("mxfp8", True)))
def test_mx_grouped_swapped_shared_matches_compiled_kernel(weights, swizzled):
    problem = Problem(weights=weights, S=64, E=4, N=1024, K=2048, swizzled=swizzled)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    kernel = internals.grouped.mx_dynamic_matmul_grouped_kernel
    launch = capture_launch(kernel, _op, problem, "grouped", a, ids, b, scales, global_scale)
    configs = [
        config for config in configs_without_shared_memory_pruning(kernel, launch)
        if config.kwargs["SWAP_AB"] and not config.kwargs["WARP_SPEC"]
        and config.kwargs["BLOCK_SIZE_N"] == 128 and config.num_warps == 4
        and (config.kwargs["BLOCK_SIZE_M"], config.kwargs["BLOCK_SIZE_K"], config.num_stages)
        in ((16, 128, 2), (32, 256, 4))
    ]
    assert configs
    for config in configs:
        compiled = allocate_config(kernel, config, launch)
        predicted = internals.pruning.grouped.mx_grouped_smem(config, launch)
        assert predicted == compiled.shared, (str(config), predicted, compiled.shared)
        assert internals.pruning.grouped.mx_grouped_tmem(config, launch) == compiled.tmem, str(config)


@pytest.mark.slow
@requires_triton_38
@pytest.mark.parametrize("weights, gate, quantize, raw_gate", (
    ("mxfp8", False, False, False),
    ("mxfp8", True, False, False),
    ("mxfp8", True, False, True),
    ("mxfp8", True, True, False),
    ("mxfp4", True, True, False),
    ("nvfp4", True, True, False),
))
def test_mx_grouped_swizzled_shared_matches_compiled_kernel(weights, gate, quantize, raw_gate):
    problem = Problem(
        weights=weights, activation_format=weights, swizzled=True, gate=gate, quantize_output=quantize,
        act_fn=None if raw_gate else "silu",
        S=64, E=4, N=1024, K=2048,
    )
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[problem.weights], problem.E)
    kernel = internals.grouped.mx_dynamic_matmul_grouped_kernel
    launch = capture_launch(
        kernel, _op, problem, "grouped", a, ids, b, scales, global_scale,
        output_dtype=torch.float32 if raw_gate else None,
    )
    configs = [
        config for config in configs_without_shared_memory_pruning(kernel, launch)
        if not config.kwargs["SWAP_AB"] and config.kwargs["BLOCK_SIZE_M"] == 128
        and config.kwargs["BLOCK_SIZE_N"] in ((128,) if gate else (128, 256))
        and config.kwargs["BLOCK_SIZE_K"] == 128
        and (config.num_warps, config.num_stages) in ((2, 2), (4, 4 if raw_gate else 5), (16, 2))
    ]
    assert {config.kwargs["PIPELINE"] for config in configs} == {"k_loop", "tile_loop", "flattened"}
    for config in configs:
        compiled = allocate_config(kernel, config, launch)
        meta = config.kwargs
        if meta["PIPELINE"] != "k_loop" and meta["PACKED_SCHEDULE"]:
            bm, bn, bk = (meta[f"BLOCK_SIZE_{axis}"] for axis in "MNK")
            rows = shared.weight_rows(launch, bn)
            stages = config.num_stages
            scale_cols = bk // launch["SCALE_GROUP_K"]
            completion = 8 if internals.scheduling.single_buffered_acc(meta["PIPELINE"], rows) else 16
            assert_shared_allocations(
                compiled, config,
                (
                    stages * bm * shared.k_bytes(launch["A"], bk),
                    stages * rows * shared.k_bytes(launch["B"], bk),
                    stages * bm * scale_cols,
                    stages * rows * scale_cols,
                ),
                (8 * stages, 8 * stages, completion, completion),
            )
        predicted = internals.pruning.grouped.mx_grouped_smem(config, launch)
        assert predicted == compiled.shared, (str(config), predicted, compiled.shared)
        assert internals.pruning.grouped.mx_grouped_tmem(config, launch) == compiled.tmem, str(config)


@requires_triton_38
@pytest.mark.parametrize("weights,k", (("mxfp4", 64), ("mxfp8", 96), ("nvfp4", 96)))
def test_mx_grouped_software_dot_tensor_memory(weights, k):
    problem = Problem(weights=weights, activation_format=weights, gate=True, S=128, E=4, N=1024, K=k)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    kernel = internals.grouped.mx_dynamic_matmul_grouped_kernel
    launch = capture_launch(kernel, _op, problem, "grouped", a, ids, b, scales, global_scale)
    with patch.object(shared, "TMEM_COLUMNS", float("inf")):
        candidates = configs_without_shared_memory_pruning(kernel, launch)
    configs = [
        c for c in candidates if c.kwargs["COMPUTE_MODE"] == "dot"
        and c.kwargs.get("GROUP_SIZE_M") in (None, 1) and c.num_stages == 2
        and c.kwargs["BLOCK_SIZE_M"] in (64, 128) and c.kwargs["BLOCK_SIZE_N"] in (32, 256)
        and c.num_warps in (2, 4, 8)
    ]
    assert configs
    kept = {repr(c) for c in kernel.early_config_prune(kernel.configs, launch)}
    for c in configs:
        actual = allocate_config(kernel, c, launch)
        predicted = internals.pruning.grouped.mx_grouped_tmem(c, launch)
        assert predicted == actual.tmem, (str(c), predicted, actual.tmem)
        assert (repr(c) in kept) == (actual.tmem <= shared.TMEM_COLUMNS), str(c)


@pytest.mark.slow
@requires_triton_38
@pytest.mark.parametrize("gate", (False, True))
@pytest.mark.parametrize("weights,dtype", (
    ("mxfp8", torch.bfloat16), ("mxfp8", torch.float32), ("mxfp8", torch.float8_e4m3fn),
    ("mxfp4", torch.bfloat16), ("mxfp4", torch.float32), ("nvfp4", torch.bfloat16), ("nvfp4", torch.float32),
))
@pytest.mark.parametrize("sorted_rows", (False, True))
def test_mx_grouped_software_dot_shared_matches_compiled_limit(gate, weights, dtype, sorted_rows):
    problem = Problem(
        weights=weights, activation_format=weights, gate=gate, bias=gate, S=128, E=4, N=1024,
        K=64 if weights == "mxfp4" else 96,
        quantize_output=dtype == torch.float8_e4m3fn,
    )
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[problem.weights], problem.E)
    kernel = internals.grouped.mx_dynamic_matmul_grouped_kernel
    if sorted_rows:
        starts, gather, _ = internals.scheduling.compute_grouped_scheduling(ids, problem.E, 1)
        launch = capture_launch(
            kernel, finegrained_kernels.matmul_grouped, a[gather.long()], b, None, scales,
            expert_start=starts, b_global_scale=global_scale, activation_format=weights, gate=gate,
            quantize_output=problem.quantize_output, output_dtype=None if problem.quantize_output else dtype,
        )
    else:
        launch = capture_launch(kernel, _op, problem, "grouped", a, ids, b, scales, global_scale, output_dtype=dtype)
    grouped = internals.pruning.grouped
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs["COMPUTE_MODE"] == "dot" and not c.kwargs["PACKED_SCHEDULE"]
        and (weights == "mxfp8" or shared.tcgen05_dot(c.kwargs["BLOCK_SIZE_M"], c.num_warps))
        and (weights != "mxfp4" or not shared.tma_operands(c)[0])
    ]
    assert_compiled_shared_limit(
        kernel, launch, grouped.mx_grouped_smem, configs=configs, tensor_memory=grouped.mx_grouped_tmem,
        mma_path=lambda c: (c.kwargs["BLOCK_SIZE_M"], c.num_warps),
    )


@requires_triton_38
@pytest.mark.parametrize("weights", ("mxfp4", "mxfp8", "nvfp4"))
@pytest.mark.parametrize(
    "quantization,swizzled", (("inline_quant", False), ("offline_quant", False), ("inline_quant", True))
)
def test_mx_dense_shared_matches_compiled_limit(weights, quantization, swizzled):
    problem = Problem(weights=weights, S=128, E=4, N=1024, K=2048, swizzled=swizzled)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    kernel = internals.matmul.mx_dynamic_matmul_kernel
    with patch.object(internals.matmul.mx_dynamic_matmul.paths, "forced", quantization):
        launch = capture_launch(kernel, _op, problem, "matmul", a, ids, b, scales, global_scale)
    assert (launch["A"].dtype == a.dtype) == (quantization == "inline_quant")
    candidates = configs_without_shared_memory_pruning(kernel, launch)
    if weights == "mxfp4" and quantization == "inline_quant":
        # The four-warp decode worker can lower at BN x BK = 16,384.
        width = {
            c.kwargs["BLOCK_SIZE_K"]
            for c in candidates if c.kwargs["WARP_SPEC"] and all(shared.tma_operands(c))
            and c.kwargs["BLOCK_SIZE_M"] == 64 and c.kwargs["BLOCK_SIZE_N"] == 32
            and c.num_warps == 4 and c.num_stages == 2
        }
        assert width == {512}
    configs = [
        c for c in candidates
        if c.kwargs["COMPUTE_MODE"] == "dot_scaled"
        and (
            not c.kwargs["WARP_SPEC"]
            or quantization == "inline_quant" and c.kwargs["BLOCK_SIZE_M"] < 64
        )
        and c.kwargs["A_MEMORY_MODE"] == c.kwargs["B_MEMORY_MODE"] == "host_descriptor"
        and c.kwargs["BLOCK_SIZE_M"] in (32, 64, 128) and c.kwargs["BLOCK_SIZE_N"] in (32, 128)
        and c.kwargs["BLOCK_SIZE_K"] in (128, 256, 512) and c.num_warps in (4, 8) and c.num_stages in (2, 6)
    ]
    kept = {repr(config) for config in kernel.early_config_prune(kernel.configs, launch)}
    fits = set()
    for config in configs:
        compiled = allocate_config(kernel, config, launch)
        predicted = dense.mx_dynamic_2d_smem(config, launch)
        actual = compiled.shared
        assert predicted == actual, (str(config), predicted, actual)
        fit = actual <= shared.sm_shared_memory_limit()
        fits.add(fit)
        assert (repr(config) in kept) == fit, config
    assert fits == {False, True}


@pytest.mark.slow
@requires_triton_38
@pytest.mark.parametrize(
    "weights,dtype,compute_mode",
    tuple((weight, dtype, "dot") for weight in ("mxfp4", "mxfp8", "nvfp4")
          for dtype in (torch.bfloat16, torch.float16, torch.float32))
    + tuple((weight, torch.bfloat16, "dot_scaled") for weight in ("mxfp4", "mxfp8")),
)
@pytest.mark.parametrize("gate", (False, True))
def test_mx_weight_only_2d_shared_matches_compiled_limit(weights, gate, dtype, compute_mode):
    problem = Problem(
        weights=weights, activation_format="bf16", gate=gate, S=256, N=2048, K=2048, dtype=dtype,
    )
    a, _ = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    kernel = internals.matmul.mx_weight_only_matmul_2d_kernel
    launch = capture_launch(
        kernel, internals.matmul.mx_weight_only_matmul_2d, a, b[0], scales[0],
        output_dtype=dtype, gate=gate, b_global_scale=global_scale[:1] if global_scale is not None else None,
    )
    with patch.object(shared, "TMEM_COLUMNS", float("inf")):
        configs = [
            c for c in configs_without_shared_memory_pruning(kernel, launch)
            if c.kwargs["COMPUTE_MODE"] == compute_mode and not c.kwargs["WARP_SPEC"] and not c.kwargs["SWAP_AB"]
        ]
    assert_compiled_shared_limit(
        kernel, launch, dense.mx_weight_only_2d_smem, configs=configs, tensor_memory=dense.mx_weight_only_2d_tmem,
    )


@requires_triton_38
@pytest.mark.parametrize("weight,offset", (
    ("mxfp4", "A"), ("mxfp8", "A"), ("nvfp4", "A"), ("nvfp4", "B"), ("nvfp4", "AB"),
))
@pytest.mark.parametrize("gate", (False, True))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
def test_mx_weight_only_offset_shared_matches_compiled_limit(weight, gate, dtype, offset):
    problem = Problem(weights=weight, activation_format="bf16", gate=gate, S=256, N=1024, K=2048, dtype=dtype)
    a, _ = _routed(problem)
    if "A" in offset:
        a = a.new_empty(a.numel() + 1)[1:].view_as(a)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weight], problem.E)
    if "B" in offset:
        b = b.new_empty(b.numel() + 1)[1:].view_as(b)
    kernel = internals.matmul.mx_weight_only_matmul_2d_kernel
    launch = capture_launch(
        kernel, internals.matmul.mx_weight_only_matmul_2d, a, b[0], scales[0],
        output_dtype=torch.float32 if gate else dtype, gate=gate, save_pre_activation=gate,
        b_global_scale=global_scale[:1] if global_scale is not None else None,
    )
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs["COMPUTE_MODE"] == "dot" and not c.kwargs["WARP_SPEC"] and not c.kwargs["SWAP_AB"]
        and ("B" not in offset or shared.tcgen05_dot(c.kwargs["BLOCK_SIZE_M"], c.num_warps))
    ]
    assert_compiled_shared_limit(
        kernel, launch, dense.mx_weight_only_2d_smem, configs=configs, tensor_memory=dense.mx_weight_only_2d_tmem,
    )


@pytest.mark.slow
@requires_triton_38
@pytest.mark.parametrize("weights", ("mxfp4", "mxfp8"))
def test_mx_weight_only_grouped_shared_matches_compiled_kernel(weights):
    problem = Problem(weights=weights, activation_format="bf16", gate=True, S=128, E=4, N=1024, K=1024)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    kernel = internals.grouped.mx_weight_only_matmul_grouped_kernel
    launch = capture_launch(kernel, _op, problem, "grouped", a, ids, b, scales, global_scale)
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if not c.kwargs["WARP_SPEC"] and c.kwargs["COMPUTE_MODE"] != "scalar"
        and c.kwargs["BLOCK_SIZE_M"] in (16, 64) and c.kwargs["BLOCK_SIZE_N"] == 32
        and c.kwargs["BLOCK_SIZE_K"] == 128 and c.num_warps in (4, 8) and c.num_stages in (2, 5)
    ]
    assert configs
    for config in configs:
        compiled = allocate_config(kernel, config, launch)
        predicted = internals.pruning.grouped.mx_weight_only_grouped_smem(config, launch)
        assert predicted == compiled.shared, (str(config), predicted, compiled.shared)


@requires_triton_38
@pytest.mark.parametrize("cuda_arch,weights", [
    (80, "mxfp4"),
    *product((89, 90, 100, 120), ("mxfp4", "mxfp8", "nvfp4")),
    *(pytest.param(121, weights, marks=requires_triton_39) for weights in ("mxfp4", "mxfp8", "nvfp4")),
])
@pytest.mark.parametrize("dtype,gathered,gate", [
    (torch.bfloat16, False, False), (torch.float16, True, True), (torch.float32, False, True),
])
def test_mx_weight_only_grouped_scalar_shared(cuda_arch, weights, dtype, gathered, gate):
    experts, n, k = 8, 1024, 1024
    a = torch.zeros((1, k), dtype=dtype)
    b, scales, global_scale = WEIGHTS[weights]["make"](n * (2 if gate else 1), k, experts)
    starts = torch.ones(experts + 1, dtype=torch.int32)
    starts[0] = 0
    index = torch.zeros(1, dtype=torch.int32) if gathered else None
    kernel = internals.grouped.mx_weight_only_matmul_grouped_kernel
    launch = capture_launch(
        kernel, internals.grouped.mx_weight_only_matmul_grouped, a, b, scales, starts,
        gate=gate, gather_idx=index, scatter_idx=index, b_global_scale=global_scale,
    )
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs["COMPUTE_MODE"] == "scalar" and c.num_stages == 2
    ]
    grouped = internals.pruning.grouped
    model = grouped.mx_weight_only_grouped_smem
    assert_compiled_shared_limit(
        kernel, launch, model, configs=configs,
        tensor_memory=grouped.mx_weight_only_grouped_tmem, mma_path=lambda c: c.num_warps,
    )
    # Exercise the scalar decision alongside the unmodeled MMA configurations.
    with patch.object(shared, "sm_shared_memory_limit", return_value=1024):
        kept = {repr(c) for c in kernel.early_config_prune(kernel.configs, launch)}
    assert all((repr(c) in kept) == (model(c, launch) <= 1024) for c in configs)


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


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (80, 89, 90, 100, 120, sm121))
@pytest.mark.parametrize(
    "layout,offset,output_dtype",
    (
        ("dense", "", None), ("sorted", "", None), ("scattered", "", None), ("accumulate", "", None),
        ("dense", "A", None), ("sorted", "A", None), ("scattered", "B", None),
        ("dense", "", torch.float32), ("dense", "A", torch.float32),
    ),
)
@pytest.mark.parametrize("cast", ("none", "activation", "weight", "both"))
def test_full_precision_dgrad_matches_compiled_memory(layout, offset, output_dtype, cast, cuda_arch):
    _assert_full_precision_dgrad_shared(layout, offset, output_dtype, cast, cuda_arch)


def _pad_operand_rows(tensor, padding_bytes):
    cols = tensor.shape[-1]
    padded_cols = cols + padding_bytes // tensor.element_size()
    return tensor.new_empty((*tensor.shape[:-1], padded_cols))[..., :cols]


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (90,))
@pytest.mark.parametrize("layout", ("dense", "scattered"))
@pytest.mark.parametrize("pad_operands", ("A", "B", "AB"))
def test_hopper_full_precision_dgrad_row_padding(layout, pad_operands, cuda_arch):
    _assert_full_precision_dgrad_shared(layout, "", None, "both", cuda_arch, pad_operands=pad_operands)


def _assert_full_precision_dgrad_shared(layout, offset, output_dtype, cast, cuda_arch, *, pad_operands=""):
    n = k = 1024
    grouped = layout != "dense"
    backward = internals.backward
    dgrad = internals.pruning.dgrad
    dy_dtype = torch.float16 if cast in ("activation", "both") else torch.bfloat16
    weight_dtype = torch.float16 if cast in ("weight", "both") else torch.bfloat16
    wide_activation = cuda_arch == 90 and offset == "A" and cast in ("activation", "both")
    tokens = 256 if grouped else 64 if wide_activation else 16
    dy = torch.zeros((tokens, n), dtype=dy_dtype)
    weight = torch.zeros((4, n, k) if grouped else (n, k), dtype=weight_dtype)
    if offset == "A":
        dy = dy.new_empty(dy.numel() + 1)[1:].view_as(dy)
    if offset == "B":
        weight = weight.new_empty(weight.numel() + 1)[1:].view_as(weight)
    if "A" in pad_operands:
        dy = _pad_operand_rows(dy, 32)
    if "B" in pad_operands:
        weight = _pad_operand_rows(weight, 32)
    if grouped:
        expert_start = torch.arange(5, dtype=torch.int32) * 64
        order = torch.arange(dy.shape[0], dtype=torch.int32)
        indices = {}
        if layout == "scattered":
            indices = {"gather_idx": order, "scatter_idx": order}
        elif layout == "accumulate":
            indices = {"gather_idx": order // 2, "routed_idx": order, "num_input_rows": dy.shape[0] // 2}
        kernel = backward.dgrad_matmul_grouped_kernel
        launch = capture_launch(kernel, backward.dgrad_matmul_grouped, dy, weight, None, expert_start, 32, 1, **indices)
    else:
        kernel = backward.dgrad_matmul_2d_kernel
        launch = capture_launch(kernel, backward.dgrad_matmul_2d, dy, weight, None, 32, 1, output_dtype=output_dtype)
    limit = shared.sm_shared_memory_limit()
    with patch.object(shared, "TMEM_COLUMNS", float("inf")):
        configs = configs_without_shared_memory_pruning(kernel, launch)
    kept = {repr(config) for config in kernel.early_config_prune(kernel.configs, launch)}
    if cuda_arch == 90:
        narrow_subtiles = [
            c for c in configs if c.kwargs.get("N_SUBTILES", 1) > 1
            and c.kwargs["BLOCK_SIZE_M"] < 64 and c.kwargs.get("WARP_SPEC") and not c.kwargs.get("SWAP_AB")
        ]
        assert all(dgrad.dgrad_mma_smem(c, launch) is not None for c in narrow_subtiles)
        configs = [config for config in configs if dgrad.dgrad_mma_smem(config, launch) is not None]
    assert configs
    mma_path = dgrad.dgrad_wgmma if cuda_arch == 90 else dgrad.dgrad_tcgen05
    witnesses = list(allocation_cases(configs, launch, dgrad.dgrad_mma_smem, limit, mma_path=mma_path))
    if wide_activation:
        # A wide WGMMA tile exchanges the FP16 activation in a single panel.
        witnesses.extend(
            c for c in configs if c.num_warps == 16 and c.num_stages == 6 and shared.tma_operands(c)[1]
            and (c.kwargs["BLOCK_SIZE_M"], c.kwargs["BLOCK_SIZE_N"], c.kwargs["BLOCK_SIZE_K"]) == (128, 256, 64)
        )
    if cuda_arch == 90 and offset == "A" and not grouped and not wide_activation:
        witnesses.extend(
            c for c in configs if c.kwargs.get("SWAP_AB") and c.num_warps == 2 and c.num_stages == 2
            and shared.tma_operands(c) == (False, False)
            and (c.kwargs["BLOCK_SIZE_M"], c.kwargs["BLOCK_SIZE_N"], c.kwargs["BLOCK_SIZE_K"]) == (16, 32, 64)
        )
    for config in witnesses:
        actual = allocate_config(kernel, config, launch)
        predicted = (dgrad.dgrad_mma_smem(config, launch), dgrad.dgrad_mma_tmem(config, launch))
        assert predicted == (actual.shared, actual.tmem), (str(config), predicted, actual[:2])
        assert (repr(config) in kept) == (actual.shared <= limit and actual.tmem <= shared.TMEM_COLUMNS), str(config)


@requires_triton_38
@pytest.mark.parametrize("layout", ("dense", "sorted", "scattered"))
@pytest.mark.parametrize(
    "weights,swizzled,use_global_scale",
    tuple(
        (weights, False, False)
        for weights in (
            "fp8_tensor", "fp8_128x128", "fp8_128x128_ue8m0", "mxfp4", "mxfp8", "nvfp4", "int2", "int4", "int8",
        )
    ) + (("mxfp4", True, False), ("mxfp8", True, False), ("nvfp4", True, False), ("nvfp4", False, True)),
)
def test_quantized_dgrad_matches_compiled_memory(layout, weights, swizzled, use_global_scale):
    backward = internals.backward
    n = k = 1024
    grouped = layout != "dense"
    experts = 4 if grouped else 1
    w, scales, global_scale = WEIGHTS[weights]["make"](n, k, experts)
    global_scale = global_scale if use_global_scale else None
    bits = int(weights.removeprefix("int")) if weights.startswith("int") else 0
    if swizzled:
        scales = swizzle_mx_scales(scales)
    if bits:
        group, row_div = k // scales.shape[-1], 1
    else:
        w, scales, group, row_div = backward._dgrad_operands(w, scales)
    dy = torch.zeros((256 if grouped else 16, n), dtype=torch.bfloat16)
    if grouped:
        start = torch.arange(experts + 1, dtype=torch.int32) * 64
        kernel = backward.dgrad_matmul_grouped_kernel
        # The wrapper swaps the forward's maps. The dgrad A descriptor gathers rows.
        order = torch.arange(dy.shape[0], dtype=torch.int32) if layout == "scattered" else None
        launch = capture_launch(
            kernel, backward.dgrad_matmul_grouped, dy, w, scales, start, group, row_div, int_bits=bits,
            gather_idx=order, scatter_idx=order, w_global_scale=global_scale,
        )
    else:
        kernel = backward.dgrad_matmul_2d_kernel
        scales = scales if swizzled else scales[0]
        launch = capture_launch(
            kernel, backward.dgrad_matmul_2d, dy, w[0], scales, group, row_div, int_bits=bits,
            w_global_scale=global_scale.flatten()[0] if global_scale is not None else None,
        )
    with patch.object(shared, "sm_shared_memory_limit", return_value=float("inf")):
        kept = {repr(config) for config in kernel.early_config_prune(kernel.configs, launch)}
        with patch.object(shared, "TMEM_COLUMNS", float("inf")):
            configs = configs_without_shared_memory_pruning(kernel, launch)
    dgrad = internals.pruning.dgrad
    sample = [
        c for c in configs if c.num_stages == 2 and c.num_warps == 4 and c.kwargs.get("GROUP_SIZE_M") in (None, 1)
        and c.kwargs["BLOCK_SIZE_M"] in (64, 128) and c.kwargs["BLOCK_SIZE_N"] == 128
        and c.kwargs["BLOCK_SIZE_K"] in (64, 512)
        and c.kwargs["A_MEMORY_MODE"] == c.kwargs["B_MEMORY_MODE"] == "host_descriptor"
    ]
    assert sample
    for config in sample:
        actual = allocate_config(kernel, config, launch).tmem
        assert dgrad.dgrad_mma_tmem(config, launch) == actual, str(config)
        assert (repr(config) in kept) == (actual <= shared.TMEM_COLUMNS), str(config)

    limit = shared.sm_shared_memory_limit()
    fits = {repr(config) for config in kernel.early_config_prune(kernel.configs, launch)}
    modeled = [c for c in configs if dgrad.dgrad_mma_smem(c, launch) is not None]
    selected = list(allocation_cases(modeled, launch, dgrad.dgrad_mma_smem, limit, mma_path=dgrad.dgrad_tcgen05))
    assert selected
    if weights in ("fp8_tensor", "fp8_128x128"):
        descriptor_subtiles = [
            c for c in configs if c.kwargs.get("N_SUBTILES", 1) == 2
            and dgrad.dgrad_tcgen05(c) and shared.tma_operands(c)[1]
        ]
        assert {shared.tma_operands(c) for c in descriptor_subtiles} == {(True, True), (False, True)}
        modeled_ids = {id(c) for c in modeled}
        assert all(id(c) in modeled_ids for c in descriptor_subtiles)
        # This interior tile fits memory but the older pipeline needs 36 warps.
        if layout != "scattered":
            wide_worker = any(
                shared.tma_operands(c) == (False, True) and c.num_warps == 8 and c.num_stages == 2
                and (c.kwargs["BLOCK_SIZE_M"], c.kwargs["BLOCK_SIZE_N"], c.kwargs["BLOCK_SIZE_K"]) == (64, 128, 128)
                for c in descriptor_subtiles
            )
            assert wide_worker == shared.is_triton_greater_or_equal("3.9")
    if bits in (2, 4) or weights in ("mxfp4", "mxfp8", "nvfp4", "fp8_128x128_ue8m0") and not swizzled:
        dual_descriptor = [
            c for c in configs if c.kwargs.get("N_SUBTILES", 1) == 2
            and dgrad.dgrad_tcgen05(c) and all(shared.tma_operands(c))
        ]
        assert dual_descriptor
        assert all(dgrad.dgrad_mma_smem(c, launch) is not None for c in dual_descriptor)
    if not grouped and weights == "mxfp8":
        # A small sliced dot materializes the full exponent-layout conversion.
        selected.extend(
            c for c in modeled
            if c.kwargs.get("K_SLICES") == 4 and c.kwargs["B_MEMORY_MODE"] == "host_descriptor"
            and (c.kwargs["BLOCK_SIZE_M"], c.kwargs["BLOCK_SIZE_N"], c.kwargs["BLOCK_SIZE_K"]) == (16, 64, 64)
            and c.num_warps == 4 and c.num_stages == 2
        )
    if weights in ("mxfp4", "nvfp4") and not grouped:
        # Eight warps exchange a full narrow decoded subtile.
        selected.extend(
            c for c in modeled if c.kwargs.get("N_SUBTILES", 1) == 2
            and (c.kwargs["BLOCK_SIZE_M"], c.kwargs["BLOCK_SIZE_N"], c.kwargs["BLOCK_SIZE_K"]) == (64, 32, 64)
            and c.num_warps == 8 and c.num_stages == 2
        )
    if grouped and weights == "mxfp8" and not swizzled:
        # The FP32 store can outlive the activation-descriptor pipeline.
        selected.extend(
            c for c in modeled if c.kwargs["WARP_SPEC"] and shared.tma_operands(c) == (True, False)
            and (c.kwargs["BLOCK_SIZE_M"], c.kwargs["BLOCK_SIZE_N"], c.kwargs["BLOCK_SIZE_K"]) == (128, 32, 512)
            and c.num_warps == 4 and c.num_stages == 2
        )
    for config in selected:
        actual = allocate_config(kernel, config, launch)
        predicted = (dgrad.dgrad_mma_smem(config, launch), dgrad.dgrad_mma_tmem(config, launch))
        assert predicted == (actual.shared, actual.tmem), (str(config), predicted, actual[:2])
        assert (repr(config) in fits) == (actual.shared <= limit and actual.tmem <= shared.TMEM_COLUMNS), str(config)


@requires_triton_38
@pytest.mark.parametrize(
    "cuda_arch,weights,offset,zero_group,act_order",
    tuple((arch, weights, False, None, False) for arch in (80, 89) for weights in ("int2", "int4", "int8"))
    + tuple((80, "mxfp4", offset, None, False) for offset in (False, True))
    + tuple((89, weights, False, None, False) for weights in (
        "fp8_tensor", "fp8_128x128", "fp8_128x128_ue8m0", "mxfp4", "mxfp8", "nvfp4",
    ))
    + tuple(
        (90, weights, offset, None, False)
        for weights in (
            "fp8_tensor", "fp8_128x128", "mxfp4", "nvfp4", "mxfp8", "fp8_128x128_ue8m0", "int2", "int4", "int8",
        )
        for offset in (False, True)
    )
    + tuple(
        pytest.param(arch, weights, offset, None, False, marks=requires_triton_39 if arch == 121 else ())
        for arch in (120, 121)
        for weights in (
            "fp8_tensor", "fp8_128x128", "mxfp4", "nvfp4", "mxfp8", "fp8_128x128_ue8m0", "int2", "int4", "int8",
        )
        for offset in (False, True)
    )
    + tuple(
        pytest.param(arch, weights, offset, group, act_order, marks=requires_triton_39 if arch == 121 else ())
        for arch in (90, 120, 121)
        for weights in ("int2", "int4", "int8")
        for offset, group, act_order in ((False, 32, False), (True, 128, False), (False, None, True), (True, 32, True))
    ),
)
@pytest.mark.parametrize("layout", ("dense", "sorted", "scattered"))
def test_cross_target_quantized_dgrad_shared_matches_compiled_limit(
    cuda_arch, weights, offset, zero_group, act_order, layout,
):
    _assert_quantized_dgrad_shared(cuda_arch, weights, offset, layout, zero_group=zero_group, act_order=act_order)


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (80, 89))
@pytest.mark.parametrize("layout", ("dense", "sorted", "scattered"))
@pytest.mark.parametrize("offset", (False, True))
def test_mxfp4_dgrad_bf16_shared_matches_compiled_limit(cuda_arch, layout, offset):
    _assert_quantized_dgrad_shared(cuda_arch, "mxfp4", offset, layout, input_dtype=torch.bfloat16)


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (90, 120, sm121))
@pytest.mark.parametrize("weights,zero_dtype", (("int2", torch.uint8), ("int4", torch.uint8), ("int4", None)))
@pytest.mark.parametrize("layout", ("dense", "scattered"))
def test_dgrad_integer_dequantization_shared_matches_compiled_limit(cuda_arch, weights, zero_dtype, layout):
    _assert_quantized_dgrad_shared(
        cuda_arch, weights, False, layout, zero_group=128 if zero_dtype else None,
        zero_dtype=zero_dtype, round_to_fp8=zero_dtype is None,
    )


@requires_triton_38
@pytest.mark.parametrize(
    "cuda_arch,weights,zero_dtype,act_order",
    (
        (80, "int2", torch.uint8, False),
        (80, "int4", torch.int32, True),
        (89, "int2", torch.uint8, False),
        (89, "int8", torch.int32, True),
        (89, "int4", None, False),
    ),
)
@pytest.mark.parametrize("layout", ("dense", "scattered"))
def test_sm8x_dgrad_integer_qparams_shared_matches_compiled_limit(cuda_arch, weights, zero_dtype, act_order, layout):
    _assert_quantized_dgrad_shared(
        cuda_arch, weights, False, layout, zero_group=128 if zero_dtype is not None else None,
        zero_dtype=zero_dtype, act_order=act_order, round_to_fp8=zero_dtype is None,
    )


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (120, sm121))
@pytest.mark.parametrize("layout", ("dense", "sorted", "scattered"))
@pytest.mark.parametrize("offset", (False, True))
def test_sm12x_dgrad_integer_warp_specialized_shared_matches_compiled_limit(cuda_arch, layout, offset):
    _assert_quantized_dgrad_shared(cuda_arch, "int8", offset, layout, warp_specialized=True)


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (90,))
@pytest.mark.parametrize("weights", ("int4", "mxfp4", "nvfp4", "mxfp8", "fp8_128x128", "fp8_128x128_ue8m0"))
@pytest.mark.parametrize("layout", ("dense", "scattered"))
def test_hopper_quantized_warp_specialized_shared_matches_compiled_limit(cuda_arch, weights, layout):
    _assert_quantized_dgrad_shared(cuda_arch, weights, False, layout, warp_specialized=True)


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (90,))
@pytest.mark.parametrize("weights", ("fp8_tensor", "int8"))
def test_hopper_quantized_sliced_shared_matches_compiled_limit(cuda_arch, weights):
    n, k = 1024, 2048
    backward = internals.backward
    kernel = backward.dgrad_matmul_2d_kernel
    weight, scales, _ = WEIGHTS[weights]["make"](n, k, 1)
    if weights == "int8":
        bits, group, row_div = 8, k // scales.shape[-1], 1
    else:
        bits = 0
        weight, scales, group, row_div = backward._dgrad_operands(weight, scales)
    dy = torch.zeros((16, n), dtype=torch.bfloat16)
    launch = capture_launch(kernel, backward.dgrad_matmul_2d, dy, weight[0], scales[0], group, row_div, int_bits=bits)
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs.get("K_SLICES", 1) > 1
    ]
    assert_compiled_shared_limit(
        kernel, launch, internals.pruning.dgrad.dgrad_mma_smem, configs=configs,
        mma_path=lambda c: (c.num_warps, c.kwargs["K_SLICES"]),
    )


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (90,))
@pytest.mark.parametrize("weights", ("fp8_tensor", "int4", "mxfp4"))
@pytest.mark.parametrize("layout", ("dense", "sorted", "scattered"))
def test_hopper_quantized_two_subtile_shared_matches_compiled_limit(cuda_arch, weights, layout):
    _assert_quantized_dgrad_shared(
        cuda_arch, weights, False, layout,
        warp_specialized=True, input_dtype=torch.bfloat16, subtiles=2,
    )


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (100,))
@pytest.mark.parametrize("weights", ("int2", "int4", "int8", "fp8_tensor", "mxfp4"))
@pytest.mark.parametrize("layout", ("dense", "sorted", "scattered"))
def test_sm10x_quantized_warp_mma_shared_matches_compiled_limit(cuda_arch, weights, layout):
    _assert_quantized_dgrad_shared(
        cuda_arch, weights, False, layout, warp_specialized=True, input_dtype=torch.bfloat16,
    )


@requires_triton_39
@pytest.mark.parametrize("cuda_arch", (100,))
@pytest.mark.parametrize("weights", ("int2", "int4", "int8"))
@pytest.mark.parametrize("layout", ("dense", "sorted", "scattered"))
def test_sm10x_integer_tcgen05_activation_descriptor_shared(cuda_arch, weights, layout):
    _assert_quantized_dgrad_shared(
        cuda_arch, weights, False, layout, warp_specialized=True, tcgen05=True, input_dtype=torch.bfloat16,
    )


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (90,))
@pytest.mark.parametrize(
    "weight,group",
    (("int2", 128), ("int4", 32), ("int8", 128), ("fp8_tensor", None), ("mxfp8", None)),
)
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
def test_hopper_quantized_warpgroup_shared_matches_compiled_limit(cuda_arch, weight, group, dtype):
    n, k = 1024, 2048
    quantization = {} if group is None else {"group": group}
    w, scales, _ = WEIGHTS[weight]["make"](n, k, 1, **quantization)
    backward = internals.backward
    bits = int(weight.removeprefix("int")) if group is not None else 0
    if bits:
        row_div = 1
    else:
        w, scales, group, row_div = backward._dgrad_operands(w, scales)
    kernel = backward.dgrad_matmul_2d_kernel
    dy = torch.zeros((16, n), dtype=dtype)
    launch = capture_launch(
        kernel, backward.dgrad_matmul_2d, dy, w[0], scales[0], group, row_div,
        int_bits=bits, output_dtype=torch.float32 if dtype == torch.float16 else torch.bfloat16,
    )
    configs = []
    for c in configs_without_shared_memory_pruning(kernel, launch):
        m = c.kwargs
        if not (c.num_warps == 4 and all(shared.tma_operands(c)) and m["WARP_SPEC"]):
            continue
        if m["BLOCK_SIZE_M"] != 64 or m.get("N_SUBTILES", 1) != 1:
            continue
        bn, bk = m["BLOCK_SIZE_N"], m["BLOCK_SIZE_K"]
        if bits and bk <= 128 and bn * max(1, bk // group) <= 64 or not bits and (bn, bk) == (32, 64):
            configs.append(c)
    assert_compiled_shared_limit(kernel, launch, internals.pruning.dgrad.dgrad_mma_smem, configs=configs)
    if group == 32 and bits:
        boundary = next(c for c in configs if (c.kwargs["BLOCK_SIZE_N"], c.kwargs["BLOCK_SIZE_K"]) == (32, 64))
        broken = internals.compat.clone_config(boundary, BLOCK_SIZE_K=128)
        assert internals.pruning.grouped.dgrad_subtile_pruner()([boundary, broken], launch) == [boundary]


@requires_triton_38
@pytest.mark.parametrize("cuda_arch,weights", ((80, "int4"), (89, "int4"), (90, "mxfp8"), (120, "fp8_128x128")))
@pytest.mark.parametrize("layout", ("dense", "scattered"))
@pytest.mark.parametrize("pad_operands", ("A", "B", "AB"))
def test_dgrad_quantized_row_padding_shared_matches_compiled_limit(cuda_arch, weights, layout, pad_operands):
    _assert_quantized_dgrad_shared(cuda_arch, weights, False, layout, pad_operands=pad_operands)


def _assert_quantized_dgrad_shared(
    cuda_arch, weights, offset, layout, *,
    zero_group=None, zero_dtype=torch.int32, act_order=False, round_to_fp8=False, warp_specialized=False,
    pad_operands="", input_dtype=torch.float16, tcgen05=False, subtiles=None,
):
    n, k = 1024, 2048
    experts = 1 if layout == "dense" else 4
    scale_args = {} if zero_group is None else {"group": zero_group}
    weight, scales, global_scale = WEIGHTS[weights]["make"](n, k, experts, **scale_args)
    zeros = torch.zeros_like(scales, dtype=zero_dtype) if zero_group is not None else None
    order_k = torch.arange(k, dtype=torch.int32).repeat(experts, 1) if act_order else None
    if round_to_fp8:
        global_scale = torch.ones(experts, dtype=torch.float32)
    dy = torch.zeros((16 if layout == "dense" else 256, n), dtype=input_dtype)
    if offset:
        dy = dy.new_empty(dy.numel() + 1)[1:].view_as(dy)
    backward = internals.backward
    bits = int(weights.removeprefix("int")) if weights.startswith("int") else 0
    if bits:
        group_k, row_div = k // scales.shape[-1], 1
    else:
        weight, scales, group_k, row_div = backward._dgrad_operands(weight, scales)
    if "A" in pad_operands:
        dy = _pad_operand_rows(dy, 16)
    if "B" in pad_operands:
        weight = _pad_operand_rows(weight, 16)
    if layout == "dense":
        kernel = backward.dgrad_matmul_2d_kernel
        launch = capture_launch(
            kernel, backward.dgrad_matmul_2d, dy, weight[0], scales[0], group_k, row_div,
            int_bits=bits, w_global_scale=global_scale, w_zero=None if zeros is None else zeros[0],
            perm=None if order_k is None else order_k[0],
        )
    else:
        order = torch.arange(dy.shape[0], dtype=torch.int32) if layout == "scattered" else None
        starts = torch.arange(experts + 1, dtype=torch.int32) * 64
        kernel = backward.dgrad_matmul_grouped_kernel
        launch = capture_launch(
            kernel, backward.dgrad_matmul_grouped, dy, weight, scales, starts, group_k, row_div,
            int_bits=bits, gather_idx=order, scatter_idx=order, w_global_scale=global_scale, w_zero=zeros, perm=order_k,
        )
    dgrad = internals.pruning.dgrad
    candidates = configs_without_shared_memory_pruning(kernel, launch)
    if layout != "dense" and (cuda_arch == 90 or bits and cuda_arch in (80, 89)):
        assert not any(c.num_warps == 4 and c.kwargs.get("WARP_SPEC") for c in candidates)
    configs = [
        c for c in candidates
        if bool(c.kwargs.get("WARP_SPEC")) == warp_specialized
        and (
            subtiles is None and warp_specialized and cuda_arch == 100 and not tcgen05
            or c.kwargs.get("N_SUBTILES", 1) == (subtiles or 1)
        )
        and (cuda_arch >= 90 or bits or weights == "mxfp4" or c.kwargs.get("SPLIT_K", 1) == 1)
        and (not warp_specialized or cuda_arch != 90 or c.num_warps >= 8)
        and (
            cuda_arch >= 120 and weights in ("fp8_tensor", "fp8_128x128", "mxfp4", "nvfp4")
            or not c.kwargs.get("SWAP_AB") and c.kwargs.get("K_SLICES", 1) == 1
        )
    ]
    if tcgen05:
        configs = [c for c in configs if dgrad.dgrad_tcgen05(c) and shared.tma_operands(c) == (True, False)]
    elif warp_specialized and cuda_arch == 100:
        configs = [
            c for c in configs if not dgrad.dgrad_tcgen05(c)
            and (c.kwargs.get("N_SUBTILES", 1) > 1 or any(shared.tma_operands(c)))
        ]
    if subtiles == 2 and cuda_arch == 90:
        configs = [c for c in configs if not c.kwargs.get("PACKED_SCHEDULE")]
    mma_path = dgrad.dgrad_wgmma if cuda_arch == 90 else dgrad.dgrad_tcgen05

    def lowering(c):
        if pad_operands:
            return mma_path(c), c.kwargs.get("K_SLICES", 1)
        if subtiles == 2:
            bm, bn = (c.kwargs[f"BLOCK_SIZE_{axis}"] for axis in "MN")
            return mma_path(c), c.num_warps, shared.tma_operands(c)[0] or bm * bn >= 128 * c.num_warps
        return mma_path(c)

    assert_compiled_shared_limit(kernel, launch, dgrad.dgrad_mma_smem, configs=configs, mma_path=lowering)


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (120, sm121))
@pytest.mark.parametrize("weight", ("int2", "int4", "int8"))
@pytest.mark.parametrize("sliced", (False, True))
@pytest.mark.parametrize("offset", (False, True))
@pytest.mark.parametrize("group,dtype", ((32, torch.float16), (128, torch.float32)))
def test_sm12x_dgrad_integer_decode_shared_matches_compiled_limit(cuda_arch, weight, sliced, offset, group, dtype):
    n, k = 1024, 2048
    w, scales, _ = WEIGHTS[weight]["make"](n, k, 1, group=group)
    dy = torch.zeros((16, n), dtype=torch.bfloat16 if group == 32 else torch.float16)
    if offset:
        dy = dy.new_empty(dy.numel() + 1)[1:].view_as(dy)
    backward = internals.backward
    kernel = backward.dgrad_matmul_2d_kernel
    launch = capture_launch(
        kernel, backward.dgrad_matmul_2d, dy, w[0], scales[0], k // scales.shape[-1], 1,
        int_bits=int(weight.removeprefix("int")), output_dtype=dtype,
    )
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if not c.kwargs.get("WARP_SPEC")
        and (c.kwargs.get("K_SLICES", 1) > 1 if sliced else c.kwargs.get("SWAP_AB"))
    ]
    assert_compiled_shared_limit(
        kernel, launch, internals.pruning.dgrad.dgrad_mma_smem, configs=configs,
        mma_path=lambda c: (c.kwargs.get("K_SLICES", 1), sliced and c.num_warps == 4),
    )


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (90,))
@pytest.mark.parametrize("offset", (False, True))
@pytest.mark.parametrize("rows,group", ((8, 32), (16, 128)))
@pytest.mark.parametrize("weight", ("int2", "int4", "int8"))
@pytest.mark.parametrize("wgmma", (False, True))
def test_hopper_swapped_integer_dgrad_shared_matches_compiled_limit(cuda_arch, offset, rows, group, weight, wgmma):
    n, k = 1024, 2048
    w, scales, _ = WEIGHTS[weight]["make"](n, k, 1, group=group)
    dy = torch.zeros((rows, n), dtype=torch.float16 if offset else torch.bfloat16)
    if offset:
        dy = dy.new_empty(dy.numel() + 1)[1:].view_as(dy)
    backward = internals.backward
    kernel = backward.dgrad_matmul_2d_kernel
    launch = capture_launch(
        kernel, backward.dgrad_matmul_2d, dy, w[0], scales[0], group, 1,
        int_bits=int(weight.removeprefix("int")), output_dtype=torch.float32 if offset else torch.bfloat16,
    )
    dgrad = internals.pruning.dgrad
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if not c.kwargs.get("WARP_SPEC") and c.kwargs.get("SWAP_AB") and dgrad.dgrad_wgmma(c) == wgmma
    ]
    assert_compiled_shared_limit(kernel, launch, dgrad.dgrad_mma_smem, configs=configs, mma_path=dgrad.dgrad_wgmma)


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (90,))
@pytest.mark.parametrize("rows", (1, 2, 8, 16))
def test_hopper_swapped_mxfp4_dgrad_shared_matches_compiled_limit(cuda_arch, rows):
    n, k = 1024, 2048
    backward = internals.backward
    dgrad = internals.pruning.dgrad
    kernel = backward.dgrad_matmul_2d_kernel
    b, scales, _ = WEIGHTS["mxfp4"]["make"](n, k, 1)
    b, scales, group, row_div = backward._dgrad_operands(b, scales)
    dy = torch.zeros((rows, n), dtype=torch.bfloat16)
    launch = capture_launch(kernel, backward.dgrad_matmul_2d, dy, b[0], scales[0], group, row_div)
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs.get("SWAP_AB") and not c.kwargs.get("WARP_SPEC")
    ]

    def mma_path(c):
        bm, bn = (c.kwargs[f"BLOCK_SIZE_{axis}"] for axis in "MN")
        return dgrad.dgrad_wgmma(c), c.num_warps, 2 * bm * bn >= 128 * c.num_warps

    assert_compiled_shared_limit(kernel, launch, dgrad.dgrad_mma_smem, configs=configs, mma_path=mma_path)


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (90,))
@pytest.mark.parametrize("weight", ("fp8_tensor", "fp8_rowwise", "fp8_128x128"))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
@pytest.mark.parametrize("rows,offset", ((1, False), (2, True), (8, False), (16, False), (16, True)))
def test_hopper_swapped_affine_fp8_dgrad_shared_matches_compiled_limit(cuda_arch, weight, dtype, rows, offset):
    n, k = 1024, 1536
    w, scales, _ = WEIGHTS[weight]["make"](n, k, 1)
    backward = internals.backward
    w, scales, group_k, row_div = backward._dgrad_operands(w, scales)
    dy = torch.zeros((rows, n), dtype=dtype)
    if offset:
        dy = dy.new_empty(dy.numel() + 1)[1:].view_as(dy)
    kernel = backward.dgrad_matmul_2d_kernel
    launch = capture_launch(
        kernel, backward.dgrad_matmul_2d, dy, w[0], scales[0], group_k, row_div,
        output_dtype=torch.float32 if offset else torch.bfloat16,
    )
    dgrad = internals.pruning.dgrad
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs.get("SWAP_AB") and not c.kwargs.get("WARP_SPEC")
    ]
    assert_compiled_shared_limit(
        kernel, launch, dgrad.dgrad_mma_smem, configs=configs,
        mma_path=lambda c: (dgrad.dgrad_wgmma(c), c.num_warps),
    )


@requires_triton_38
@pytest.mark.parametrize("bits", (2, 4))
@pytest.mark.parametrize("layout", ("dense", "sorted", pytest.param("scattered", marks=requires_triton_39)))
@pytest.mark.parametrize("group_size", (32, 128))
def test_dgrad_integer_descriptor_subtile_relayout(bits, layout, group_size):
    n = k = 1024
    experts = 1 if layout == "dense" else 4
    scattered = layout == "scattered"
    weights, scales, _ = WEIGHTS[f"int{bits}"]["make"](n, k, experts, group=group_size)
    dy = torch.zeros((256, n), device=weights.device, dtype=torch.bfloat16)
    backward = internals.backward
    group_k = k // scales.shape[-1]
    if layout != "dense":
        expert_start = torch.arange(experts + 1, dtype=torch.int32, device=dy.device) * (dy.shape[0] // experts)
        order = torch.arange(dy.shape[0], dtype=torch.int32, device=dy.device) if scattered else None
        kernel = backward.dgrad_matmul_grouped_kernel
        launch = capture_launch(
            kernel, backward.dgrad_matmul_grouped, dy, weights, scales, expert_start, group_k, 1, int_bits=bits,
            gather_idx=order, scatter_idx=order,
        )
    else:
        kernel = backward.dgrad_matmul_2d_kernel
        launch = capture_launch(
            kernel, backward.dgrad_matmul_2d, dy, weights[0], scales[0], group_k, 1, int_bits=bits,
        )
    configs = configs_without_shared_memory_pruning(kernel, launch)
    dgrad = internals.pruning.dgrad
    quantized = internals.pruning.dgrad_quantized
    weight_descriptors = [
        c for c in configs if c.kwargs.get("N_SUBTILES") == 2 and shared.tma_operands(c) == (False, True)
        and dgrad.dgrad_tcgen05(c)
        and quantized.integer_weight_descriptor_subtiles(c, scatter=launch.get("ScatterIdx"))
    ]
    assert_compiled_shared_limit(
        kernel, launch, dgrad.dgrad_mma_smem, configs=weight_descriptors,
        tensor_memory=dgrad.dgrad_mma_tmem,
        mma_path=lambda c: (
            c.num_warps, c.num_stages > 4, scattered and c.num_stages == 2,
            quantized.single_integer_decode_panel(c),
        ),
    )
    if scattered:
        return
    sample = {
        (config.kwargs["A_MEMORY_MODE"], config.kwargs["BLOCK_SIZE_K"]): config
        for config in configs
        if config.num_warps == 4 and config.num_stages == 2 and config.kwargs["WARP_SPEC"]
        and config.kwargs.get("N_SUBTILES") == 2 and config.kwargs["BLOCK_SIZE_M"] == 64
        and config.kwargs["BLOCK_SIZE_N"] == 128 and config.kwargs["BLOCK_SIZE_K"] in (128, 256)
        and config.kwargs["B_MEMORY_MODE"] == "host_descriptor"
    }
    tiles = (128, 256) if shared.is_triton_greater_or_equal("3.9") else (256,)
    assert sample.keys() == {(mode, tile) for mode in ("pointer", "host_descriptor") for tile in tiles}
    for config in sample.values():
        assert compile_config(kernel, config, launch).metadata.shared <= shared.sm_shared_memory_limit()
    # Isolate the worker count and register-allocation checks from the memory limits.
    boundary = sample["pointer", 256]
    wide_decode = internals.compat.clone_config(boundary, num_warps=8, BLOCK_SIZE_K=512)
    wide_rows = internals.compat.clone_config(boundary, num_warps=8, BLOCK_SIZE_N=256)
    pruner = internals.pruning.grouped.dgrad_subtile_pruner()
    kept = pruner([boundary, wide_decode, wide_rows], launch)
    assert (wide_rows in kept) == shared.is_triton_greater_or_equal("3.9")
    if layout == "sorted":
        assert (wide_decode in kept) == shared.is_triton_greater_or_equal("3.9")


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (80, 89, 90, 100, 120, sm121))
@pytest.mark.parametrize(
    "weights,permute",
    [(weights, False) for weights in ("bf16", "fp8_128x128", "mxfp8", "mxfp4", "nvfp4", "int2", "int4", "int8")]
    + [(weights, True) for weights in ("bf16", "int2", "int4", "int8")],
)
def test_dgrad_batched_shared_matches_compiled_kernel(weights, permute):
    if weights in ("fp8_128x128", "mxfp8", "nvfp4") and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("E4M3 requires SM89 or later")
    e, n, k = 4, 1024, 1024
    b, scales, global_scale = WEIGHTS[weights]["make"](n, k, e)
    bits = int(weights.removeprefix("int")) if weights.startswith("int") else 0
    if bits:
        block_k, block_n = k // scales.shape[-1], 1
    else:
        b, scales, block_k, block_n = internals.backward._dgrad_operands(b, scales)
    dy = torch.zeros((16, n), device=b.device, dtype=torch.bfloat16)
    ids = torch.arange(dy.shape[0], device=b.device, dtype=torch.int32) % e
    perm = torch.arange(k, device=b.device, dtype=torch.int32).expand(e, k).contiguous() if permute else None
    kernel = internals.backward.dgrad_matmul_batched_kernel
    launch = capture_launch(
        kernel, internals.backward.dgrad_matmul_batched, dy, b, scales, ids, block_k, block_n,
        output_dtype=torch.bfloat16 if permute else torch.float32,
        w_global_scale=global_scale, int_bits=bits, perm=perm,
    )
    model = internals.pruning.batched.dgrad_batched_smem
    configs = configs_without_shared_memory_pruning(kernel, launch)
    sample = [
        c for c in configs if c.num_stages == 2
        and (c.kwargs["BLOCK_SIZE_N"], c.kwargs["BLOCK_SIZE_K"]) in ((32, 64), (256, 512))
    ]
    assert sample
    kept = {repr(c) for c in kernel.early_config_prune(kernel.configs, launch)}
    for c in sample:
        actual = allocate_config(kernel, c, launch).shared
        assert actual == model(c, launch), (str(c), actual, model(c, launch))
        assert (repr(c) in kept) == (actual <= shared.sm_shared_memory_limit())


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
@pytest.mark.parametrize("cuda_arch", (80, 89, 90, 100, 120, sm121))
@pytest.mark.parametrize(
    "weights, dtype, m, gate, raw, layout",
    (
        ("bf16", torch.bfloat16, 1, False, False, "aligned"),
        ("bf16", torch.bfloat16, 128, False, False, "aligned"),
        ("fp16", torch.float16, 64, True, False, "aligned"),
        ("bf16", torch.bfloat16, 128, False, False, "offset_b"),
        ("bf16", torch.bfloat16, 128, False, False, "transposed"),
        ("fp16", torch.float16, 97, False, False, "offset_a"),
        ("bf16", torch.bfloat16, 8, True, True, "offset_b"),
        ("fp16", torch.float16, 64, True, False, "transposed"),
        ("bf16", torch.bfloat16, 128, True, True, "row_padding"),
        ("bf16", torch.bfloat16, 128, True, True, "transposed_tail"),
    ),
)
def test_full_precision_2d_shared_matches_compiled_limit(weights, dtype, m, gate, raw, layout, cuda_arch):
    problem = Problem(
        weights=weights, dtype=dtype, gate=gate, bias=gate, S=m, E=1,
        N=1025 if layout in ("row_padding", "transposed_tail") else 1024,
        K=1024, act_fn=None if raw else "silu",
    )
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    if layout == "offset_a":
        a = a.new_empty(a.numel() + 1)[1:].view_as(a)
    elif layout == "offset_b":
        b = b.new_empty(b.numel() + 1)[1:].view_as(b)
    elif layout in ("transposed", "transposed_tail"):
        b = b.transpose(-1, -2).contiguous().transpose(-1, -2)
    elif layout == "row_padding":
        a = a.new_empty((m, problem.K + 1))[:, :-1]
    kernel = internals.matmul.full_precision_matmul_2d_kernel
    with patch.object(internals.matmul.full_precision_matmul_2d.paths, "forced", "triton"):
        launch = capture_launch(
            kernel, _op, problem, "matmul", a, ids, b, scales, global_scale,
            output_dtype=torch.float32 if raw else None,
        )
    configs = configs_without_shared_memory_pruning(kernel, launch)
    if cuda_arch != 100:
        configs = [
            c for c in configs
            if (
                not c.kwargs["WARP_SPEC"]
                or cuda_arch == 90 and c.num_warps >= 8
                or cuda_arch in (80, 89, 120, 121) and not c.kwargs["SWAP_AB"]
                or cuda_arch in (120, 121) and all(shared.tma_operands(c))
            )
            and (
                c.kwargs.get("K_SLICES", 1) == 1
                or layout in ("aligned", "transposed") and (cuda_arch >= 90 or not any(shared.tma_operands(c)))
            )
            and (cuda_arch == 90 or layout not in ("offset_a", "row_padding") or not c.kwargs["SWAP_AB"])
        ]
    assert_compiled_shared_limit(kernel, launch, dense.full_precision_2d_smem, configs=configs)


@requires_triton_38
@pytest.mark.parametrize(
    "weights, dtype, layout, gate, act_fn, output_dtype, save_pre_activation",
    (
        ("fp16", torch.float16, "offset_b", False, "silu", torch.float16, False),
        ("bf16", torch.bfloat16, "offset_a", False, "silu", torch.bfloat16, False),
        ("fp16", torch.float16, "offset_a", True, "silu", torch.float16, False),
        ("bf16", torch.bfloat16, "gather", True, "silu", torch.float32, True),
        ("bf16", torch.bfloat16, "scatter", True, None, torch.float32, False),
        ("bf16", torch.bfloat16, "gather_scatter", False, "silu", torch.bfloat16, False),
    ),
)
def test_full_precision_grouped_shared_matches_compiled_limit(
    weights, dtype, layout, gate, act_fn, output_dtype, save_pre_activation
):
    problem = Problem(
        weights=weights, dtype=dtype, S=256, E=4, N=1040 if layout in ("gather", "scatter") else 2048,
        K=2048, gate=gate, act_fn=act_fn,
    )
    a, ids = _routed(problem)
    b, _, _ = _make_weights(problem, WEIGHTS[weights], problem.E)
    start, gather, scatter = internals.scheduling.compute_grouped_scheduling(ids, problem.E, 1)
    if layout in ("offset_a", "offset_b", "scatter"):
        a = a.index_select(0, gather.long())
        gather = None
    if layout in ("offset_a", "offset_b", "gather"):
        scatter = None
    if layout == "offset_b":
        offset = b.new_empty(b.numel() + 1)[1:].view_as(b)
        b = offset.copy_(b)
    if layout == "offset_a":
        a = a.new_empty(a.numel() + 1)[1:].view_as(a).copy_(a)
    kernel = internals.grouped.full_precision_matmul_grouped_kernel
    launch = capture_launch(
        kernel, internals.grouped.full_precision_matmul_grouped, a, b, start, gate=gate, act_fn=act_fn,
        gather_idx=gather, scatter_idx=scatter, output_dtype=output_dtype, save_pre_activation=save_pre_activation,
    )
    assert_compiled_shared_limit(
        kernel, launch, internals.pruning.grouped.full_precision_grouped_smem,
        tensor_memory=internals.pruning.grouped.full_precision_grouped_tmem,
    )


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (80, 89, 90, 120, sm121))
@pytest.mark.parametrize("layout", ("sorted", "gather", "offset_a", "offset_b"))
@pytest.mark.parametrize("gate", (False, True))
def test_full_precision_grouped_pipeline_memory(cuda_arch, layout, gate):
    problem = Problem(weights="bf16", S=256, E=4, N=2048, K=2048, gate=gate)
    a, ids = _routed(problem)
    b, _, _ = _make_weights(problem, WEIGHTS[problem.weights], problem.E)
    starts, gather, scatter = internals.scheduling.compute_grouped_scheduling(ids, problem.E, 1)
    if layout != "gather":
        a = a[gather].contiguous()
        gather = scatter = None
    if layout == "offset_a":
        a = a.new_empty(a.numel() + 1)[1:].view_as(a).copy_(a)
    if layout == "offset_b":
        b = b.new_empty(b.numel() + 1)[1:].view_as(b).copy_(b)
    kernel = internals.grouped.full_precision_matmul_grouped_kernel
    launch = capture_launch(
        kernel, internals.grouped.full_precision_matmul_grouped, a, b, starts,
        gate=gate, gather_idx=gather, scatter_idx=scatter, output_dtype=problem.dtype,
    )
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs["PIPELINE"] == "k_loop"
    ]
    assert_compiled_shared_limit(kernel, launch, internals.pruning.grouped.full_precision_grouped_smem, configs=configs)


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


@requires_triton_39
def test_block_fp8_tma_shared_matches_compiled_kernel():
    problem = Problem(weights="fp8_128x128", gate=True, bias=True, S=64, N=1024, K=1024)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[problem.weights], problem.E)
    kernel = internals.matmul.w8a8_block_dynamic_fp8_matmul_kernel
    launch = capture_launch(kernel, _op, problem, "matmul", a, ids, b, scales, global_scale)
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs.get("PIPELINE", "k_loop") == "k_loop" and c.kwargs["WARP_SPEC"]
        and c.kwargs["A_MEMORY_MODE"] == c.kwargs["B_MEMORY_MODE"] == "host_descriptor"
        and c.kwargs["BLOCK_SIZE_M"] == 32 and c.kwargs["BLOCK_SIZE_N"] == 256 and c.num_warps == 4
    ]
    assert configs
    kept = {repr(c) for c in kernel.early_config_prune(kernel.configs, launch)}
    oversized = []
    for c in configs:
        compiled = allocate_config(kernel, c, launch)
        stages = c.num_stages
        k = launch["block_k"]
        assert_shared_allocations(compiled, c, (stages * 32 * k, stages * 512 * k), (8 * stages,) * 4)
        predicted = dense.block_dynamic_2d_smem(c, launch)
        assert predicted == compiled.shared, (str(c), predicted, compiled.shared)
        fit = predicted <= shared.sm_shared_memory_limit()
        assert (repr(c) in kept) == fit, str(c)
        if not fit:
            oversized.append(c)
    assert 0 < len(oversized) < len(configs)
    with pytest.raises(ValueError, match="no GEMM config fits shared and tensor memory"):
        kernel.early_config_prune(oversized, launch)


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (89, 100, 120, sm121))
@pytest.mark.parametrize("epilogue", EPILOGUES)
def test_block_fp8_persistent_shared_matches_compiled_limit(cuda_arch, epilogue):
    gate, bias, dtype = epilogue
    problem = Problem(weights="fp8_128x128", gate=gate, bias=bias, dtype=dtype, S=256, N=2048, K=2048)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[problem.weights], problem.E)
    kernel = internals.matmul.w8a8_block_dynamic_fp8_matmul_kernel
    launch = capture_launch(kernel, _op, problem, "matmul", a, ids, b, scales, global_scale)
    configs = [
        config for config in configs_without_shared_memory_pruning(kernel, launch)
        if config.kwargs.get("PIPELINE", "k_loop") != "k_loop"
    ]
    assert {config.kwargs["PIPELINE"] for config in configs} == {"tile_loop", "flattened"}
    limit = shared.sm_shared_memory_limit()
    kept = {repr(config) for config in kernel.early_config_prune(kernel.configs, launch)}
    for config in allocation_cases(configs, launch, dense.block_dynamic_2d_smem, limit):
        meta, stages = config.kwargs, config.num_stages
        bm, rows = meta["BLOCK_SIZE_M"], shared.weight_rows(launch, meta["BLOCK_SIZE_N"])
        bk = launch["block_k"]
        compiled = allocate_config(kernel, config, launch)
        if cuda_arch != 89:
            barriers = (8 * stages, 8 * stages, 16, 16) if cuda_arch == 100 else (8 * stages,) * 4
            assert_shared_allocations(compiled, config, (stages * bm * bk, stages * rows * bk), barriers)
        assert dense.block_dynamic_2d_smem(config, launch) == compiled.shared, str(config)
        assert (repr(config) in kept) == (compiled.shared <= limit), str(config)


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (89, 90, 120, sm121))
@pytest.mark.parametrize("gate,offset", ((False, False), (True, False), (False, True), (True, True)))
def test_block_fp8_dynamic_2d_shared_matches_compiled_limit(cuda_arch, gate, offset):
    problem = Problem(weights="fp8_128x128", gate=gate, bias=gate, S=256, N=1024, K=1024)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[problem.weights], problem.E)
    if offset:
        b = b.new_empty(b.numel() + 1)[1:].view_as(b)
    kernel = internals.matmul.w8a8_block_dynamic_fp8_matmul_kernel
    launch = capture_launch(kernel, _op, problem, "matmul", a, ids, b, scales, global_scale)
    assert_compiled_shared_limit(kernel, launch, dense.block_dynamic_2d_smem, tensor_memory=dense.fp8_dot_tmem)
    if cuda_arch == 89 and not gate:
        # The synchronous warp-specialized loop still exchanges wide scale groups.
        wide = [
            c for c in configs_without_shared_memory_pruning(kernel, launch)
            if c.kwargs["WARP_SPEC"] and shared.tma_operands(c) == (False, False)
            and c.kwargs["BLOCK_SIZE_M"] == 128 and c.kwargs["BLOCK_SIZE_N"] == 256
            and c.num_warps == 4 and c.num_stages == 2 and c.kwargs.get("GROUP_SIZE_M") is None
        ]
        assert wide
        for c in wide:
            assert dense.block_dynamic_2d_smem(c, launch) == allocate_config(kernel, c, launch).shared, str(c)


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (89, 90, 100, 120, sm121))
@pytest.mark.parametrize("path", ("inline_quant", "offline_quant"))
@pytest.mark.parametrize("weights,gate", (("fp8_128x128", False), ("fp8_128x128_ue8m0", True)))
def test_block_fp8_static_2d_shared_matches_compiled_limit(path, weights, gate):
    problem = Problem(weights=weights, static=True, gate=gate, bias=gate, N=2048, K=2048, S=256)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    kernel = internals.matmul.w8a8_block_static_fp8_matmul_kernel
    with patch.object(internals.matmul.w8a8_block_static_fp8_matmul.paths, "forced", path):
        launch = capture_launch(kernel, _op, problem, "matmul", a, ids, b, scales, global_scale)
    assert_compiled_shared_limit(kernel, launch, dense.block_static_2d_smem)
    if gate and path == "inline_quant" and shared.is_sm10x():
        with patch.object(shared, "TMEM_COLUMNS", float("inf")):
            configs = configs_without_shared_memory_pruning(kernel, launch)
        config = next(
            c for c in configs
            if c.kwargs["BLOCK_SIZE_M"] == 128 and c.kwargs["BLOCK_SIZE_N"] == 256
            and (c.num_warps, c.num_stages) == (4, 2)
        )
        compiled = allocate_config(kernel, config, launch)
        assert compiled.shared <= shared.sm_shared_memory_limit()
        assert dense.block_static_2d_tmem(config, launch) == compiled.tmem > shared.TMEM_COLUMNS
        assert repr(config) not in {repr(c) for c in kernel.early_config_prune(kernel.configs, launch)}


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (89,))
def test_block_fp8_static_2d_offset_activation_exchange():
    a = torch.empty(32 * 2048 + 1, dtype=torch.bfloat16)[1:].view(32, 2048)
    b = torch.empty((4096, 2048), dtype=torch.float8_e4m3fn)
    weight_scales = torch.ones((16, 32))
    kernel = internals.matmul.w8a8_block_static_fp8_matmul_kernel
    wrapper = internals.matmul.w8a8_block_static_fp8_matmul
    with patch.object(wrapper.paths, "forced", "inline_quant"):
        launch = capture_launch(kernel, wrapper, a, b, torch.ones(1), weight_scales, [256, 64],
                                gate=True, output_dtype=torch.float32)
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs["BLOCK_SIZE_M"] == 16 and c.kwargs["BLOCK_SIZE_N"] == 256
        and c.num_warps in (4, 16) and c.num_stages == 2
    ]
    assert configs
    for config in configs:
        assert dense.block_static_2d_smem(config, launch) == allocate_config(kernel, config, launch).shared


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (90, 120, sm121))
@pytest.mark.parametrize("path", ("inline_quant", "offline_quant"))
def test_block_fp8_static_2d_narrow_activation_shared(path):
    wrapper = internals.matmul.w8a8_block_static_fp8_matmul
    kernel = internals.matmul.w8a8_block_static_fp8_matmul_kernel
    a = torch.empty((129, 2048), device="cpu", dtype=torch.bfloat16)
    b = torch.empty((4096, 2048), device=a.device, dtype=torch.float8_e4m3fn)
    a_scale = torch.ones(1, device=a.device)
    b_scale = torch.ones((32, 32), device=a.device)
    with patch.object(wrapper.paths, "forced", path):
        launch = capture_launch(kernel, wrapper, a, b, a_scale, b_scale, [128, 64], gate=True)
    configs = configs_without_shared_memory_pruning(kernel, launch)
    sample = [
        c for c in configs if (c.kwargs["BLOCK_SIZE_M"], c.kwargs["BLOCK_SIZE_N"]) == (16, 256)
        and c.num_warps == 16 and not any(shared.tma_operands(c))
    ]
    assert sample
    kept = {repr(c) for c in kernel.early_config_prune(kernel.configs, launch)}
    for c in sample:
        actual = allocate_config(kernel, c, launch).shared
        assert actual == dense.block_static_2d_smem(c, launch), c
        assert (repr(c) in kept) == (actual <= shared.sm_shared_memory_limit())


@requires_triton_38
@pytest.mark.parametrize(
    "per_expert_scale,gathered,gate,quantize_output",
    [(scale, gather, gate, False) for scale, gather, gate in product((False, True), repeat=3)]
    + [
        pytest.param(False, False, False, True, id="requantized-ordered"),
        pytest.param(True, True, True, True, id="requantized-gathered-gate"),
    ],
)
@pytest.mark.parametrize(
    "cuda_arch,offset",
    [(arch, "") for arch in (89, 90, 100, 120)] + [pytest.param(121, "", marks=requires_triton_39, id="sm121")]
    + [(89, "A"), (89, "B"), (89, "AB")],
)
def test_block_fp8_static_grouped_shared_matches_compiled_limit(
    per_expert_scale, gathered, gate, quantize_output, cuda_arch, offset,
):
    weights = "fp8_128x128"
    problem = Problem(weights=weights, static=True, gate=gate, S=256, N=2048, K=2048)
    a, ids = _routed(problem)
    b, scales, _ = _make_weights(problem, WEIGHTS[weights], problem.E)
    if "B" in offset:
        b = b.new_empty(b.numel() + 1)[1:].view_as(b).copy_(b)
    expert_start, gather, scatter = internals.scheduling.compute_grouped_scheduling(ids, problem.E, 1)
    if not gathered:
        a, gather, scatter = a[gather].contiguous(), None, None
    if "A" in offset:
        a = a.new_empty(a.numel() + 1)[1:].view_as(a).copy_(a)
    a_scale = torch.full((problem.E if per_expert_scale else 1,), 0.01, device=a.device)
    kernel = internals.grouped.w8a8_block_static_fp8_matmul_grouped_kernel
    launch = capture_launch(
        kernel, finegrained_kernels.matmul_grouped, a, b, a_scale, scales,
        expert_start=expert_start, gather_idx=gather, scatter_idx=scatter, gate=gate, output_dtype=problem.dtype,
        activation_format="fp8" if quantize_output else None, quantize_output=quantize_output,
    )
    assert (launch["OUTPUT_FORMAT"] == "fp8") == quantize_output
    model = internals.pruning.grouped.block_static_grouped_smem
    configs = configs_without_shared_memory_pruning(kernel, launch)
    if cuda_arch == 89:
        assert any(c.kwargs["WARP_SPEC"] for c in configs)
    assert_compiled_shared_limit(kernel, launch, model, configs=configs)


@requires_triton_38
@pytest.mark.parametrize("weights", ("fp8_128x128", "fp8_128x128_ue8m0"))
@pytest.mark.parametrize(
    "gate,offset,quantize_output",
    (
        (False, False, False), (True, False, False), (False, True, False), (True, True, False),
        pytest.param(True, False, True, id="requantized-gate"),
    ),
)
@pytest.mark.parametrize("cuda_arch", (89, 90, 100, 120, sm121))
def test_block_fp8_dynamic_grouped_shared_matches_compiled_limit(weights, gate, offset, quantize_output, cuda_arch):
    problem = Problem(
        weights=weights, gate=gate, S=256, N=2048, K=2048,
        activation_format="fp8" if quantize_output else None, quantize_output=quantize_output,
    )
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    if offset:
        view = torch.empty(b.numel() + 1, dtype=b.dtype, device=b.device)[1:].view_as(b)
        b = view.copy_(b)
    kernel = internals.grouped.w8a8_block_dynamic_fp8_matmul_grouped_kernel
    launch = capture_launch(kernel, _op, problem, "grouped", a, ids, b, scales, global_scale)
    assert (launch["OUTPUT_FORMAT"] == "fp8") == quantize_output
    model = internals.pruning.grouped.block_dynamic_grouped_smem
    configs = configs_without_shared_memory_pruning(kernel, launch)
    assert_compiled_shared_limit(kernel, launch, model, configs=configs)


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (89,))
@pytest.mark.parametrize("gate", (False, True))
def test_ada_sorted_block_exponent_grouped_shared_matches_compiled_limit(cuda_arch, gate):
    weights = "fp8_128x128_ue8m0"
    problem = Problem(weights=weights, gate=gate, S=256, N=2048, K=2048)
    a, ids = _routed(problem)
    b, scales, _ = _make_weights(problem, WEIGHTS[weights], problem.E)
    starts, gather, _ = internals.scheduling.compute_grouped_scheduling(ids, problem.E, 1)
    kernel = internals.grouped.w8a8_block_dynamic_fp8_matmul_grouped_kernel
    launch = capture_launch(
        kernel, finegrained_kernels.matmul_grouped, a[gather.long()], b, None, scales,
        expert_start=starts, gate=gate, output_dtype=problem.dtype,
    )
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if c.kwargs["WARP_SPEC"] and shared.tma_operands(c)[0]
    ]
    assert_compiled_shared_limit(kernel, launch, internals.pruning.grouped.block_dynamic_grouped_smem, configs=configs)


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (89,))
@pytest.mark.parametrize("gate", (False, True))
@pytest.mark.parametrize("offset_b", (False, True))
def test_ada_block_fp8_grouped_offset_fp8_activation(cuda_arch, gate, offset_b):
    weights = "fp8_128x128_ue8m0"
    problem = Problem(weights=weights, gate=gate, S=256, N=2048, K=2048)
    a, ids = _routed(problem)
    b, scales, _ = _make_weights(problem, WEIGHTS[weights], problem.E)
    starts, gather, scatter = internals.scheduling.compute_grouped_scheduling(ids, problem.E, 1)
    a = b.new_empty(a.numel() + 1)[1:].view_as(a)
    a_scale = torch.full((a.shape[0], problem.K // 128), 127, dtype=torch.uint8, device=a.device)
    if offset_b:
        b = b.new_empty(b.numel() + 1)[1:].view_as(b).copy_(b)
    kernel = internals.grouped.w8a8_block_dynamic_fp8_matmul_grouped_kernel
    launch = capture_launch(
        kernel, finegrained_kernels.matmul_grouped, a, b, a_scale, scales,
        expert_start=starts, gather_idx=gather, scatter_idx=scatter, gate=gate, output_dtype=problem.dtype,
    )
    assert launch["A"].data_ptr() % 16
    assert_compiled_shared_limit(kernel, launch, internals.pruning.grouped.block_dynamic_grouped_smem)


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


@requires_triton_38
@pytest.mark.parametrize("cuda_arch", (90,))
@pytest.mark.parametrize("op", ("matmul", "grouped"))
@pytest.mark.parametrize("gate", (False, True))
@pytest.mark.parametrize("zero_points", (False, True))
def test_hopper_int4_weight_only_wgmma_shared_matches_compiled_limit(cuda_arch, op, gate, zero_points):
    problem = Problem(
        weights="int4", activation_format="bf16", gate=gate, bias=gate, zero_points=zero_points,
        S=128, N=1024, K=2048,
    )
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS["int4"], problem.E)
    if op == "matmul":
        kernel = int_weight_only_matmul_2d_kernel
        model = dense.weight_only_2d_smem
    else:
        kernel = internals.grouped.int_weight_only_matmul_grouped_kernel
        model = shared.weight_only_grouped_smem
    launch = capture_launch(kernel, _op, problem, op, a, ids, b, scales, global_scale)
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if not c.kwargs.get("WARP_SPEC") and not c.kwargs.get("SWAP_AB") and c.kwargs.get("K_SLICES", 1) == 1
        and c.kwargs["BLOCK_SIZE_M"] >= 64 and c.num_warps >= 4
        and c.kwargs["BLOCK_SIZE_K"] <= 2 * launch["SCALE_GROUP_K"]
        and shared.weight_rows(launch, c.kwargs["BLOCK_SIZE_N"]) * c.kwargs["BLOCK_SIZE_K"] >= 128 * c.num_warps
    ]
    assert_compiled_shared_limit(kernel, launch, model, configs=configs, mma_path=lambda c: c.num_warps)


@requires_triton_38
@pytest.mark.parametrize("weights", ("fp8_tensor", "fp8_128x128"))
@pytest.mark.parametrize(
    "cuda_arch,op,gate",
    ((100, "matmul", False), (100, "grouped", False), (90, "matmul", False), (90, "matmul", True),
     (90, "grouped", False), (90, "grouped", True), (90, "sorted", False)),
)
def test_block_fp8_weight_only_tile_shared_matches_compiled_limit(cuda_arch, weights, op, gate):
    problem = Problem(
        weights=weights, activation_format="bf16", gate=gate, bias=gate,
        S=128 if cuda_arch == 90 else 16, N=2048, K=2048,
    )
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    if op == "matmul":
        kernel = internals.matmul.block_fp8_weight_only_matmul_2d_kernel
        model = dense.weight_only_2d_smem
        operator = internals.matmul.block_fp8_weight_only_matmul_2d
    else:
        kernel = block_fp8_weight_only_matmul_grouped_kernel
        model = shared.weight_only_grouped_smem
        operator = internals.grouped.block_fp8_weight_only_matmul_grouped
    with patch.object(operator.paths, "forced", "inline_dequant"):
        if op == "sorted":
            starts = torch.arange(problem.E + 1, dtype=torch.int32) * (problem.S // problem.E)
            launch = capture_launch(
                kernel, finegrained_kernels.matmul_grouped, a, b, None, scales,
                expert_start=starts, activation_format="bf16",
            )
        else:
            launch = capture_launch(kernel, _op, problem, op, a, ids, b, scales, global_scale)
    configs = [
        c for c in configs_without_shared_memory_pruning(kernel, launch)
        if not c.kwargs["WARP_SPEC"] and c.kwargs["SCALE_MODE"] == "tile"
    ]
    if cuda_arch == 90:
        configs = [
            c for c in configs
            if not c.kwargs.get("SWAP_AB") and c.kwargs.get("K_SLICES", 1) == 1
            and shared.weight_rows(launch, c.kwargs["BLOCK_SIZE_N"]) * c.kwargs["BLOCK_SIZE_K"] >= 128 * c.num_warps
        ]
    def hopper_mma(c):
        return c.num_warps, c.kwargs["BLOCK_SIZE_M"] >= 64 and c.num_warps >= 4

    assert_compiled_shared_limit(
        kernel, launch, model, configs=configs, mma_path=hopper_mma if cuda_arch == 90 else None,
    )


@requires_triton_38
@pytest.mark.parametrize(
    "weights, gate, op, kernel, model, axes",
    (
        (
            "fp8_tensor", False, "grouped", block_fp8_weight_only_matmul_grouped_kernel,
            shared.weight_only_grouped_smem,
            {"SWAP_AB": True, "A_MEMORY_MODE": "pointer", "BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 256},
        ),
        (
            "int4", True, "matmul", int_weight_only_matmul_2d_kernel, dense.weight_only_2d_smem,
            {"SWAP_AB": True, "A_MEMORY_MODE": "host_descriptor", "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64,
             "BLOCK_SIZE_K": 512},
        ),
        (
            "int8", False, "matmul", int_weight_only_matmul_2d_kernel, dense.weight_only_2d_smem,
            {"SWAP_AB": True, "A_MEMORY_MODE": "host_descriptor", "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64,
             "BLOCK_SIZE_K": 512},
        ),
        (
            "int8", False, "matmul", int_weight_only_matmul_2d_kernel, dense.weight_only_2d_smem,
            {"SWAP_AB": False, "A_MEMORY_MODE": "pointer", "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128,
             "BLOCK_SIZE_K": 512},
        ),
        (
            "int2", True, "matmul", int_weight_only_matmul_2d_kernel, dense.weight_only_2d_smem,
            {"SWAP_AB": False, "A_MEMORY_MODE": "pointer", "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 256,
             "BLOCK_SIZE_K": 512},
        ),
    ),
)
def test_weight_only_shared_matches_compiled_kernel(weights, gate, op, kernel, model, axes):
    if not axes["SWAP_AB"] and not shared.is_triton_greater_or_equal("3.9"):
        pytest.skip("small unswapped warp-specialized tiles require Triton 3.9+")
    problem = Problem(
        weights=weights, gate=gate, S=64, N=2048, K=2048,
        activation_format="bf16" if weights == "fp8_tensor" else None,
        zero_points=weights != "fp8_tensor",
    )
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    operator = (internals.grouped.block_fp8_weight_only_matmul_grouped if op == "grouped"
                else internals.matmul.int_weight_only_matmul_2d)
    with patch.object(operator.paths, "forced", "inline_dequant"):
        launch = capture_launch(kernel, _op, problem, op, a, ids, b, scales, global_scale)
    # Leave the ordinary lowering and tensor-memory fences in place while collecting both
    # sides of the shared-memory boundary. The compiler does not dispatch these kernels.
    configs = configs_without_shared_memory_pruning(kernel, launch)
    stages = {}
    for config in configs:
        meta = config.kwargs
        if (
            config.num_warps == 4 and meta.get("WARP_SPEC") and meta.get("B_MEMORY_MODE") == "host_descriptor"
            and meta.get("PIPELINE", "k_loop") == "k_loop" and meta.get("K_SLICES", 1) == 1
            and meta.get("SCALE_MODE", "tile") == "tile"
            and all(meta.get(key, False) == value for key, value in axes.items())
        ):
            stages.setdefault(config.num_stages, config)
    fits = set()
    for config in stages.values():
        predicted = model(config, launch)
        compiled = allocate_config(kernel, config, launch).shared
        assert predicted == compiled, config
        fits.add(compiled <= shared.sm_shared_memory_limit())
    assert fits == {False, True}
