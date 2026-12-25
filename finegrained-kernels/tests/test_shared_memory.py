"""Check the shared-memory models against compiled GEMMs."""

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
