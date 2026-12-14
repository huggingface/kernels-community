"""Check the shared-memory model against compiled dense FP8 kernels."""

from unittest.mock import patch

import pytest
import torch

from shared_memory import (
    EPILOGUES,
    capture_launch,
    compile_config,
    configs_without_shared_memory_pruning,
    dense,
    measure_tensor_shared,
    shared,
    tensor_configs,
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
)
from utils import WEIGHTS, internals


@pytest.mark.skipif(
    not (shared.is_sm10x() and shared.is_triton_greater_or_equal("3.8")),
    reason="dense FP8 tcgen05 allocation model requires Triton 3.8+",
)
@pytest.mark.parametrize("epilogue", EPILOGUES)
def test_tensor_2d_shared_matches_compiled_kernel(epilogue):
    launch = tensor_launch(*epilogue)
    limit = shared.sm_shared_memory_limit()
    groups = {}
    for config in tensor_configs(launch):
        meta = config.kwargs
        group = (meta["BLOCK_SIZE_M"], meta["A_MEMORY_MODE"], meta.get("WARP_SPEC", False))
        predicted = dense.tensor_2d_smem(config, launch)
        groups.setdefault(group, []).append((predicted, config))
    assert groups
    for configs in groups.values():
        # Check both sides of the resource limit for each ring layout.
        fitting = [entry for entry in configs if entry[0] <= limit]
        overflowing = [entry for entry in configs if entry[0] > limit]
        sampled = [max(fitting, key=lambda entry: entry[0])] if fitting else []
        if overflowing:
            sampled.append(min(overflowing, key=lambda entry: entry[0]))
        for predicted, config in sampled:
            assert predicted == measure_tensor_shared(config, launch), config


@pytest.mark.slow
@pytest.mark.skipif(
    not (shared.is_sm10x() and shared.is_triton_greater_or_equal("3.8")),
    reason="dense FP8 allocation model requires Triton 3.8+ on sm_10x",
)
@pytest.mark.parametrize("epilogue", ((False, False, torch.bfloat16), (True, True, torch.float32)))
def test_tensor_2d_fallback_fit_matches_compiled_kernel(epilogue):
    launch = tensor_launch(*epilogue, m=272)
    limit = shared.sm_shared_memory_limit()
    nearest = {}
    for config in configs_without_shared_memory_pruning(tensor_kernel, launch):
        if dense.tensor_2d_memory_modeled(config, launch):
            continue
        meta = config.kwargs
        predicted = dense.tensor_2d_smem(config, launch)
        # Preserve distinct operand, pipeline, warp, and small/large MMA paths.
        key = (
            meta.get("A_MEMORY_MODE"), meta.get("B_MEMORY_MODE"), meta.get("SWAP_AB"),
            meta.get("PIPELINE"), meta.get("WARP_SPEC"), meta["BLOCK_SIZE_M"], config.num_warps,
            predicted <= limit,
        )
        distance = abs(predicted - limit)
        if key not in nearest or distance < nearest[key][0]:
            nearest[key] = distance, predicted, config
    assert nearest
    for _, predicted, config in nearest.values():
        compiled = compile_config(tensor_kernel, config, launch).metadata.shared
        assert (predicted <= limit) == (compiled <= limit), (config, predicted, compiled)


@pytest.mark.skipif(
    not (shared.is_sm10x() and shared.is_triton_greater_or_equal("3.8")),
    reason="weight-only allocation model requires Triton 3.8+ on sm_10x",
)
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
        compiled = compile_config(kernel, config, launch).metadata.shared
        assert predicted == compiled, config
        fits.add(compiled <= shared.sm_shared_memory_limit())
    assert fits == {False, True}
