"""Compare the pre-PTX shared-memory check with the byte count reported by Triton."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from triton.runtime.driver import driver

from shared_memory import admitted_configs, capture_launch, compile_config, shared, tensor_kernel, tensor_launch
from test_ops import (
    Problem,
    _make_weights,
    _op,
    _routed,
    block_fp8_weight_only_matmul_grouped_kernel,
    int_weight_only_matmul_2d_kernel,
)
from utils import WEIGHTS, internals

allocation = internals.allocation
pytestmark = pytest.mark.skipif(
    not (shared.is_sm10x() and allocation.has_shared_memory_analysis()),
    reason="the test tiles require Blackwell and Triton 3.8+",
)


def check_allocations(kernel, launch, configs):
    assert configs
    limit = shared.sm_shared_memory_limit()
    device = driver.active.get_current_device()
    sizes = []
    for config in configs:
        kernels = kernel.fn.device_caches[device][0]
        measured = []

        def measure(*args):
            required = allocate(*args)
            measured.append(required)
            return required

        allocate = allocation._allocate_shared_memory
        # Exercise the allocation passes even with a warm Triton cache.
        with (
            patch.dict(kernels, clear=True),
            patch.object(kernel.fn, "_oversized", {}),
            patch.object(allocation, "get_cache_manager", return_value=SimpleNamespace(get_group=lambda _: None)),
            patch.object(allocation, "_allocate_shared_memory", side_effect=measure),
            patch.object(kernel.fn, "compile", wraps=kernel.fn.compile) as codegen,
        ):
            try:
                compiled = compile_config(kernel, config, launch)
            except allocation.SharedMemoryExceeded:
                codegen.assert_not_called()
                with patch.object(allocation, "max_shared_mem", return_value=float("inf")):
                    compiled = compile_config(kernel, config, launch)
                assert compiled.metadata.shared > limit, config
            else:
                assert compiled.metadata.shared <= limit, config
        assert measured == [compiled.metadata.shared], (config, measured, compiled.metadata.shared)
        sizes.append(compiled.metadata.shared)
    return {size <= limit for size in sizes}


@pytest.mark.parametrize("gate,bias,dtype", [(False, False, torch.bfloat16), (True, True, torch.float32)])
def test_tensor_2d_shared_matches_compiled_kernel(gate, bias, dtype):
    launch = tensor_launch(gate, bias, dtype, m=272)
    configs = [
        config for config in admitted_configs(tensor_kernel, launch)
        if config.kwargs["BLOCK_SIZE_M"] == 64
        and config.kwargs["BLOCK_SIZE_N"] == 128
        and config.kwargs["BLOCK_SIZE_K"] == 256
        and config.num_stages in (2, 6)
        and config.num_warps == 4
        and config.kwargs.get("A_MEMORY_MODE") == config.kwargs.get("B_MEMORY_MODE")
    ]
    assert check_allocations(tensor_kernel, launch, configs) == {False, True}


@pytest.mark.parametrize("weights,gate,op,kernel", [
    ("fp8_tensor", False, "grouped", block_fp8_weight_only_matmul_grouped_kernel),
    ("int4", True, "matmul", int_weight_only_matmul_2d_kernel),
])
def test_weight_only_shared_matches_compiled_kernel(weights, gate, op, kernel):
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
    bm, bn, bk = (32, 128, 256) if op == "grouped" else (16, 64, 512)
    configs = [
        config for config in admitted_configs(kernel, launch)
        if config.num_warps == 4 and config.kwargs.get("WARP_SPEC")
        and config.kwargs.get("B_MEMORY_MODE") == "host_descriptor"
        and config.kwargs.get("PIPELINE", "k_loop") == "k_loop"
        and config.kwargs.get("K_SLICES", 1) == 1
        and config.kwargs.get("SCALE_MODE", "tile") == "tile"
        and config.kwargs.get("SWAP_AB")
        and (config.kwargs["BLOCK_SIZE_M"], config.kwargs["BLOCK_SIZE_N"], config.kwargs["BLOCK_SIZE_K"])
        == (bm, bn, bk)
    ]
    assert check_allocations(kernel, launch, configs) == {False, True}
