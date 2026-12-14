"""Compile the public dense FP8 launch and verify its explicit shared-memory buffers."""

import math
import re
from collections import Counter
from itertools import product
from unittest.mock import patch

import torch

from utils import finegrained_kernels, internals, sweep_configs


dense = internals.pruning.dense
shared = internals.pruning.shared
tensor_kernel = internals.matmul.w8a8_tensor_dynamic_fp8_matmul_kernel
EPILOGUES = tuple(product((False, True), (False, True), (torch.bfloat16, torch.float32)))


class CaptureLaunch(Exception):
    pass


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


def compile_config(kernel, config, launch):
    full = {**kernel.launch_snapshot(launch), **config.all_kwargs()}
    if config.pre_hook:
        config.pre_hook(full)
    return kernel.fn.run(**full, grid=(1,), warmup=True)


def measure_tensor_shared(config, launch):
    compiled = compile_config(tensor_kernel, config, launch)
    rings, barriers = dense.tensor_2d_buffers(config, launch)
    assert_shared_allocations(compiled, config, rings, barriers)
    return compiled.metadata.shared


def assert_shared_allocations(compiled, config, rings, barriers):
    expected = Counter([("operand", size) for size in rings] + [("barrier", size) for size in barriers])
    actual = Counter()
    for op in re.findall(r"ttg\.local_alloc[^\n]*", compiled.asm["ttgir"]):
        match = re.search(r"-> !ttg\.memdesc<((?:\d+x)+)(\w+),", op)
        assert match is not None, op
        shape, dtype = match.groups()
        width = {"f8E4M3FN": 1, "f16": 2, "bf16": 2, "i64": 8}[dtype]
        kind = "barrier" if dtype == "i64" else "operand"
        actual[kind, math.prod(map(int, shape.rstrip("x").split("x"))) * width] += 1
    assert actual == expected, f"{config}: TTGIR {actual} != modeled {expected}"
