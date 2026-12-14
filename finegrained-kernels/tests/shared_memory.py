"""Compile the kernels and descriptor boxes used by the public GEMM launches."""

from unittest.mock import patch

import torch

from utils import finegrained_kernels, internals, sweep_configs


shared = internals.pruning.shared
tensor_kernel = internals.matmul.w8a8_tensor_dynamic_fp8_matmul_kernel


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


def tensor_launch(gate, with_bias, dtype, *, m=256, n=1024, k=2048):
    rows = n * (2 if gate else 1)
    a = torch.empty((m, k), device="cuda", dtype=torch.float8_e4m3fn)
    b = torch.empty((rows, k), device="cuda", dtype=torch.float8_e4m3fn)
    a_scale = torch.ones(m, device="cuda")
    b_scale = torch.ones((rows, 1), device="cuda")
    bias = torch.zeros(rows, device="cuda", dtype=torch.bfloat16) if with_bias else None
    with patch.object(internals.matmul.w8a8_tensor_dynamic_fp8_matmul.paths, "forced", "triton"):
        return capture_launch(
            tensor_kernel, finegrained_kernels.matmul_2d, a, b, a_scale, b_scale,
            gate=gate, bias=bias, output_dtype=dtype,
        )



def compile_config(kernel, config, launch):
    full = {**kernel.launch_snapshot(launch), **config.all_kwargs()}
    if config.pre_hook:
        config.pre_hook(full)
    return kernel.fn.run(**full, grid=(1,), warmup=True)


def admitted_configs(kernel, launch):
    return sweep_configs(kernel.early_config_prune(kernel.configs, launch))
