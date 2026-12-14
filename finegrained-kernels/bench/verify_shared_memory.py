"""Check the shared-memory model against every supported FP8 tile on the active GPU.

Set LOCAL_KERNELS to the staged build before running this script. Compiling the
kernels supplies TTGIR and shared-memory metadata without launching them.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from shared_memory import (  # noqa: E402
    EPILOGUES,
    compile_config,
    configs_without_shared_memory_pruning,
    dense,
    measure_tensor_shared,
    shared,
    tensor_configs,
    tensor_kernel,
    tensor_launch,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--check-unmodeled", action="store_true", help="also check the limit verdict of production fallback configs"
    )
    args = parser.parse_args()
    limit = shared.sm_shared_memory_limit()
    configs_checked = byte_mismatches = false_keeps = false_drops = 0
    original_false_keeps = original_false_drops = 0
    unmodeled = fallback_false_keeps = fallback_false_drops = 0
    with ThreadPoolExecutor(args.workers) as executor:
        for epilogue in EPILOGUES:
            launch = tensor_launch(*epilogue)
            configs = list(tensor_configs(launch))
            measurements = executor.map(measure_tensor_shared, configs, [launch] * len(configs))
            for config, compiled in zip(configs, measurements, strict=True):
                predicted = dense.tensor_2d_smem(config, launch)
                original = shared.fp8_dot_smem(config, launch)
                configs_checked += 1
                byte_mismatches += predicted != compiled
                false_keeps += predicted <= limit < compiled
                false_drops += compiled <= limit < predicted
                original_false_keeps += original <= limit < compiled
                original_false_drops += compiled <= limit < original
                if predicted != compiled:
                    print(f"{epilogue}, {config}: predicted {predicted} B, compiled {compiled} B", flush=True)
            fallback = [
                c for c in configs_without_shared_memory_pruning(tensor_kernel, launch)
                if not dense.tensor_2d_memory_modeled(c, launch)
            ]
            unmodeled += len(fallback)
            if args.check_unmodeled:
                measurements = executor.map(
                    compile_config, [tensor_kernel] * len(fallback), fallback, [launch] * len(fallback)
                )
                for config, kernel in zip(fallback, measurements, strict=True):
                    predicted = dense.tensor_2d_smem(config, launch)
                    compiled = kernel.metadata.shared
                    fallback_false_keeps += predicted <= limit < compiled
                    fallback_false_drops += compiled <= limit < predicted
                    if (predicted <= limit) != (compiled <= limit):
                        print(
                            f"Fallback {epilogue}, {config}: predicted {predicted} B, compiled {compiled} B", flush=True
                        )
    device = torch.cuda.get_device_name()
    try:
        build = version("triton")
    except PackageNotFoundError:
        build = triton.__version__
    print(f"{device}, Triton {build}, {limit} B: {configs_checked} measured configs")
    print(f"Stack model: {original_false_keeps} false keeps, {original_false_drops} false drops")
    print(f"New model: {byte_mismatches} byte mismatches, {false_keeps} false keeps, {false_drops} false drops")
    print(f"Production configs outside the exact model: {unmodeled}")
    if args.check_unmodeled:
        print(f"Fallback: {fallback_false_keeps} false keeps, {fallback_false_drops} false drops")
    if not configs_checked or byte_mismatches or fallback_false_keeps or fallback_false_drops:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
