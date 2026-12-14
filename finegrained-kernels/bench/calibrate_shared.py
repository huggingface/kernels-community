"""Regenerate the dense FP8 shared-memory scratch table on the active CUDA device.

Point LOCAL_KERNELS at a local finegrained-kernels build, then run
`python bench/calibrate_shared.py` from finegrained-kernels.
The calibration compiles kernels through the real launch arguments without dispatching them.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from shared_memory import EPILOGUES, dense, measure_tensor_shared, shared, tensor_configs, tensor_launch  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "torch-ext/finegrained_kernels/pruning/tensor_2d_shared.json"
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    table = {}
    limit = shared.sm_shared_memory_limit()
    false_keeps = false_drops = 0
    with ThreadPoolExecutor(args.workers) as executor:
        for epilogue in EPILOGUES:
            launch = tensor_launch(*epilogue)
            configs = list(tensor_configs(launch))
            measurements = executor.map(lambda pair: measure_tensor_shared(pair[1], launch), configs)
            for (key, config), (actual, scratch) in zip(configs, measurements, strict=True):
                predicted = shared.fp8_dot_smem(config, launch)
                false_keeps += predicted <= limit < actual
                false_drops += actual <= limit < predicted
                table[key] = scratch
            print(f"{epilogue}: {len(table)} cumulative entries", flush=True)
    if not table:
        raise RuntimeError("no matching dense FP8 configurations")
    data = {"capability": torch.cuda.get_device_capability(), "triton": dense.triton_build_version(), "scratch": table}
    args.output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    device = torch.cuda.get_device_name()
    print(f"{device}, {limit} B: stack model {false_keeps} false keeps, {false_drops} false drops")
    print(f"{len(table)} entries written to {args.output}")


if __name__ == "__main__":
    main()
