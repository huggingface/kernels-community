"""Check the analytical rings and calibrated scratch against compiled dense FP8 kernels."""

import pytest
import torch
import triton

from shared_memory import EPILOGUES, dense, measure_tensor_shared, shared, tensor_configs, tensor_launch


@pytest.mark.skipif(
    not (shared.is_sm10x() and shared.is_triton_greater_or_equal("3.9")),
    reason="dense FP8 tcgen05 allocation model requires Triton 3.9+",
)
@pytest.mark.parametrize("epilogue", EPILOGUES)
def test_tensor_2d_shared_matches_compiled_kernel(epilogue):
    launch = tensor_launch(*epilogue)
    scratch_table = dense._tensor_2d_scratch(torch.cuda.get_device_capability(), triton.__version__)
    assert dense.TENSOR_2D_SCRATCH_FILE.is_file(), "the kernel build omitted the scratch table"
    limit = shared.sm_shared_memory_limit()
    groups = {}
    for key, config in tensor_configs(launch):
        meta = config.kwargs
        group = (meta["BLOCK_SIZE_M"], meta["A_MEMORY_MODE"], meta.get("WARP_SPEC", False))
        predicted = dense.tensor_2d_smem(config, launch)
        groups.setdefault(group, []).append((predicted, key, config))
    assert groups
    for configs in groups.values():
        # Check both sides of the resource limit for each ring layout.
        fitting = [entry for entry in configs if entry[0] <= limit]
        overflowing = [entry for entry in configs if entry[0] > limit]
        sampled = [max(fitting, key=lambda entry: entry[0])] if fitting else []
        if overflowing:
            sampled.append(min(overflowing, key=lambda entry: entry[0]))
        for predicted, key, config in sampled:
            actual, scratch = measure_tensor_shared(config, launch)
            if scratch_table:
                assert scratch_table[key] == scratch
                assert predicted == actual, config
                assert (predicted <= limit) == (actual <= limit), config
            else:
                assert predicted <= actual, config
