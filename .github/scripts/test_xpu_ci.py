import pytest

import xpu_ci


TORCH_213 = "torch213-xpu20260-x86_64-linux"
TORCH_215 = "torch215-xpu20261-x86_64-linux"
ABI_213 = "torch-stable-abi213-xpu20261-x86_64-linux"
LEGACY = "torch214-cxx11-xpu20261-x86_64-linux"


@pytest.mark.parametrize(
    "built, ci_tests, requested, expected",
    [
        ([TORCH_213, TORCH_215], [TORCH_213, TORCH_215], "", TORCH_215),
        (
            [TORCH_213, TORCH_215],
            [TORCH_213, TORCH_215],
            "2.13",
            TORCH_213,
        ),
        ([ABI_213], [TORCH_213, TORCH_215], "", TORCH_215),
        ([ABI_213], [LEGACY], "", LEGACY),
        (
            ["torch-xpu"],
            [LEGACY, "torch215-cu132-x86_64-linux"],
            "",
            LEGACY,
        ),
    ],
)
def test_select_from_built_bundle(built, ci_tests, requested, expected):
    assert xpu_ci.select_variant(built, ci_tests, requested) == expected


@pytest.mark.parametrize(
    "ci_tests, requested",
    [
        ([TORCH_213], ""),
        (["torch212-xpu20261-x86_64-linux"], ""),
        ([TORCH_215], "2.13"),
    ],
)
def test_incompatible_torch_or_oneapi_fails(ci_tests, requested):
    with pytest.raises(ValueError, match="No XPU test environment"):
        xpu_ci.select_variant([ABI_213], ci_tests, requested)
