import pytest

import xpu_ci


CI_TESTS = [
    "torch216-cu132-x86_64-linux",
    "torch217-xpu20262-aarch64-linux",
    "torch214-cxx11-xpu20261-x86_64-linux",
    "torch216-xpu202610-x86_64-linux",
    "torch216-xpu20262-x86_64-linux",
]


@pytest.mark.parametrize(
    "requested, expected",
    [
        ("", "torch216-xpu20262-x86_64-linux"),
        ("2.16", "torch216-xpu20262-x86_64-linux"),
        ("2.14", "torch214-cxx11-xpu20261-x86_64-linux"),
    ],
)
def test_select_variant(requested, expected):
    assert xpu_ci.select_variant(CI_TESTS, requested) == expected


@pytest.mark.parametrize("ci_tests, requested", [([], ""), (CI_TESTS, "2.17")])
def test_missing_xpu_variant_fails(ci_tests, requested):
    with pytest.raises(ValueError, match="No x86_64-linux XPU ci-test"):
        xpu_ci.select_variant(ci_tests, requested)
