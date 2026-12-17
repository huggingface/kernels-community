import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import ci_tests  # noqa: E402

CI_TESTS = [
    "torch210-cpu-x86_64-linux",
    "torch210-rocm70-x86_64-linux",
    "torch214-rocm72-x86_64-linux",
    "torch215-cu132-x86_64-linux",
    "torch215-rocm100-x86_64-linux",
    "torch215-rocm714-x86_64-linux",
]

CPP_ROCM = {"kernel": {"k": {"language": "cpp-rocm", "rocm-archs": ["gfx90a", "gfx942"]}}}
GFX1201_ONLY = {"kernel": {"k": {"language": "cpp-rocm", "rocm-archs": ["gfx1201"]}}}
LINUX = "x86_64-linux"
ALL = {"cpu", "cuda", "rocm", "xpu"}


def probe(built=ALL, backend_ci_tests=None, ci_test=True, ci_tests=CI_TESTS):
    tests = built if backend_ci_tests is None else backend_ci_tests
    return {"backendCi": set(built), "backendCiTests": set(tests), "ci-test": ci_test, "ciTests": ci_tests}


def planned(config, probe, backends, system=LINUX):
    tests, messages = ci_tests.plan_tests(config, probe, system, backends)
    return {t["backend"]: t["attr"] for t in tests}, "\n".join(messages)


def test_each_backend_runs_its_own_test():
    attrs, _ = planned(CPP_ROCM, probe(), ALL)
    assert attrs == {b: f"backendCiTests.{b}" for b in ALL}


def test_entries_carry_their_runner():
    tests, _ = ci_tests.plan_tests(CPP_ROCM, probe(), LINUX, {"xpu"})
    assert tests == [{"backend": "xpu", "attr": "backendCiTests.xpu", **ci_tests.RUNNERS["xpu"]}]


def test_only_built_backends_are_tested():
    attrs, _ = planned(CPP_ROCM, probe(), {"cpu", "xpu"})
    assert set(attrs) == {"cpu", "xpu"}


def test_backends_without_runner_are_build_only():
    attrs, message = planned({}, probe(built={"tpu"}), {"tpu"})
    assert attrs == {}
    assert "tpu: build-only" in message


def test_metal_is_tested_on_darwin_only():
    attrs, _ = planned({}, probe(built={"metal"}), {"metal"}, system="aarch64-darwin")
    assert attrs == {"metal": "backendCiTests.metal"}
    attrs, message = planned({}, probe(built={"metal"}), {"metal"})
    assert attrs == {} and "build-only" in message


def test_old_kernel_builder_falls_back_for_cuda_and_rocm():
    # 7.14 is older than 10.0 even though 714 > 100.
    attrs, message = planned(CPP_ROCM, probe(backend_ci_tests=()), ALL)
    assert attrs == {"cuda": "ci-test", "rocm": "ciTests.torch215-rocm714-x86_64-linux"}
    assert "cpu: skipped" in message and "xpu: skipped" in message
    assert "update_flakes" in message


def test_old_kernel_builder_ci_test_is_the_first_backend():
    attrs, _ = planned({}, probe(built={"cpu"}, backend_ci_tests=()), {"cpu"})
    assert attrs == {"cpu": "ci-test"}
    attrs, _ = planned({}, probe(built={"metal", "cpu"}, backend_ci_tests=()), {"metal"}, "aarch64-darwin")
    assert attrs == {"metal": "ci-test"}


def test_old_kernel_builder_never_falls_back_for_xpu():
    attrs, _ = planned({}, probe(built={"cpu", "xpu"}, backend_ci_tests=()), {"cpu", "xpu"})
    assert attrs == {}


def test_filtered_out_first_backend_does_not_take_ci_test():
    # ci-test is the cuda test even when only rocm is built in this run.
    attrs, _ = planned({}, probe(backend_ci_tests=(), ci_tests=[]), {"rocm"})
    assert attrs == {}


def test_rocm_version_decoding():
    assert ci_tests._rocm_version("70") == (7, 0)
    assert ci_tests._rocm_version("714") == (7, 14)
    assert ci_tests._rocm_version("100") == (10, 0)


def test_skips_rocm_archs_without_runner_gpu():
    attrs, message = planned(GFX1201_ONLY, probe(), {"rocm"})
    assert attrs == {}
    assert "gfx942" in message


def test_default_archs_and_triton_kernels_run_on_rocm():
    assert ci_tests.rocm_runs_on_runner({"kernel": {"k": {"language": "cpp-rocm"}}})
    assert ci_tests.rocm_runs_on_runner({})
