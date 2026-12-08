import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parent.parent / "workflows" / "generate-build-matrix.py"
)

SPEC = importlib.util.spec_from_file_location("generate_build_matrix", SCRIPT)
gbm = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = gbm
SPEC.loader.exec_module(gbm)


OVERRIDES = {
    "cuda": {
        "max-jobs": 2,
        "cores": 16,
        "aarch64-linux": {"max-jobs": 1},
    },
    "xpu": {"aarch64-linux": {"cores": 4}},
}


def test_defaults_without_overrides():
    assert gbm.resolve_concurrency({}, "cuda", "x86_64-linux") == {
        "max_jobs": gbm.DEFAULT_MAX_JOBS,
        "cores": gbm.DEFAULT_CORES,
    }


def test_backend_overrides_apply_to_every_arch():
    assert gbm.resolve_concurrency(OVERRIDES, "cuda", "x86_64-linux") == {
        "max_jobs": 2,
        "cores": 16,
    }


def test_arch_overrides_take_precedence_per_key():
    assert gbm.resolve_concurrency(OVERRIDES, "cuda", "aarch64-linux") == {
        "max_jobs": 1,
        "cores": 16,
    }


def test_arch_overrides_fall_back_to_defaults():
    assert gbm.resolve_concurrency(OVERRIDES, "xpu", "aarch64-linux") == {
        "max_jobs": gbm.DEFAULT_MAX_JOBS,
        "cores": 4,
    }
    assert gbm.resolve_concurrency(OVERRIDES, "xpu", "x86_64-linux") == {
        "max_jobs": gbm.DEFAULT_MAX_JOBS,
        "cores": gbm.DEFAULT_CORES,
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"cuda": {"aarch64": {"max-jobs": 1}}},
        {"cuda": {"max_jobs": 1}},
        {"cuda": {"aarch64-linux": {"aarch64-linux": {"cores": 1}}}},
        {"cuda": {"aarch64-linux": 1}},
        {"cuda": {"cores": "12"}},
        {"cuda": {"cores": True}},
        {"cude": {"cores": 12}},
        {"cuda": []},
    ],
)
def test_invalid_overrides_are_rejected(overrides):
    with pytest.raises(SystemExit):
        gbm.validate_kernel_overrides("k", overrides)


def test_repo_overrides_are_valid():
    for kernel, overrides in gbm.load_concurrency_overrides().items():
        gbm.validate_kernel_overrides(kernel, overrides)


def test_matrix_uses_per_arch_overrides(monkeypatch, capsys):
    monkeypatch.setattr(gbm, "load_concurrency_overrides", lambda: {"k": OVERRIDES})
    monkeypatch.setattr(
        sys, "argv", ["generate-build-matrix.py", '["cuda"]', '["cuda"]']
    )
    monkeypatch.setenv("KERNEL", "k")
    monkeypatch.delenv("BACKENDS_FILTER", raising=False)
    gbm.main()
    by_arch = {
        entry["arch"]: (entry["max_jobs"], entry["cores"])
        for entry in json.loads(capsys.readouterr().out)["include"]
    }
    assert by_arch == {"x86_64-linux": (2, 16), "aarch64-linux": (1, 16)}


BUILD_TOML = """
[kernel.a]
language = "cpp-cuda"
cuda-capabilities = ["8.0", "9.0", "10.0"]

[kernel.b]
language = "cpp-cuda"
cuda-capabilities = ["9.0"]

[kernel.c]
language = "cpp-cpu"
cuda-capabilities = ["1", "2", "3", "4", "5"]

[kernel.d]
language = "cpp-rocm"
rocm-archs = ["gfx90a", "gfx942"]
"""


@pytest.fixture
def kernel_builder(tmp_path):
    src = tmp_path / "kernel-builder" / "kernel-builder" / "src"
    src.mkdir(parents=True)
    (src / "cuda_supported_archs.json").write_text(json.dumps(["x"] * 12))
    (src / "rocm_supported_archs.json").write_text(json.dumps(["x"] * 14))
    return tmp_path / "kernel-builder"


def run_matrix(monkeypatch, capsys, backends, build_toml=None, kernel_builder=None):
    monkeypatch.setattr(gbm, "load_concurrency_overrides", lambda: {"k": OVERRIDES})
    monkeypatch.setattr(
        sys, "argv", ["generate-build-matrix.py", json.dumps(backends), "[]"]
    )
    monkeypatch.setenv("KERNEL", "k")
    monkeypatch.delenv("BACKENDS_FILTER", raising=False)
    for name, value in (("BUILD_TOML", build_toml), ("KERNEL_BUILDER", kernel_builder)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, str(value))
    gbm.main()
    return {
        entry["backend"]: entry
        for entry in json.loads(capsys.readouterr().out)["include"]
    }


def sizing(entry):
    return entry["max_jobs"], entry["cores"], entry.get("gpu_archs")


def test_incremental_sizing(monkeypatch, capsys, tmp_path, kernel_builder):
    build_toml = tmp_path / "build.toml"
    build_toml.write_text(BUILD_TOML)
    entries = run_matrix(
        monkeypatch,
        capsys,
        ["cpu", "cuda", "rocm", "tpu", "xpu"],
        build_toml,
        kernel_builder,
    )
    # cuda: largest explicit list, ignoring the cpu entry and the overrides.
    assert sizing(entries["cuda"]) == (8, 3, 3)
    assert sizing(entries["rocm"]) == (12, 2, 2)
    assert sizing(entries["cpu"]) == (24, 1, 1)
    assert sizing(entries["xpu"]) == (24, 1, 1)
    assert sizing(entries["tpu"]) == (gbm.DEFAULT_MAX_JOBS, gbm.DEFAULT_CORES, None)
    assert {b: e["incremental"] for b, e in entries.items()} == {
        "cpu": True,
        "cuda": True,
        "rocm": True,
        "tpu": False,
        "xpu": True,
    }
    assert entries["cuda"]["parallelism"] == 24


def test_incremental_default_gpu_archs(monkeypatch, capsys, tmp_path, kernel_builder):
    build_toml = tmp_path / "build.toml"
    build_toml.write_text(
        BUILD_TOML
        + '[kernel.e]\nlanguage = "cpp-cuda"\n[kernel.f]\nlanguage = "cpp-rocm"\n'
    )
    entries = run_matrix(
        monkeypatch, capsys, ["cuda", "rocm"], build_toml, kernel_builder
    )
    assert sizing(entries["cuda"]) == (2, 12, 12)
    assert sizing(entries["rocm"]) == (1, 14, 14)


def test_incremental_gpu_archs_floor(tmp_path, kernel_builder):
    build_toml = tmp_path / "build.toml"
    build_toml.write_text('[kernel.a]\nlanguage = "cpp-cuda"\ncuda-capabilities = []\n')
    assert gbm.count_gpu_archs(build_toml, kernel_builder, "cuda") == 1
    assert gbm.count_gpu_archs(build_toml, kernel_builder, "rocm") == 1


def test_non_incremental_matrix_is_unchanged(monkeypatch, capsys, tmp_path):
    build_toml = tmp_path / "build.toml"
    build_toml.write_text(BUILD_TOML)
    entries = run_matrix(monkeypatch, capsys, ["cpu", "cuda"], build_toml)
    assert entries == {
        "cpu": {
            "backend": "cpu",
            "arch": "x86_64-linux",
            "runner": "aws-highmemory-32-plus-nix",
            "max_jobs": gbm.DEFAULT_MAX_JOBS,
            "cores": gbm.DEFAULT_CORES,
        },
        "cuda": {
            "backend": "cuda",
            "arch": "x86_64-linux",
            "runner": "aws-highmemory-32-plus-nix",
            "max_jobs": 2,
            "cores": 16,
        },
    }
