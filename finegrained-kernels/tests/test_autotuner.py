# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Autotuner / config-infrastructure regressions hit during development — the hub-v4
crash-config pruner guards, autotuner resilience and reporting for failing configs,
activation-quant arm equivalence, and cross-process determinism; each docstring
carries its incident."""

import itertools
import json
import logging
import os
import subprocess
import sys
import weakref

import pytest
import torch
import triton
import triton.language as tl

from utils import internals, make_weights, TEST_DEVICE  # type: ignore

bayesian_autotune = internals.bayesian.bayesian_autotune
is_sm10x = internals.compat.is_sm10x
block_within_dim_pruner = internals.pruning.shared.block_within_dim_pruner
mx_config_pruner = internals.pruning.shared.mx_config_pruner
gemm_cold_banks = internals.timing.gemm_cold_banks
routed_banks = internals.timing.routed_banks
active_experts = internals.timing.active_experts
path_autotune = internals.path.path_autotune


@pytest.fixture
def full_search(monkeypatch):
    """Keep the trial budget a test's tuner declares. The suite runs in fast mode (conftest),
    whose one trial would override it, and a tuner reads the config when it is decorated."""
    monkeypatch.setenv("FINEGRAINED_AUTOTUNE_CONFIG", '{"strict": true}')


@pytest.mark.kernels_ci
def test_block_within_dim_pruner_vetoes_and_raises():
    """The fix for the crowned-garbage incident (a tuned BN=256 winner at N=128 computed
    wrong results on 40/64 rows): non-dividing tiles must be VETOED, an all-non-dividing
    grid must RAISE (the advisory fallback would hand back the wrong-result configs), and
    the ``when`` gate must scope the veto — pure config filtering, no GPU capability."""
    cfgs = [triton.Config({"BLOCK_SIZE_N": bn}) for bn in (64, 128, 256)]
    prune = block_within_dim_pruner("N", "BLOCK_SIZE_N")
    kept = prune(cfgs, {"N": 128})
    assert [c.kwargs["BLOCK_SIZE_N"] for c in kept] == [64, 128]
    with pytest.raises(ValueError, match="not a multiple of any BLOCK_SIZE_N"):
        prune(cfgs, {"N": 48})
    # the mx N-stage gate: veto only the AFFINE (SWIZZLED_SCALES=False) arm — kernels
    # without the axis (weight-only) mask their N tail and keep every BN
    gated = block_within_dim_pruner("N", "BLOCK_SIZE_N", when=lambda args: not args.get("SWIZZLED_SCALES", True))
    assert len(gated(cfgs, {"N": 128})) == 3  # axis absent -> tail-masked kernel, no veto
    assert len(gated(cfgs, {"N": 128, "SWIZZLED_SCALES": True})) == 3
    assert [c.kwargs["BLOCK_SIZE_N"] for c in gated(cfgs, {"N": 128, "SWIZZLED_SCALES": False})] == [64, 128]


@pytest.mark.kernels_ci
@pytest.mark.skipif(not is_sm10x(), reason="sm_10x-specific guard")
def test_single_trip_dot_scaled_configs_are_pruned():
    """The hub-v4 crash class: a dot_scaled config whose K-loop is a single trip
    (BLOCK_SIZE_K >= contraction dim) trips the sm_10x accumulator-init miscompile — v4
    benched such configs during tuning and died with sticky device traps. Fixed in Triton 3.9,
    where the fence lifts."""
    prune = mx_config_pruner("K")
    cfgs = [
        triton.Config(
            {
                "COMPUTE_MODE": "dot_scaled",
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": bk,
            },
            num_warps=4,
            num_stages=2,
        )
        for bk in (128, 256)
    ]
    kept = prune(cfgs, {"K": 256})
    # BK=256 == K -> single trip
    fenced = not internals.compat.is_triton_greater_or_equal("3.9")
    assert {c.kwargs["BLOCK_SIZE_K"] for c in kept} == ({128} if fenced else {128, 256})


@pytest.mark.kernels_ci
@pytest.mark.skipif(not is_sm10x(), reason="sm_10x-specific guard")
def test_wide_gate_dot_scaled_configs_are_pruned():
    """The other v4 crash class: a stacked gate|up dot_scaled wider than sm_10x's N=256
    MMA cap miscompiles (packed-E2M1 rhs -> sticky "misaligned address" trap). The MX
    pruner reads the GATE constexpr off the launch args: the same BN=256 rows must
    survive a plain (GATE-less) launch."""
    prune = mx_config_pruner("K")
    cfgs = [
        triton.Config(
            {
                "COMPUTE_MODE": "dot_scaled",
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": bn,
                "BLOCK_SIZE_K": 128,
            },
            num_warps=4,
            num_stages=2,
        )
        for bn in (64, 128, 256)  # GATE width = 2*BN
    ]
    kept = prune(cfgs, {"K": 4096, "N": 4096, "GATE": True})
    # 2*256 > the 256 cap
    assert {c.kwargs["BLOCK_SIZE_N"] for c in kept} == {64, 128}
    plain = prune(cfgs, {"K": 4096, "N": 4096, "GATE": False})
    assert {c.kwargs["BLOCK_SIZE_N"] for c in plain} == {64, 128, 256}


@pytest.mark.kernels_ci
@pytest.mark.skipif(not is_sm10x(), reason="sm_10x-specific guard")
def test_dot_arm_is_fenced_on_sm10x():
    """The ``dot`` arm computes correctly on sm_10x (forced-config probe, 2026-07-14) but
    is fenced as TPE poison: with dot rows in the grid a fresh 100-trial tune shipped dot
    winners 2-3x slower than the native dot_scaled basin (A/B'd same day). The fence must
    drop dot rows while dot_scaled survivors remain."""
    prune = mx_config_pruner("K")

    def cfg(mode, bk):
        return triton.Config(
            {
                "COMPUTE_MODE": mode,
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": bk,
            },
            num_warps=4,
            num_stages=2,
        )

    # the fence self-scopes on the As operand: mx-dynamic kernels carry the param (even
    # None-valued — the inline-quant arm still reaches the native MMA), weight-only don't
    kept = prune([cfg("dot", 32), cfg("dot_scaled", 128)], {"K": 4096, "As": None})
    assert {c.kwargs["COMPUTE_MODE"] for c in kept} == {"dot_scaled"}
    # weight-only (no As param): raw-act dot genuinely competes and must survive
    kept = prune([cfg("dot", 32), cfg("dot_scaled", 128)], {"K": 4096})
    assert {c.kwargs["COMPUTE_MODE"] for c in kept} == {"dot", "dot_scaled"}


@pytest.mark.kernels_ci
def test_dot_scaled_is_fenced_off_fp32_weight_only_activations():
    """`tl.dot_scaled` takes a bf16/fp16 lhs, and a WEIGHT-ONLY launch hands it the raw
    activation — so an fp32 one cannot compile the arm at all. It used to reach the tuner and
    fail there (87 of 107 configs on one grouped launch, 97 and 503 on 2D ones), which books a
    whole arm as compile failures instead of a declared fence; a model loaded in fp32 reaches
    it through the transformers integration. The kernels' own suite never built fp32 operands,
    which is why it went unseen. Pure config filtering, no GPU."""
    prune = mx_config_pruner("K")

    def cfg(mode):
        return triton.Config(
            {"COMPUTE_MODE": mode, "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128},
            num_warps=4,
            num_stages=2,
        )

    configs = [cfg("dot_scaled"), cfg("dot"), cfg("scalar")]
    fp32 = torch.empty(0, dtype=torch.float32)
    bf16 = torch.empty(0, dtype=torch.bfloat16)
    # weight-only (no `As`): the raw fp32 activation reaches the MMA, so the arm is dropped and
    # the software arms serve the launch
    kept = prune(configs, {"K": 4096, "A": fp32})
    assert {c.kwargs["COMPUTE_MODE"] for c in kept} == {"dot", "scalar"}
    # same launch in the deployment dtype keeps every arm
    kept = prune(configs, {"K": 4096, "A": bf16})
    assert "dot_scaled" in {c.kwargs["COMPUTE_MODE"] for c in kept}
    # an `As` operand means the activation is quantized before the MMA sees it — A's own dtype
    # is not what reaches `dot_scaled`, so fp32 must NOT fence it there
    kept = prune(configs, {"K": 4096, "A": fp32, "As": None})
    assert "dot_scaled" in {c.kwargs["COMPUTE_MODE"] for c in kept}


@pytest.mark.kernels_ci
@pytest.mark.skipif(TEST_DEVICE is None, reason="accelerator (CUDA/XPU) required")
def test_autotuner_survives_and_reports_failing_configs(caplog, full_search):
    """A config that cannot compile must score inf (not kill the tune), the tune must
    still pick a working config, and the failure must be REPORTED — inf-scoring must
    never silently hide a broken path behind a healthy one."""

    @bayesian_autotune(
        [
            triton.Config({"BLOCK": 64, "BAD": False}, num_warps=4),
            triton.Config({"BLOCK": 64, "BAD": True}, num_warps=4),
        ],
        ["N"],
        n_trials=2,  # >= grid size -> stock-exhaustive path benches EVERY config
        cache_results=False,  # disk-cached winners skip benching -> nothing to report
    )
    @triton.jit
    def _copy_kernel(X, Y, N, BLOCK: tl.constexpr, BAD: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        if BAD:
            # non-power-of-2 arange -> generic CompilationError: one of the classes stock
            # Triton does NOT forgive (unlike static_assert/OOR/PTXAS, which it infs
            # silently) — exactly what the _bench override + reporter exist for.
            offs = offs + tl.arange(0, 3)
        tl.store(Y + offs, tl.load(X + offs, mask=offs < N), mask=offs < N)

    x = torch.randn(64, device=TEST_DEVICE)
    y = torch.empty_like(x)
    with caplog.at_level(logging.WARNING, logger=internals.bayesian.__package__):
        _copy_kernel[(1,)](x, y, 64)
    torch.accelerator.synchronize()
    assert torch.equal(x, y)  # the good config won
    assert any("failed to compile" in r.getMessage() for r in caplog.records)


@pytest.mark.kernels_ci
@pytest.mark.skipif(TEST_DEVICE is None, reason="accelerator (CUDA/XPU) required")
def test_failed_configs_do_not_consume_trial_budget(full_search):
    """A config that fails to compile is skipped as if the trial never happened — the
    budget counts MEASURED configs (failures already sat outside the TPE densities;
    before this they still ate trial slots, wasting up to half the budget on grids
    where many rows cannot fit shared memory)."""

    @bayesian_autotune(
        [
            triton.Config({"BLOCK": 64, "BAD": True}, num_warps=4),
            triton.Config({"BLOCK": 64, "BAD": False}, num_warps=4),
            triton.Config({"BLOCK": 128, "BAD": False}, num_warps=4),
            triton.Config({"BLOCK": 32, "BAD": False}, num_warps=4),
        ],
        ["N"],
        n_trials=3,  # < grid size -> bayesian path; must yield 3 MEASURED configs
        n_startup_trials=2,
        cache_results=False,
    )
    @triton.jit
    def _budget_kernel(X, Y, N, BLOCK: tl.constexpr, BAD: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        if BAD:
            offs = offs + tl.arange(0, 3)  # non-power-of-2 arange -> CompilationError
        tl.store(Y + offs, tl.load(X + offs, mask=offs < N), mask=offs < N)

    x = torch.randn(32, device=TEST_DEVICE)
    y = torch.empty_like(x)
    _budget_kernel[(1,)](x, y, 32)
    torch.accelerator.synchronize()
    measured = [ms for ms in _budget_kernel.configs_timings.values() if ms != float("inf")]
    assert len(measured) == 3, _budget_kernel.configs_timings


@pytest.mark.kernels_ci
@pytest.mark.skipif(TEST_DEVICE != "cuda", reason="cold timing rotates banks in CUDA graphs")
def test_routed_banks_read_disjoint_experts():
    """Cold routed tuning shares one expert stack: each bank sends the same rows to its own experts."""
    experts = 16
    ids = torch.tensor([3, 7, 3, -1, 9], device=TEST_DEVICE, dtype=torch.int32)
    banks = routed_banks({"ExpertIds": ids}, *active_experts(ids, None, experts), 4)
    seen = set()
    for bank in banks:
        bank_ids = bank["ExpertIds"]
        assert bank_ids[3] == -1  # an off-rank sentinel stays one
        routed = set(bank_ids[bank_ids >= 0].tolist())
        assert len(routed) == 3 and not routed & seen
        assert bank_ids[0] == bank_ids[2]  # rows sharing an expert still share one
        seen |= routed
    # the stack holds 5 blocks of 3
    assert len(routed_banks({"ExpertIds": ids}, *active_experts(ids, None, experts), 6)) == 5

    start = torch.tensor([0, 0, 4, 4, 9, 9, 9, 9, 10] + [10] * 8, device=TEST_DEVICE, dtype=torch.int32)
    counts = (start[1:] - start[:-1]).tolist()
    seen = set()
    for bank in routed_banks({"ExpertStart": start}, *active_experts(None, start, experts), 5):
        bank_counts = (bank["ExpertStart"][1:] - bank["ExpertStart"][:-1]).tolist()
        assert sorted(c for c in bank_counts if c) == sorted(c for c in counts if c)
        assert bank["ExpertStart"][-1] == start[-1]
        owners = {e for e, c in enumerate(bank_counts) if c}
        assert not owners & seen
        seen |= owners


@pytest.mark.kernels_ci
@pytest.mark.skipif(TEST_DEVICE != "cuda", reason="CUDA graph timing required")
def test_cold_banks_reroute_inside_copies(monkeypatch):
    """A stack holding fewer disjoint expert sets than the rotation needs repeats its rerouted banks
    over copies, so copies stay at about twice L2 plus one stack; banks only swap B and the routing.
    Without memory for copies the rotation shrinks and reports itself incomplete."""
    weight = torch.zeros(8, 16, 16, device=TEST_DEVICE)
    nargs = {"B": weight, "ExpertIds": torch.tensor([0, 1, 1, -1], device=TEST_DEVICE, dtype=torch.int32), "N": 16}
    monkeypatch.setattr(internals.timing, "rotation_count", lambda active_bytes, device: 10)
    banks, complete = gemm_cold_banks(nargs)
    assert complete and len(banks) == 10
    assert len({bank["B"].data_ptr() for bank in banks}) == 3  # 4 rerouted banks per stack, 3 stacks
    assert all(bank.keys() == nargs.keys() and bank["N"] is nargs["N"] for bank in banks)
    assert len({tuple(bank["ExpertIds"].tolist()) + (bank["B"].data_ptr(),) for bank in banks}) == 10

    monkeypatch.setattr(internals.timing, "free_device_bytes", lambda device: 0)
    banks, complete = gemm_cold_banks(nargs)
    assert not complete and len(banks) == 4 and all(bank["B"] is weight for bank in banks)


@pytest.mark.kernels_ci
@pytest.mark.skipif(TEST_DEVICE != "cuda", reason="CUDA graph timing required")
@pytest.mark.parametrize("n_trials", [2, 3])
def test_rotating_weights_are_reused_and_released(monkeypatch, n_trials, full_search):
    """Cold graph tuning reuses identical banks across configs and frees them after the search."""
    weight = torch.randn(256, device=TEST_DEVICE)
    output = torch.empty_like(weight)
    monkeypatch.setattr(internals.timing, "rotation_count", lambda active_bytes, device: 3)
    pointers, references = {}, {}

    def observe(arguments):
        value = arguments["B"]
        pointers.setdefault(arguments["BLOCK"], set()).add(value.data_ptr())
        references[value.data_ptr()] = weakref.ref(value)

    @bayesian_autotune(
        [triton.Config({"BLOCK": block}, pre_hook=observe) for block in (32, 64, 128)],
        ["N"],
        n_trials=n_trials,
        cold_banks=gemm_cold_banks,
        cache_results=False,
    )
    @triton.jit
    def copy_weight(B, C, N, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(C + offsets, tl.load(B + offsets, offsets < N, 0), offsets < N)

    copy_weight[lambda meta: (triton.cdiv(256, meta["BLOCK"]),)](weight, output, 256)
    torch.testing.assert_close(output, weight)
    assert len(pointers) >= 2
    assert len({frozenset(values) for values in pointers.values()}) == 1
    assert all(len(values) == 3 for values in pointers.values())
    assert all(reference() is None for pointer, reference in references.items() if pointer != weight.data_ptr())


@pytest.mark.kernels_ci
@pytest.mark.skipif(TEST_DEVICE is None, reason="accelerator (CUDA/XPU) required")
def test_act_quant_arms_are_bit_equal():
    """The inline and offline activation-quant arms must produce IDENTICAL bits — the
    dtype-branched kernels rely on it (same scale-group boundaries by construction)."""
    torch.manual_seed(0)
    B, Bs = make_weights(
        256,
        512,
        TEST_DEVICE,
        [1, 32],
        weight_dtype=torch.float8_e4m3fn,
        scale_dtype=torch.float8_e8m0fnu,
    )
    A = torch.randn(4, 512, device=TEST_DEVICE, dtype=torch.bfloat16)
    # each arm pinned through the op's path tuner (affine scales: no cuBLAS route, so the Triton kernel runs)
    op = internals.matmul.mx_dynamic_matmul
    inline_out, offline_out = (
        op.paths._run(arm, (A, B, None, Bs), {"output_dtype": torch.bfloat16})[0]
        for arm in ("inline_quant", "offline_quant")
    )
    assert torch.equal(inline_out, offline_out)


@pytest.mark.kernels_ci
@pytest.mark.slow
@pytest.mark.skipif(TEST_DEVICE is None, reason="accelerator (CUDA/XPU) required")
def test_cross_process_determinism_block_dynamic_grouped():
    """The Triton pipeliner race class is PER-PROCESS (compile-time scheduling): repeats
    within one process agree, fresh processes can disagree. Compare an output checksum
    across subprocesses — a cheap CI approximation of the 15-process flake harness."""
    script = (
        # the tests' own directory, as CI runs them from elsewhere
        f"import sys; sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r});\n"
        "import torch; from utils import TEST_DEVICE, make_weights, finegrained_kernels as fg, internals\n"
        "torch.manual_seed(0)\n"
        "E,N,K,S=8,512,1024,256\n"
        "eids=torch.randint(0,E,(S,),device=TEST_DEVICE,dtype=torch.int32)\n"
        "est,gi,si=internals.scheduling.compute_grouped_scheduling(eids,E,1)\n"
        "A=torch.randn(S,K,device=TEST_DEVICE,dtype=torch.bfloat16)\n"
        "B,Bs=make_weights(N,K,TEST_DEVICE,[128,128],num_experts=E)\n"
        "out=fg.matmul_grouped(A,B,Bs=Bs,expert_start=est,output_dtype=torch.float32,gather_idx=gi,scatter_idx=si)\n"
        "print(out.double().sum().item())\n"
    )
    sums = {
        subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True).stdout.strip()
        for _ in range(3)
    }
    assert len(sums) == 1, f"cross-process outputs diverged: {sums}"


@pytest.mark.kernels_ci
@pytest.mark.skipif(TEST_DEVICE is None, reason="accelerator (CUDA/XPU) required")
def test_compile_failures_are_memoized_across_keys(caplog, full_search):
    """A config that fails at COMPILE stage is memoized on disk keyed by its compile
    determinants (source hash + config + constexpr values + dtypes) — a tune at a NEW
    shape key must skip the doomed compile and report the failure as memoized. Bench
    -stage errors are excluded by design (a sticky-context cascade must never fence
    healthy configs).

    The suite pins ``strict`` in FINEGRAINED_AUTOTUNE_CONFIG so a config the tuner cannot compile
    fails loudly instead of being forgiven (conftest). This test IS that machinery and compiles
    a deliberately doomed config, so it passes `max_failures` for its own tune — otherwise the
    first reject aborts before there is anything to memoize."""

    @bayesian_autotune(
        [
            triton.Config({"BLOCK": 64, "BAD": True}, num_warps=4),
            triton.Config({"BLOCK": 64, "BAD": False}, num_warps=4),
            triton.Config({"BLOCK": 128, "BAD": False}, num_warps=4),
            triton.Config({"BLOCK": 32, "BAD": False}, num_warps=4),
        ],
        ["N"],
        n_trials=3,
        n_startup_trials=2,
        max_failures=3,
        cache_results=False,
    )
    @triton.jit
    def _memo_kernel(X, Y, N, BLOCK: tl.constexpr, BAD: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        if BAD:
            offs = offs + tl.arange(0, 3)  # non-power-of-2 arange -> CompilationError
        tl.store(Y + offs, tl.load(X + offs, mask=offs < N), mask=offs < N)

    with caplog.at_level(logging.WARNING, logger=internals.bayesian.__package__):
        for n in (32, 64):  # two shapes -> two tuning keys, same compile signature
            x = torch.randn(n, device=TEST_DEVICE)
            y = torch.empty_like(x)
            _memo_kernel[(1,)](x, y, n)
            torch.accelerator.synchronize()
    msgs = [r.getMessage() for r in caplog.records if "failed to compile" in r.getMessage()]
    assert len(msgs) == 2, msgs
    assert "[memoized]" not in msgs[0] or "[memoized]" in msgs[1]
    assert "[memoized]" in msgs[1], msgs[1]


@pytest.mark.kernels_ci
def test_basin_anchors_cover_interior_and_wide_output_tiles():
    """Each swap basin gets an interior anchor and a wide output tile, both with
    middle K, warp, and stage settings rather than lexicographic extremes.
    """
    grid = itertools.product((False, True), (16, 64, 128), (64, 128, 256), (64, 128, 256), (4, 8, 16), (2, 4, 6))
    configs = [
        triton.Config(
            {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk, "SWAP_AB": swap},
            num_warps=warps,
            num_stages=stages,
        )
        for swap, bm, bn, bk, warps, stages in grid
    ]

    @bayesian_autotune(configs, [], path_anchor_axes=("SWAP_AB",))
    @triton.jit
    def kernel(
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        SWAP_AB: tl.constexpr,
    ):
        pass

    anchors = [configs[i] for i in kernel._basin_anchor_indices(configs)]
    assert len(anchors) == 4
    for c in anchors:
        assert c.kwargs["BLOCK_SIZE_K"] == 128
        assert c.num_warps == 8 and c.num_stages == 4
    assert [(c.kwargs["BLOCK_SIZE_M"], c.kwargs["BLOCK_SIZE_N"]) for c in anchors] == [
        (64, 128),
        (128, 256),
        (64, 128),
        (128, 256),
    ]


@pytest.mark.kernels_ci
def test_runoff_winner_uses_remeasured_candidates(monkeypatch):
    """A fourth tile's stale search sample must not beat the runoff's three fresh samples."""
    configs = [triton.Config({"BLOCK": block}) for block in (16, 32, 64, 128)]

    @bayesian_autotune(configs, [], n_trials=4, basin_probes=False, max_refine_iters=0)
    @triton.jit
    def kernel(BLOCK: tl.constexpr):
        pass

    # Exercise runoff even when the surrounding correctness run limits tuning to one trial.
    monkeypatch.setattr(kernel, "n_trials", len(configs))
    monkeypatch.setattr(kernel, "runoff", True)
    samples = {16: iter((1.0, 6.0)), 32: iter((2.0, 5.0)), 64: iter((3.0, 7.0)), 128: iter((4.0,))}
    monkeypatch.setattr(kernel, "_bench", lambda *args, config, **kwargs: next(samples[config.kwargs["BLOCK"]]))
    winner = kernel._bayesian_search(configs, (), {}, ())
    assert winner.kwargs["BLOCK"] == 32


@pytest.mark.kernels_ci
def test_coupled_axes_cross_refinement_valley(monkeypatch):
    """K and pipeline stages must change together when either change alone is slower: a declared coupling or the
    pair step (two-axis neighbors of the converged winner) crosses the valley, plain coordinate descent does not."""
    configs = [triton.Config({"BLOCK_SIZE_K": bk}, num_stages=stages) for bk in (128, 256) for stages in (2, 3)]
    scores = {(128, 2): 10.0, (128, 3): 12.0, (256, 2): 12.0, (256, 3): 1.0}
    winners = []
    for coupled_axes, max_pair_trials in (((), 0), ((("BLOCK_SIZE_K", "num_stages"),), 0), ((), 24)):

        @bayesian_autotune(configs, [], coupled_axes=coupled_axes, cache_results=False)
        @triton.jit
        def kernel(BLOCK_SIZE_K: tl.constexpr):
            pass

        monkeypatch.setattr(kernel, "n_trials", 2)
        monkeypatch.setattr(kernel, "n_startup_trials", 2)
        monkeypatch.setattr(kernel, "runoff", False)
        monkeypatch.setattr(kernel, "basin_probes", True)
        monkeypatch.setattr(kernel, "max_refine_iters", 1)
        monkeypatch.setattr(kernel, "max_pair_trials", max_pair_trials)
        monkeypatch.setattr(kernel, "_basin_anchor_indices", lambda configs: [0, 1])
        monkeypatch.setattr(
            kernel, "_bench", lambda *args, config, **kwargs: scores[(config.kwargs["BLOCK_SIZE_K"], config.num_stages)]
        )
        winner = kernel._bayesian_search(configs, (), {}, ())
        winners.append((winner.kwargs["BLOCK_SIZE_K"], winner.num_stages))
    assert winners == [(128, 2), (256, 3), (256, 3)]


@pytest.mark.kernels_ci
def test_force_restricts_tuning_to_matching_configs(monkeypatch):
    """``force`` in FINEGRAINED_AUTOTUNE_CONFIG tunes only the pruned configs carrying the forced values (an
    axis the kernel lacks is ignored), and raises when none survives."""

    def tuned(force):
        monkeypatch.setenv("FINEGRAINED_AUTOTUNE_CONFIG", json.dumps({"strict": True, "force": force}))

        @bayesian_autotune(
            [triton.Config({"BLOCK": b}, num_warps=w) for b in (32, 64, 128) for w in (2, 4)],
            ["N"],
            n_trials=6,
            cache_results=False,
        )
        @triton.jit
        def _force_kernel(X, Y, N, BLOCK: tl.constexpr):
            offs = tl.arange(0, BLOCK)
            tl.store(Y + offs, tl.load(X + offs, mask=offs < N), mask=offs < N)

        x = torch.randn(256, device=TEST_DEVICE)
        _force_kernel[(1,)](x, torch.empty_like(x), 16)
        return _force_kernel.best_config

    best = tuned({"BLOCK": 64, "num_warps": 4, "PIPELINE": "tile_loop"})
    assert best.kwargs["BLOCK"] == 64 and best.num_warps == 4
    with pytest.raises(RuntimeError, match="no pruned config matches"):
        tuned({"BLOCK": 16})


def _matmul_chain(x, rounds):
    for _ in range(rounds):
        x = x @ x
    return x


@pytest.mark.kernels_ci
def test_path_tuner_takes_and_keeps_the_faster_path(monkeypatch, tmp_path):
    """A size-threshold branch turned into a measured choice: an untuned key times every offered path and keeps the
    faster one, stored under ``cache_dir``; later calls take it without timing again, and a single offered path needs
    no timing."""
    monkeypatch.setenv("FINEGRAINED_AUTOTUNE_CONFIG", json.dumps({"cache_dir": str(tmp_path)}))
    taken = []

    @path_autotune(("slow", "fast"))
    def chain(x, offered=None):
        path = chain.paths.choose((x.shape[0],), offered)
        taken.append(path)
        return _matmul_chain(x, 32 if path == "slow" else 1)

    x = torch.randn(1024, 1024, device=TEST_DEVICE) / 32
    chain(x)
    assert chain.paths.cache == {(1024, "slow", "fast"): "fast"}
    assert [path.name for path in tmp_path.glob("*/*.json")] == ["chain.path_autotune.json"]
    taken.clear()
    chain(x)
    chain(x, offered=("slow",))
    assert taken == ["fast", "slow"]
    assert set(chain.paths.cache) == {(1024, "slow", "fast")}


@pytest.mark.kernels_ci
def test_path_tuner_force_and_graph_capture(monkeypatch):
    """``{"force": {name: path}}`` pins a path wherever it is offered, and inside CUDA-graph capture, where nothing can
    be timed, an undecided key takes the first path without caching a decision."""
    monkeypatch.setenv("FINEGRAINED_AUTOTUNE_CONFIG", json.dumps({"force": {"forced_chain": "slow"}}))

    @path_autotune(("fast", "slow"))
    def forced_chain(x):
        return _matmul_chain(x, 2 if forced_chain.paths.choose((x.shape[0],)) == "slow" else 1)

    @path_autotune(("first", "second"))
    def captured_chain(x):
        return _matmul_chain(x, 2 if captured_chain.paths.choose((x.shape[0],)) == "second" else 1)

    x = torch.randn(256, 256, device=TEST_DEVICE) / 16
    torch.testing.assert_close(forced_chain(x), _matmul_chain(x, 2))
    assert forced_chain.paths.cache == {}
    y = torch.randn(512, 512, device=TEST_DEVICE) / 16
    _matmul_chain(y, 1)  # cuBLAS initializes outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = captured_chain(y)
    graph.replay()
    torch.testing.assert_close(out, _matmul_chain(y, 1))
    assert (512, "first", "second") not in captured_chain.paths.cache
