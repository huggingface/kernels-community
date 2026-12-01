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

"""The config search of ``BayesianAutotuner`` (``_bayesian_search``), in order:

1. seed: one anchor per categorical basin (``_basin_anchor_indices``), the closest tuned key's winner
   (``_warm_start_index``), then seeded-random configs;
2. TPE: bench the unmeasured config maximizing the good/bad per-dimension density ratio, up to ``n_trials``
   measured configs;
3. refine: coordinate descent from the best, a two-axis pair step, and descent inside every other declared path
   branch;
4. runoff: re-time the finalists back to back and crown the winner of that comparison.
"""

import json
import logging
import math
import random
import time
from collections import defaultdict
from typing import Dict, List

from triton.runtime.autotuner import Config

logger = logging.getLogger(__name__)


class ConfigSearch:
    """Mixin of ``BayesianAutotuner``: the search over one key's pruned configs."""

    def _search_signatures(self, configs: List[Config]):
        signatures = []
        for config in configs:
            values = config.all_kwargs()
            signature = {(name,): value for name, value in values.items() if name not in self._coupled_names}
            for group in self.coupled_axes:
                # a field some grid families leave at the kernel default (e.g. SWAP_AB) couples as None there
                signature[group] = tuple(values.get(name) for name in group)
            signatures.append(tuple(sorted(signature.items())))
        return signatures

    def _bayesian_search(self, configs: List[Config], args, kwargs, key) -> Config:
        timings: Dict[int, float] = {}
        sigs = self._search_signatures(configs)

        def bench_idx(idx: int) -> float:
            if idx in timings:
                return timings[idx]
            try:
                ms = self._bench(*args, config=configs[idx], **kwargs)
                if isinstance(ms, (tuple, list)):
                    ms = ms[0]
                timings[idx] = float(ms)
            except Exception:
                timings[idx] = float("inf")
            self._log_result(key, configs[idx], timings[idx])
            return timings[idx]

        # Distinct values per config dimension, for the TPE's Laplace smoothing.
        dim_vals: Dict = defaultdict(set)
        for sig in sigs:
            for d, v in sig:
                dim_vals[d].add(v)

        # Seed phase: one BASIN ANCHOR per (COMPUTE_MODE, SWAP_AB) group, the most recent
        # cached key's best (warm start), then seeded-random fill. The anchors guarantee every
        # categorical basin gets at least one real measurement — without them the TPE's
        # per-dimension model can write off a whole axis it never saw succeed (two dsv4 tunes
        # shipped 25-60% slow winners because their random seeds only sampled a basin's dead
        # configs), and coordinate descent can't recover a winner two coupled flips away.
        n_startup = min(self.n_trials, max(2, self.n_startup_trials))
        anchors = self._basin_anchor_indices(configs) if self.basin_probes else []
        order = list(range(len(configs)))
        random.Random(0).shuffle(order)
        warm_idx = self._warm_start_index(configs, key)
        head = anchors + ([warm_idx] if warm_idx is not None else [])
        order = list(dict.fromkeys(head + order))
        for idx in order[: max(n_startup, len(head))]:
            bench_idx(idx)

        # TPE: split measured configs into good (top-gamma) / bad, build per-dimension value
        # densities for each, and bench the unmeasured config maximizing log l(x) - log g(x)
        # (Expected-Improvement proxy), updating the model after each measurement.
        # inf (failed-to-compile) configs are EXCLUDED from the densities: a compile failure is
        # evidence about that one joint shape (usually shared memory), not about its dimension
        # values — counting them as "bad" buried SWAP_AB under a wall of BN=256 smem failures
        # and made the tuner ship a 53µs winner while the 41µs swap config sat unbenched.
        # They don't consume the trial budget either (n_trials = MEASURED configs; a failure
        # stays in ``timings`` only as a skip-list entry) — the compile it burned is the one
        # cost that can't be refunded here, which is what the smem/compile-guard pruners avoid.
        warned_failures = False
        while sum(1 for t in timings.values() if t != float("inf")) < self.n_trials:
            # Failures don't consume the trial budget (above), which is right for a handful of
            # smem/regs rejects but unbounded if a launch is broadly broken: the loop keeps
            # picking, each pick costs an O(configs) TPE rescan, and the tune degenerates into a
            # silent multi-hour spin instead of a diagnosable error. Cap the failures at the same
            # budget as the measurements and fail loudly.
            if not warned_failures and sum(1 for t in timings.values() if t == float("inf")) >= self.max_failures:
                # Loud, once, and non-fatal. Aborting here would break tunes that DO find a winner
                # after many rejects (mxfp4 W4A4 at a non-128 N burns >100), trading a silent
                # inefficiency for a hard failure. Warning keeps the waste visible — this is how
                # ~100 dead compiles per mx tune (an IndexError in load_act_mx's inline-quant arm)
                # were found at all — without gating the kernel on a diagnostic.
                warned_failures = True
                self._report_bench_failures()
                logger.warning(
                    "[autotune] %s: %d config(s) scored inf before the trial budget was met "
                    "(%d of them UNEXPECTED failures — the rest are deliberate guard rejections: "
                    "OutOfResources and tl.static_assert fences, which stock inf's internally). "
                    "The unexpected ones are dead compile time every tune, and a pruner gap "
                    "worth closing.",
                    self.fn_name,
                    sum(1 for t in timings.values() if t == float("inf")),
                    len(self._failures),
                )
            ranked = sorted((i for i, t in timings.items() if t != float("inf")), key=timings.get)
            if not ranked:  # nothing compiled yet — keep seeding in shuffled order
                nxt = next((i for i in order if i not in timings), None)
                if nxt is None:
                    break
                bench_idx(nxt)
                continue
            n_good = max(1, round(self.gamma * len(ranked)))
            good_c: Dict = defaultdict(lambda: defaultdict(int))
            bad_c: Dict = defaultdict(lambda: defaultdict(int))
            for j, i in enumerate(ranked):
                tgt = good_c if j < n_good else bad_c
                for d, v in sigs[i]:
                    tgt[d][v] += 1
            n_bad = len(ranked) - n_good
            best_i, best_score = None, -math.inf
            for i in range(len(configs)):
                if i in timings:
                    continue
                score = 0.0
                for d, v in sigs[i]:
                    V = len(dim_vals[d])
                    lp = (good_c[d][v] + 1.0) / (n_good + V)  # P(v | good), Laplace-smoothed
                    gp = (bad_c[d][v] + 1.0) / (n_bad + V)  # P(v | bad)
                    score += math.log(lp) - math.log(gp)
                if score > best_score:
                    best_score, best_i = score, i
            if best_i is None:
                break
            bench_idx(best_i)

        # Coordinate descent from the best config (of ``within``, the whole grid by default) until no neighbor
        # improves. Where the pruners dropped a one-axis neighbor, the step lands on the nearest admitted config with
        # the new value (fewest other axes changed, then nearest stage count): e.g. BK512 admits fewer stages than
        # BK128, so a strict one-axis step stalled one move from a BK512 s3 winner (Qwen2.5 AWQ qkv M=64, 11.1
        # vs 9.9 us).
        stage_dim = next((d for d, _ in sigs[0] if d == ("num_stages",)), None) if sigs else None

        def refine(within=None):
            for _ in range(self.max_refine_iters):
                best_idx = min((i for i in timings if within is None or i in within), key=timings.get)
                best_sig = sigs[best_idx]
                best_ms = timings[best_idx]
                best_stages = dict(best_sig).get(stage_dim)
                steps, nearest = set(), {}
                for i, s in enumerate(sigs):
                    if within is not None and i not in within:
                        continue
                    changed = [(d, b) for (d, a), (_, b) in zip(best_sig, s) if a != b]
                    if len(changed) == 1:
                        steps.add(i)
                    elif len(changed) <= 3:
                        rank = (len(changed), 0 if stage_dim is None else abs(dict(s)[stage_dim] - best_stages))
                        for step in changed:
                            if step[0] != stage_dim and (step not in nearest or rank < nearest[step][0]):
                                nearest[step] = (rank, i)
                exact = {next((d, b) for (d, a), (_, b) in zip(best_sig, sigs[i]) if a != b) for i in steps}
                steps |= {i for step, (_, i) in nearest.items() if step not in exact}
                improved = False
                for i in sorted(steps):
                    if i not in timings and bench_idx(i) < best_ms:
                        improved = True
                if not improved:
                    break

        refine()
        # Pair step: descent stops where the winner is two coupled flips away and each flip alone is slower (Qwen3
        # INT4 gate|up T=64 crowned BN=256 / 8 warps at 83 us over BN=128 / 4 warps at 67 us). Bench the two-axis
        # neighbors whose new values both won somewhere, best first, then descend again from any winner.
        if self.max_pair_trials:
            best_by_value: Dict = defaultdict(lambda: float("inf"))
            for i, t in timings.items():
                for dv in sigs[i]:
                    best_by_value[dv] = min(best_by_value[dv], t)
            best_idx = min(timings, key=timings.get)
            best_sig, best_ms = sigs[best_idx], timings[best_idx]
            pairs = []
            for i, s in enumerate(sigs):
                if i in timings:
                    continue
                changed = [b for a, b in zip(best_sig, s) if a != b]
                if len(changed) == 2:
                    pairs.append((max(best_by_value[dv] for dv in changed), i))
            pairs.sort()
            improved = False
            for _, i in pairs[: self.max_pair_trials]:
                if bench_idx(i) < best_ms:
                    improved = True
            if improved:
                refine()

        # Branch refinement: descend inside every other declared path branch from its own best, since the search
        # judges a branch by its few configs (Qwen2.5 AWQ qkv M=64: a 2.7 ms swapped anchor got SWAP_AB written off
        # for a 12.0 us tile while a swapped 9.85 us tile sat one step from the branch's best).
        if self.path_anchor_axes and self.max_refine_iters:
            branch_of = [tuple(c.all_kwargs().get(k) for k in self.path_anchor_axes) for c in configs]
            winner = branch_of[min(timings, key=timings.get)]
            for branch in sorted({branch_of[i] for i, t in timings.items() if t != float("inf")} - {winner}, key=str):
                refine({i for i, b in enumerate(branch_of) if b == branch})

        # Crown RUNOFF: the search's single-shot timings carry enough noise to flip crowns
        # between same-code tune rolls (gpt-oss prefill grouped rolled 1727-2150us on identical
        # grids; the tuner's one RNG site is seeded, so noise is the only roll source). Re-time
        # the top candidates back-to-back — same warmed process, adjacent in time, so they see
        # the same clocks — and crown the winner of THAT comparison. Costs ~3 extra benches.
        finite = sorted((t, i) for i, t in timings.items() if t != float("inf"))
        finalists = list(timings)
        if self.runoff and len(finite) > 1:
            finalists = [i for _, i in finite[:3]]
            for i in finalists:
                timings.pop(i, None)
                bench_idx(i)  # memoizing closure: re-benches and re-records the popped entry

        self.configs_timings = {configs[i]: t for i, t in timings.items()}
        # Other candidates still carry search-time samples, not comparable runoff measurements.
        best = min(finalists, key=timings.get)
        if timings[best] == float("inf"):
            # crowning an arbitrary broken config would persist it as `best` on disk and
            # every later healthy process would replay it without re-tuning — the exact
            # sticky-contaminated-context scenario inf-forgiveness exists to survive
            self._report_bench_failures()
            raise RuntimeError(
                f"[bayesian-autotune] {self.fn_name}: every final candidate failed "
                "— nothing correct to crown or persist; the context may "
                "be trap-contaminated (retry in a fresh process) or the grid is broken "
                "for this launch (see the failure report above)."
            )
        return configs[best]

    def _log_result(self, key, config: Config, ms: float):
        """Append one ``(key, config, ms)`` record as JSONL for offline analysis —
        e.g. pruning configs that are consistently far off the per-key best. ``inf`` ms
        marks a config that failed to compile/run (out of resources, etc.)."""
        if not self.log_path:
            return
        try:
            rec = {
                "timestamp": time.time(),
                "fn_name": getattr(self.fn, "__name__", str(self.fn)),
                "key": list(key),
                "kwargs": config.kwargs,
                "num_warps": config.num_warps,
                "num_stages": config.num_stages,
                "ms": ms,
            }
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except Exception:
            pass

    def _basin_anchor_indices(self, configs: List[Config]) -> List[int]:
        """Interior representatives of categorical basins, plus a wide output tile
        per declared compute path. All anchors come from the pruned grid."""
        # Basin axes are DERIVED, not declared: a config kwarg with string or boolean
        # values is a branch axis (different code path — compute mode, operand swap,
        # warp specialization), which partitions the grid into disjoint performance
        # basins. Numeric kwargs (tiles/warps/stages) are ordinal — the TPE's densities
        # and coordinate descent handle those.
        basin_axes = sorted({k for c in configs for k, v in c.kwargs.items() if isinstance(v, (bool, str))})
        if not basin_axes:
            return []

        # A basin = the compute-path axes (constexprs selecting different compiled code).
        groups: Dict = {}
        for i, c in enumerate(configs):
            basin = tuple(c.kwargs.get(k) for k in basin_axes)
            groups.setdefault(basin, []).append(i)

        if len(groups) <= 1:
            return []

        anchors = []
        coarse_seen = set()
        coarse_axes = [k for k in self.path_anchor_axes if k in basin_axes]
        for basin, idxs in groups.items():
            # Choose the middle of every ordinal axis together. Lexicographic sorting
            # ignores M and can put the "median" at extreme K/warps/stages. Each axis is
            # scored by its value's rank normalized to [0, 1], so axes with many values
            # do not outweigh axes with few; the anchor is the config closest to 0.5 on
            # all of them (smallest squared distance), i.e. the basin's interior.
            values = [configs[i].all_kwargs() for i in idxs]
            # only the axes every config of the basin carries: a grid concatenated from several
            # generators can leave an axis (e.g. K_SLICES) off the configs of the others
            shared = set(values[0]).intersection(*values[1:])
            axes = {
                k: sorted({v[k] for v in values})
                for k, value in values[0].items()
                if k in shared and isinstance(value, (int, float)) and not isinstance(value, bool)
            }

            def distance(i):
                args = configs[i].all_kwargs()
                return sum(
                    (options.index(args[k]) / max(1, len(options) - 1) - 0.5) ** 2 for k, options in axes.items()
                )

            anchors.append(min(idxs, key=distance))
            if not self.path_anchor_axes:
                continue
            coarse = tuple(basin[basin_axes.index(k)] for k in coarse_axes)
            if coarse not in coarse_seen:
                coarse_seen.add(coarse)
                # The existing wide-tile anchor protects coupled output-tile ridges,
                # with interior contraction/warps/stages rather than their largest corner.

                def wide_order(i):
                    # largest output tile first; interior on the other axes breaks ties
                    kwargs = configs[i].kwargs
                    return -kwargs.get("BLOCK_SIZE_M", 1) * kwargs.get("BLOCK_SIZE_N", 1), distance(i)

                wide = min(idxs, key=wide_order)
                if wide != anchors[-1]:
                    anchors.append(wide)
        return anchors

    def _warm_start_index(self, configs: List[Config], key=None):
        """Return the index in ``configs`` matching the best config of the cached key closest to
        ``key`` — the most equal positions, the most recent on a tie — or ``None`` if no prior tune
        or no match in the current pruned list. A variant of a tuned call (the same GEMM without its
        gather, say) then starts from that call's winner rather than whatever was tuned last."""
        if not self.cache:
            return None
        cached = list(self.cache.items())  # insertion order: last entry = most recent tune

        def closeness(i):
            return (sum(a == b for a, b in zip(cached[i][0], key or ())), i)

        prev_kwargs = cached[max(range(len(cached)), key=closeness)][1].all_kwargs()
        for i, c in enumerate(configs):
            if c.all_kwargs() == prev_kwargs:
                return i
        return None
