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

"""Bayesian-optimization autotuner: times ``n_trials`` configs of the grid, picked by a Tree-structured Parzen
Estimator (TPE) over the config dimensions, instead of all of them. Grids no larger than ``n_trials`` defer to
Triton's exhaustive tuner.

This module is the Triton-facing part (launch, pruning and forced configs, precompile, timing, disk cache); the
search is ``search.ConfigSearch``, failure handling ``failures.CompileFailures``.
"""

from __future__ import annotations

import copy
import json
import logging
import time
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

import torch
from triton.runtime._async_compile import AsyncCompileMode
from triton.runtime.autotuner import (
    Autotuner,
    Config,
    JITFunction,
    driver,
    get_cache_invalidating_env_vars,
    knobs,
    triton_key,
)
from triton.runtime.errors import OutOfResources
from triton.tools.tensor_descriptor import TensorDescriptor

from ..compat import is_triton_greater_or_equal
from .allocation import SharedMemoryExceeded
from .cache import TUNER_SOURCE_HASH, tune_once, tuner_cache
from .config import load_autotune_config
from .failures import CompileFailures
from .search import ConfigSearch
from .timing import do_bench

if is_triton_greater_or_equal("3.9"):  # the Gluon kernels' host descriptors (their pre-hooks rebind boxes too)
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as GluonTensorDescriptor

    HOST_TMA_DESCRIPTORS = (TensorDescriptor, GluonTensorDescriptor)
else:
    HOST_TMA_DESCRIPTORS = (TensorDescriptor,)

logger = logging.getLogger(__name__)

# per-kernel host launch counts (``call_count_path``), written at exit: tells CUDA-graph replay (host code runs only
# at capture) from per-token host launches
_CALL_COUNTS = None
if load_autotune_config().get("call_count_path"):
    import atexit

    _CALL_COUNTS = {}

    def _dump_call_counts(path=load_autotune_config()["call_count_path"]):
        with open(path, "w") as f:
            json.dump(_CALL_COUNTS, f, indent=1, sort_keys=True)

    atexit.register(_dump_call_counts)


class BayesianAutotuner(ConfigSearch, CompileFailures, Autotuner):
    """Drop-in replacement for Triton's ``Autotuner`` timing ~``n_trials`` configs per key (``search``)."""

    def __init__(
        self,
        *args,
        n_trials: int = 80,
        max_failures: int | None = None,
        n_startup_trials: int = 12,
        gamma: float = 0.25,
        runoff: bool = True,
        basin_probes: bool = True,
        max_refine_iters: int = 5,
        max_pair_trials: int = 24,
        log_path: str | None = None,
        path_anchor_axes: tuple[str, ...] = (),
        coupled_axes: tuple[tuple[str, ...], ...] = (),
        finite_check_args: tuple[str, ...] = (),
        cold_banks=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.fn_name = getattr(self.fn, "__name__", str(self.fn))
        overrides = load_autotune_config()
        force = overrides["force"]
        self.force = {**{k: v for k, v in force.items() if not isinstance(v, dict)}, **force.get(self.fn_name, {})}
        self.cold_banks = cold_banks
        self._tmp_cold_banks = None  # (banks, complete), built and freed per tune
        # options: the FINEGRAINED_AUTOTUNE_CONFIG override, else the decorator's argument
        self.n_trials = overrides.get("n_trials", n_trials)
        # failures before the search warns of a pruner gap (an explicit argument wins); ``strict`` aborts on the first
        if max_failures is None:
            max_failures = 0 if overrides.get("strict") else self.n_trials
        self.max_failures = int(max_failures)
        self.n_startup_trials = n_startup_trials
        # top fraction of measured configs the TPE treats as "good"
        self.gamma = gamma
        self.runoff = overrides.get("runoff", runoff)
        self.basin_probes = overrides.get("basin_probes", basin_probes)
        self.max_refine_iters = overrides.get("max_refine_iters", max_refine_iters)
        # the pair step's cap: 24 keeps it under a third of the default 80-trial search
        self.max_pair_trials = overrides.get("max_pair_trials", max_pair_trials)
        # branch axes that move the tile optimum: each value combination gets a wide-tile anchor
        self.path_anchor_axes = tuple(path_anchor_axes)
        # Joint choices share one TPE density and one coordinate-refinement step.
        self.coupled_axes = tuple(tuple(group) for group in coupled_axes)
        coupled_names = [name for group in self.coupled_axes for name in group]
        if any(len(group) < 2 for group in self.coupled_axes) or len(set(coupled_names)) != len(coupled_names):
            raise ValueError("coupled_axes must contain disjoint groups of at least two configuration fields")
        self._coupled_names = frozenset(coupled_names)
        # checked against the whole grid: a pruned list may lack a field only some config families carry
        unknown = sorted(self._coupled_names - set().union(*(c.all_kwargs() for c in self.configs)))
        if unknown:
            raise ValueError(f"Unknown coupled_axes configuration field: {unknown[0]}")
        # output args checked for NaN/inf after each timed config: one writing them scores inf
        self.finite_check_args = tuple(finite_check_args)
        self.log_path = log_path or overrides.get("log_path")
        self.key_log_path = overrides.get("key_log_path")
        self.tracebacks = overrides["tracebacks"]
        self.compile_workers = overrides["compile_workers"]
        self._precompile_pending = None
        # key extraction without dict builds: a cache hit is on eager decode's host-bound path
        self._arg_position = {name: i for i, name in enumerate(self.arg_names)}
        self._arg_name_set = frozenset(self.arg_names)
        self._dtype_tag_cache: Dict[tuple, str] = {}
        self._dtype_str_cache: Dict[torch.dtype, str] = {}
        self._shared_rejections = 0

    def prune_configs(self, kwargs):
        pruned = super().prune_configs(kwargs)
        if self.force:
            pruned = self._forced(pruned)
        if self.compile_workers > 1 and len(pruned) <= self.n_trials:
            # deferred to the first bench, so a disk-cached crown compiles nothing
            self._precompile_pending = (pruned, self.launch_snapshot({**self.nargs, **kwargs}))
        return pruned

    def _forced(self, configs: List[Config]) -> List[Config]:
        """The pruned configs that carry every ``force`` value (FINEGRAINED_AUTOTUNE_CONFIG) on an axis this kernel
        has: a new axis can be tuned in isolation (e.g. only two-CTA pairs) without editing the grids. Filtering
        after the pruners keeps their fences; the disk-cache key hashes the surviving configs, so a forced crown
        never answers an unforced tune."""
        axes = {k: v for k, v in self.force.items() if any(k in c.all_kwargs() for c in configs)}
        kept = [c for c in configs if all(c.all_kwargs().get(k) == v for k, v in axes.items())]
        if not kept:
            raise RuntimeError(f"[autotune] {self.fn_name}: no pruned config matches force={axes}")
        return kept

    @staticmethod
    def launch_snapshot(nargs: dict) -> dict:
        """``nargs`` with private copies of its host-TMA descriptors: a config's ``pre_hook``
        rebinds a box in place, and a pointer config leaves the (unused) box as found, yet the box
        is part of the compile key, so each precompiled config must start from the launch's own."""
        return {k: copy.copy(v) if isinstance(v, HOST_TMA_DESCRIPTORS) else v for k, v in nargs.items()}

    def precompile(self, configs: List[Config], nargs: dict, workers: int | None = None):
        """Compile ``configs`` for the launch ``nargs`` on a thread pool (Triton's ``AsyncCompileMode``) so the
        serial timing loop hits the compile cache (B200: 96 cold grouped configs, 25.9 s serial, 11.5 s on 16 threads).

        - Each config's ``pre_hook`` runs first, as at launch: descriptor boxes are part of the specialization.
        - Configs compile in waves of rising ``num_stages``; a rung that overflows shared or tensor memory at load
          is memoized as a failure. Shared memory never shrinks with more stages, so a shared-memory overflow also
          memoizes every rung above it, uncompiled.
        - Other failures are left for the bench to record."""
        workers = workers or self.compile_workers
        if workers <= 1 or len(configs) <= 1:
            return
        nargs = {k: v for k, v in nargs.items() if k not in ("grid", "warmup")}
        memo = self._failed_compile_memo()
        ladders = defaultdict(list)
        for config in configs:
            rung = {k: v for k, v in config.all_kwargs().items() if k != "num_stages"}
            ladders[str(sorted(rung.items()))].append(config)
        ladders = [sorted(ladder, key=lambda c: c.num_stages) for ladder in ladders.values()]
        overflowed = False
        for rung in range(max(map(len, ladders))):
            wave = [ladder for ladder in ladders if len(ladder) > rung]
            with AsyncCompileMode(ThreadPoolExecutor(workers), ignore_errors=True):
                for ladder in wave:
                    self._warmup(ladder[rung], nargs, memo)
            for ladder in wave:
                kernel = self._warmup(ladder[rung], nargs, memo)  # compiled above: an in-memory hit
                try:
                    if kernel is not None:
                        kernel._init_handles()  # Triton's shared/tensor memory check at load
                except OutOfResources as e:
                    # the memo skips this rung from here on; a shared-memory overflow also ends the ladder
                    stop = len(ladder) if e.name == "shared memory" else rung + 1
                    err = f"OutOfResources: {e} (num_stages={ladder[rung].num_stages})"
                    for config in ladder[rung:stop]:
                        memo[self._compile_signature(config, nargs)] = err
                    if e.name == "shared memory":
                        del ladder[rung:]
                    overflowed = True
                except Exception:  # the bench records it
                    pass
        if overflowed:
            self._persist_failed_compile_memo()

    def _warmup(self, config, nargs, memo):
        """Compile (or look up) ``config`` for ``nargs``; None for a memoized or failing compile."""
        if self._compile_signature(config, nargs) in memo:
            return None  # a known failure the bench skips too
        full = {**self.launch_snapshot(nargs), **config.all_kwargs()}
        try:
            if config.pre_hook:
                config.pre_hook(full)
            return self.fn.run(**full, grid=(1,), warmup=True)
        except Exception:  # the bench records it
            return None

    def _owns_timing(self) -> bool:
        """Whether this tuner may time on rotated cold weights: on CUDA, with no user ``do_bench`` or
        hooks (those keep Triton's stock timing)."""
        return (
            self._do_bench is None
            and not self.user_defined_pre_hook
            and not self.user_defined_post_hook
            and driver.active.get_current_target().backend == "cuda"
        )

    def _dtype_str(self, dtype) -> str:
        s = self._dtype_str_cache.get(dtype)
        if s is None:
            s = self._dtype_str_cache[dtype] = str(dtype)
        return s

    def _bench(self, *args, config, **meta):
        """Time one config, scoring any failure inf instead of raising: a failure is data for the search.

        - Triton scores only OutOfResources, compile-time asserts and PTXAS errors inf; anything else (e.g. a
          ``warp_specialize`` RuntimeError at some shapes) would kill the tune. Every failure is reported.
        - Compile-stage failures are memoized on disk per kernel source (``failures``), so a later tune of any shape
          skips the compile; run-time errors are never stored."""
        if self._precompile_pending is not None:
            pending, self._precompile_pending = self._precompile_pending, None
            self.precompile(*pending)
        sig = self._compile_signature(config, meta)
        memo = self._failed_compile_memo()
        if sig is not None and sig in memo:
            self._failures.append((config, memo[sig] + "  [memoized]"))
            return [float("inf")] * 3
        try:
            if self.cold_banks is not None and self._owns_timing():
                timing = self._bench_rotating(*args, config=config, **meta)
            else:
                timing = super()._bench(*args, config=config, **meta)
            bad = self._nonfinite_output(meta)
            if bad is not None:
                self._failures.append((config, f"non-finite output in {bad} (numerics veto)"))
                return [float("inf")] * 3
            return timing
        except SharedMemoryExceeded:
            self._shared_rejections += 1
            return [float("inf")] * 3
        except Exception as e:
            # Triton nests a CompilationError per @jit frame, each with only its location: the reason is at the
            # bottom of the chain
            msg = str(e)[:250]
            root, seen = e, 0
            while (root.__cause__ or root.__context__) is not None and seen < 12:
                root = root.__cause__ or root.__context__
                seen += 1
            if root is not e:
                msg += f" || root: {type(root).__name__}: {str(root)[-300:]}"
            err = f"{type(e).__name__}: {msg}"
            if self.tracebacks:
                logger.warning(
                    "[autotune] %s failed on %s:\n%s",
                    self.fn_name,
                    config,
                    "".join(traceback.format_exception(type(e), e, e.__traceback__)),
                )
            self._failures.append((config, err))
            if sig is not None and any(m in err for m in self._COMPILE_FAILURE_MARKS):
                memo[sig] = err
                self._persist_failed_compile_memo()
            return [float("inf")] * 3

    def _bench_rotating(self, *args, config, **meta):
        """Cold timing: one CUDA graph replays the launch over every argument set of ``cold_banks`` (built once per
        tune), together larger than L2; the time is per call. Short of memory the timing is partly warm and the
        result is not stored."""
        if self._tmp_cold_banks is None:
            self._tmp_cold_banks = self.cold_banks({**dict(zip(self.arg_names, args)), **meta})
            if not self._tmp_cold_banks[1]:
                logger.warning(
                    "[autotune] %s: only %d weight bank(s) fit in memory; timing is partly warm "
                    "and this crown is not cached",
                    self.fn_name,
                    len(self._tmp_cold_banks[0]),
                )

        config_args = config.all_kwargs()
        conflicts = meta.keys() & config.kwargs.keys()
        if conflicts:
            raise ValueError(f"Conflicting meta-parameters: {', '.join(conflicts)}")
        calls = [{**bank, **config_args} for bank in self._tmp_cold_banks[0]]

        def run():
            for arguments in calls:
                if config.pre_hook is not None:
                    config.pre_hook(arguments)
                self.pre_hook(arguments)
                self.fn.run(**arguments)
                self.post_hook(arguments, exception=None)

        timing = do_bench(run, quantiles=(0.5, 0.2, 0.8), cudagraph=True, rep=5)
        return [value / len(calls) for value in timing]

    def run(self, *args, **kwargs):
        # FP fusion on, also for kernels launched directly (see ``compat._FusedLaunch``)
        kwargs.setdefault("enable_fp_fusion", True)
        if _CALL_COUNTS is not None:
            _CALL_COUNTS[self.fn_name] = _CALL_COUNTS.get(self.fn_name, 0) + 1
        self._failures = []
        self._shared_rejections = 0
        # Small grid: Triton's exhaustive tuner, which also fills the cache, so the key is in its format (untagged
        # dtypes). A tuned config without pre_hook launches directly, skipping its per-call dict builds.
        if len(self.configs) <= 1 or self.n_trials >= len(self.configs):
            config = self.configs[0] if len(self.configs) == 1 else None
            if config is None and self.cache:
                n_positional = len(args)
                key = []
                for k in self.keys:
                    i = self._arg_position.get(k)
                    if i is not None and i < n_positional:
                        key.append(args[i])
                    elif k in kwargs and k in self._arg_name_set:
                        key.append(kwargs[k])
                for i in range(n_positional):
                    dtype = getattr(args[i], "dtype", None)
                    if dtype is not None:
                        key.append(self._dtype_str(dtype))
                for k, v in kwargs.items():
                    if k in self._arg_name_set and self._arg_position[k] >= n_positional:
                        dtype = getattr(v, "dtype", None)
                        if dtype is not None:
                            key.append(self._dtype_str(dtype))
                config = self.cache.get(tuple(key))
            if config is not None and config.pre_hook is None:
                self.best_config = config
                config_kwargs = getattr(config, "_all_kwargs_memo", None)
                if config_kwargs is None:
                    config_kwargs = config._all_kwargs_memo = config.all_kwargs()
                return self.fn.run(*args, **kwargs, **config_kwargs)
            try:
                ret = super().run(*args, **kwargs)
            finally:
                self._tmp_cold_banks = self._precompile_pending = None
            self._report_bench_failures()
            return ret

        # positional args by precomputed index, then kwargs: the order a dict merge gives, without building one
        arg_names = self.arg_names
        n_positional = len(args)
        tags = self._dtype_tag_cache
        key = []
        for k in self.keys:
            i = self._arg_position.get(k)
            if i is not None and i < n_positional:
                key.append(args[i])
            elif k in kwargs and k in self._arg_name_set:
                key.append(kwargs[k])
        # dtypes tagged by arg name, absent tensors included: untagged, a gather-only and a scatter-only launch would
        # share an entry, though the pruners admit different configs for them
        for i in range(n_positional):
            v = args[i]
            dtype = getattr(v, "dtype", None) if v is not None else None
            if v is not None and dtype is None:
                continue
            tag_key = (arg_names[i], dtype)
            tag = tags.get(tag_key)
            if tag is None:
                tag = tags[tag_key] = f"{tag_key[0]}:{dtype}"
            key.append(tag)
        for k, v in kwargs.items():
            if k not in self._arg_name_set or self._arg_position[k] < n_positional:
                continue
            dtype = getattr(v, "dtype", None) if v is not None else None
            if v is not None and dtype is None:
                continue
            tag_key = (k, dtype)
            tag = tags.get(tag_key)
            if tag is None:
                tag = tags[tag_key] = f"{tag_key[0]}:{dtype}"
            key.append(tag)
        key = tuple(key)

        first_launch = key not in self.cache
        if first_launch:
            self.nargs = dict(zip(self.arg_names, args))
            pruned = self.prune_configs(kwargs)

            def benchmark():
                t0 = time.time()
                self.cache[key] = self._bayesian_search(pruned, args, kwargs, key)
                self._report_bench_failures()
                self.bench_time = time.time() - t0
                if knobs.autotuning.print:
                    fn_name = getattr(self.fn, "__name__", str(self.fn))
                    print(
                        f"[bayesian-autotune] {fn_name} tuned "
                        f"{len(self.configs_timings)} configs in {self.bench_time:.1f}s — "
                        f"key={key}, best={self.cache[key].all_kwargs()}"
                    )
                full_nargs = {**self.nargs, **kwargs, **self.cache[key].all_kwargs()}
                self.pre_hook(full_nargs, reset_only=True)

            try:
                if self.cache_results:
                    self.check_disk_cache(key, pruned, benchmark)
                else:
                    benchmark()
            finally:
                self._tmp_cold_banks = self._precompile_pending = None

        config = self.cache[key]
        self.best_config = config
        config_kwargs = getattr(config, "_all_kwargs_memo", None)
        if config_kwargs is None:
            config_kwargs = config._all_kwargs_memo = config.all_kwargs()
        if config.pre_hook is not None:
            if not first_launch:  # tuned path already built nargs for prune_configs
                self.nargs = dict(zip(self.arg_names, args))
            config.pre_hook({**self.nargs, **kwargs, **config_kwargs})
        ret = self.fn.run(*args, **kwargs, **config_kwargs)
        if first_launch and self.finite_check_args:
            # the first launch of a tuned config has returned non-finite output where every later one was correct
            # (large multi-GPU models, cause open): relaunch once, loudly. Uninitialized padding rows can trigger it,
            # costing one extra launch per key.
            bad = self._nonfinite_output(kwargs)
            if bad is not None:
                logger.warning(
                    "[autotune] %s: non-finite %s on the FIRST launch of key=%s — relaunching once",
                    self.fn_name,
                    bad,
                    key,
                )
                ret = self.fn.run(*args, **kwargs, **config.all_kwargs())
        self.nargs = None
        return ret

    def check_disk_cache(self, tuning_key, configs, bench_fn):
        """Store the tuned config on disk (``cache.tuner_cache``) so a later process skips the search.

        - Keyed like Triton's autotune cache (Triton version, backend, kernel and tuner source, env, key, grid) plus
          the search options.
        - Unlike Triton's, it works with ``pre_hook`` configs: it stores ``all_kwargs()`` and matches it back to the
          live ``Config`` on a hit."""
        if not tuning_key:
            bench_fn()
            return False

        from triton.compiler.compiler import make_backend

        fn = self.fn
        while not isinstance(fn, JITFunction):
            fn = fn.fn
        env_vars = get_cache_invalidating_env_vars()
        cache = tuner_cache(
            triton_key(),
            make_backend(driver.active.get_current_target()).hash(),
            fn.cache_key,
            TUNER_SOURCE_HASH,
            str(sorted(env_vars.items())),
            # key names (``tuning_key`` holds values only) and the search options
            str(self.keys),
            f"n_trials={self.n_trials},n_startup_trials={self.n_startup_trials},gamma={self.gamma},"
            f"runoff={self.runoff},basin_probes={self.basin_probes},max_refine_iters={self.max_refine_iters},"
            f"max_pair_trials={self.max_pair_trials},"
            f"coupled_axes={self.coupled_axes},cold_banks={self.cold_banks is not None}",
            str(tuning_key),
            *(str(c) for c in configs),  # str(Config) is pre_hook-free and process-stable
        )
        file_name = f"{fn.__name__[:150]}.bayes_autotune.json"
        if self.key_log_path:
            with open(self.key_log_path, "a") as f:
                record = {
                    "fn": fn.__name__,
                    "hit": cache.get_file(file_name) is not None,
                    "tuning_key": str(tuning_key),
                    "keys": str(self.keys),
                    "n_configs": len(configs),
                    "env": str(sorted(env_vars.items())),
                    "fn_cache_key": fn.cache_key[:16],
                    "cache_dir": cache.cache_dir,
                }
                f.write(json.dumps(record) + "\n")

        # signature -> live Config (carries the pre_hook); used to re-match the cached winner
        by_sig = {tuple(sorted(c.all_kwargs().items())): c for c in configs}

        def load_crown():
            path = cache.get_file(file_name)
            if not path:
                return None
            try:
                with open(path) as f:
                    data = json.load(f)
                best = by_sig.get(tuple(sorted(data["best"].items())))
                if best is None:
                    return None
                self.cache[tuning_key] = best
                self.configs_timings = {
                    by_sig[s]: t for kw, t in data["timings"] for s in (tuple(sorted(kw.items())),) if s in by_sig
                }
                return True
            except Exception:
                return None  # corrupt/stale cache file → re-tune

        def tune():
            bench_fn()
            if self._tmp_cold_banks is not None and not self._tmp_cold_banks[1]:
                return False, None  # partly warm timing: not stored
            best = self.cache[tuning_key].all_kwargs()
            return False, {"best": best, "timings": [(c.all_kwargs(), t) for c, t in self.configs_timings.items()]}

        # One rank tunes a key and the others load its crown (``tune_once``): concurrent TP/EP ranks would each crown
        # their own near-tie winner, round differently, and greedy decoding turns that into different tokens
        # (measured: an 8-rank MXFP8 run where 3 ranks emitted a different token).
        return tune_once(cache, file_name, load_crown, tune)


def bayesian_autotune(
    configs,
    key,
    *,
    n_trials: int = 80,
    max_failures: int | None = None,
    n_startup_trials: int = 12,
    gamma: float = 0.25,
    runoff: bool = True,
    basin_probes: bool = True,
    max_refine_iters: int = 5,
    max_pair_trials: int = 24,
    log_path: str | None = None,
    path_anchor_axes: tuple[str, ...] = (),
    coupled_axes: tuple[tuple[str, ...], ...] = (),
    finite_check_args: tuple[str, ...] = (),
    cold_banks=None,
    cache_results: bool = True,
    reset_to_zero=None,
    restore_value=None,
    **kwargs,
):
    """Decorator mirroring ``@triton.autotune``. Extra arguments (``*``: FINEGRAINED_AUTOTUNE_CONFIG overrides it):

    - ``n_trials``*: configs measured per key (failed ones do not count);
    - ``n_startup_trials``: random seed configs before the TPE;
    - ``gamma``: top fraction of measured configs the TPE treats as good;
    - ``runoff``*: re-time the top candidates before choosing the winner;
    - ``basin_probes``*: measure one anchor per basin before the TPE;
    - ``max_refine_iters``*: coordinate-descent iterations after the TPE (0 disables);
    - ``max_pair_trials``*: two-axis neighbors of the winner measured after the descent (0 disables);
    - ``path_anchor_axes``: branch axes that move the tile optimum, each value combination getting a wide-tile anchor;
    - ``coupled_axes``: groups of config fields the TPE and the descent treat as one choice;
    - ``finite_check_args``: output args whose NaN/inf disqualifies a config;
    - ``cold_banks``: ``nargs -> ([launch args, ...], complete)``, argument sets read cold in one CUDA graph per
      config (``timing.gemm_cold_banks``); an incomplete rotation is timed but not stored;
    - ``max_failures``: failures before the search warns of a pruner gap (default ``n_trials``, 0 under ``strict``);
    - ``log_path``*: JSONL of every timed config;
    - ``cache_results``: store the tuned config on disk (``check_disk_cache``)."""

    def decorator(fn):
        return BayesianAutotuner(
            fn,
            fn.arg_names,
            configs,
            key,
            reset_to_zero,
            restore_value,
            n_trials=n_trials,
            max_failures=max_failures,
            n_startup_trials=n_startup_trials,
            gamma=gamma,
            runoff=runoff,
            basin_probes=basin_probes,
            max_refine_iters=max_refine_iters,
            max_pair_trials=max_pair_trials,
            log_path=log_path,
            path_anchor_axes=path_anchor_axes,
            coupled_axes=coupled_axes,
            finite_check_args=finite_check_args,
            cold_banks=cold_banks,
            cache_results=cache_results,
            **kwargs,
        )

    return decorator
