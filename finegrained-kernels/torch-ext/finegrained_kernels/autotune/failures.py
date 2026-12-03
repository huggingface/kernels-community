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

"""Failed configs of ``BayesianAutotuner``: a failure is data for the search, never silent.

- ``_compile_signature`` / ``_failed_compile_memo``: compile-stage failures memoized on disk per kernel source, so a
  later tune of any shape skips the doomed compile;
- ``_nonfinite_output``: the numerics veto on declared output args;
- ``_report_bench_failures``: every distinct failure of a tune, logged once with a count.
"""

import hashlib
import json
import logging
from collections import defaultdict

import torch
from triton.runtime.autotuner import JITFunction, driver, get_cache_invalidating_env_vars, triton_key

from .cache import tuner_cache

logger = logging.getLogger(__name__)


class CompileFailures:
    """Mixin of ``BayesianAutotuner``: failure memo, numerics veto and failure report."""

    # substrings marking a COMPILE-stage failure — the only class safe to memoize on
    # disk (a benching/CUDA error can be transient or sticky-context contamination;
    # persisting one would permanently fence a healthy config for this source version)
    _COMPILE_FAILURE_MARKS = (
        "PassManager",
        "CompilationError",
        "MLIR",
        "ConvertTritonGPUToLLVM",
        "TritonGPUAccelerateMatmul",
    )

    def known_failure(self, config, nargs) -> str | None:
        """The memoized failure of ``config`` for the launch ``nargs`` (a compile error, or a shared-memory
        overflow ``precompile`` measured), or None when it has none on record."""
        return self._failed_compile_memo().get(
            self._compile_signature(config, {k: v for k, v in nargs.items() if k not in ("grid", "warmup")})
        )

    def _nonfinite_output(self, meta=None) -> str | None:
        """Name of the first declared output arg holding NaN/inf after a bench, else None.
        fp8 tensors byte-check the E4M3 NaN pattern (no ``isfinite`` kernel for fp8);
        integer/packed outputs are skipped (every bit pattern is a value)."""
        if not self.finite_check_args:
            return None
        nargs = {**(getattr(self, "nargs", None) or {}), **(meta or {})}
        for name in self.finite_check_args:
            v = nargs.get(name)
            if not isinstance(v, torch.Tensor) or v.numel() == 0:
                continue
            if v.dtype == torch.float8_e4m3fn:
                flat = v.reshape(-1).view(torch.uint8)
                bad = bool(((flat & 0x7F) == 0x7F).any())
            elif v.is_floating_point():
                bad = bool((~v.reshape(-1).float().isfinite()).any())
            else:
                continue
            if bad:
                return name
        return None

    def _compile_signature(self, config, meta=None) -> str | None:
        """Hash of the compile determinants for one config: the config itself plus the
        constexpr argument VALUES and tensor argument dtypes from this launch (both feed
        specialization — e.g. GATE flips arms, a uint8 A packs the loads). Source/env
        live in the memo FILE's key, not here.

        ``meta`` carries the launch kwargs: every constexpr is kwarg-passed at the call
        sites, so ``self.nargs`` (positional-only) alone would hash GATE/format flags as
        None and collide memo entries across arms."""
        nargs = {**(getattr(self, "nargs", None) or {}), **(meta or {})}
        if not nargs:
            return None
        fn = self.fn
        while not isinstance(fn, JITFunction):
            fn = fn.fn
        parts = [str(sorted(config.all_kwargs().items()))]
        for param in fn.params:
            v = nargs.get(param.name)
            if hasattr(v, "dtype"):
                parts.append(f"{param.name}:{v.dtype}")
            elif param.is_constexpr and isinstance(v, (bool, int, float, str, type(None))):
                parts.append(f"{param.name}={v}")
            elif isinstance(v, int) and not isinstance(v, bool):
                # non-constexpr ints feed Triton's specialization (==1 / %16 divisibility),
                # which is (shape, config)-dependent for WS lowering failures — hashing the
                # bucket keeps one shape's PassManager failure from fencing every shape
                parts.append(f"{param.name}:i{1 if v == 1 else (16 if v % 16 == 0 else 0)}")
        return hashlib.sha256("-".join(parts).encode("utf-8")).hexdigest()

    def _failed_compile_memo(self) -> dict:
        """The per-(kernel source, backend, env) failed-compile dict, loaded from
        Triton's on-disk cache once per autotuner instance."""
        if getattr(self, "_failed_memo", None) is not None:
            return self._failed_memo
        try:
            from triton.compiler.compiler import make_backend

            fn = self.fn
            while not isinstance(fn, JITFunction):
                fn = fn.fn
            self._failed_memo_cache = tuner_cache(
                triton_key(),
                make_backend(driver.active.get_current_target()).hash(),
                fn.cache_key,
                str(sorted(get_cache_invalidating_env_vars().items())),
            )
            self._failed_memo_file = f"{fn.__name__[:150]}.failed_compiles.json"
            path = self._failed_memo_cache.get_file(self._failed_memo_file)
            self._failed_memo = json.load(open(path)) if path else {}
        except Exception:
            self._failed_memo_cache = None
            self._failed_memo = {}
        return self._failed_memo

    def _persist_failed_compile_memo(self):
        if getattr(self, "_failed_memo_cache", None) is None:
            return
        try:
            self._failed_memo_cache.put(json.dumps(self._failed_memo), self._failed_memo_file, binary=False)
        except Exception:
            pass  # persistence is best-effort; the in-memory memo still holds

    def _report_bench_failures(self):
        """After every tune, report every UNIQUE failure — a failure is never silent:
        inf-scoring keeps the search alive, but a human must see what broke (e.g. a code
        change that kills one compute path would otherwise silently degrade into "the other
        path wins"). Distinct errors are deduped with a count and an example config; the
        JSONL autotune log has per-config detail."""
        if not self._failures:
            return
        by_err = defaultdict(list)
        for c, err in self._failures:
            by_err[err].append(c)
        for err, cfgs in by_err.items():
            c = cfgs[0]
            example = ", ".join(f"{k}={v}" for k, v in c.kwargs.items())
            logger.warning(
                "[autotune] %s: %d config(s) failed to compile/run — %s  (e.g. %s, w%d s%d)",
                self.fn_name,
                len(cfgs),
                err,
                example,
                c.num_warps,
                c.num_stages,
            )
