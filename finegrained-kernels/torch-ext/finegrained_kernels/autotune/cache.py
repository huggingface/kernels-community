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

"""Where the tuners keep their results, and how one key is tuned once across processes.

Results live in Triton's cache directory (``TRITON_CACHE_DIR``, default ``~/.triton/cache``), next to the compiled
kernels, one hash-named subdirectory per tuning key; ``cache_dir`` in FINEGRAINED_AUTOTUNE_CONFIG moves them all:

- ``<kernel>.bayes_autotune.json``: a kernel's tuned config (``BayesianAutotuner``);
- ``<kernel>.failed_compiles.json``: its configs that failed to compile, per kernel source;
- ``<function>.path_autotune.json``: a host function's tuned path (``PathAutotuner``);
- ``*.lock``: the cross-rank tuning lock beside each.
"""

import hashlib
import json
import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path

from triton.runtime.autotuner import get_cache_manager

from .config import load_autotune_config

logger = logging.getLogger(__name__)

# The tuners' own source keys their cache entries along with each kernel's: any change here re-tunes.
TUNER_SOURCE_HASH = hashlib.sha256(
    b"".join(path.read_bytes() for path in sorted(Path(__file__).parent.glob("*.py")))
).hexdigest()


class _DirCache:
    """A key's directory under ``cache_dir``, with the two calls the tuners make on Triton's cache manager."""

    def __init__(self, path: Path):
        self.cache_dir = str(path)

    def get_file(self, name: str) -> str | None:
        path = Path(self.cache_dir, name)
        return str(path) if path.exists() else None

    def put(self, data: str, name: str, binary: bool = False) -> str:
        path = Path(self.cache_dir, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_name(f"{name}.{os.getpid()}.tmp")
        staged.write_bytes(data if binary else data.encode("utf-8"))
        os.replace(staged, path)  # readers never see a partial file
        return str(path)


def tuner_cache(*parts: str):
    """The cache directory of one tuning key: ``parts`` hashed, under ``cache_dir`` or Triton's cache directory."""
    key = hashlib.sha256("-".join(parts).encode("utf-8")).hexdigest()
    root = load_autotune_config().get("cache_dir")
    return _DirCache(Path(root, key)) if root else get_cache_manager(key)


def tune_once(cache, file_name: str, load, tune):
    """Tune one key once across every process sharing the cache, and return the result.

    - ``load()``: the stored result, or None when there is none (or it is stale);
    - ``tune()``: ``(result, payload)``, ``payload`` the JSON-able record to store (None: do not store).

    A stored result is used as is. Otherwise the key is tuned under ``tuning_lock``, loading again first: another
    rank may have tuned it while this one waited."""
    result = load()
    if result is not None:
        return result
    with tuning_lock(cache, file_name):
        result = load()
        if result is not None:
            return result
        result, payload = tune()
        if payload is not None:
            try:
                cache.put(json.dumps(payload), file_name, binary=False)  # inside the lock: waiters load it
            except Exception as e:
                logger.warning("[autotune] %s: could not store the tuned result: %s", file_name, e)
    return result


@contextmanager
def tuning_lock(cache, file_name: str):
    """Serialize tuning of ONE key across every process sharing the Triton cache directory.

    Held while a key is tuned and its crown published, so concurrent TP/EP ranks converge on the
    same config instead of each crowning its own (see ``tune_once``). Advisory ``flock`` on
    a sidecar file next to the crown; entirely best-effort — no cache dir, no ``fcntl``, or a lock
    that cannot be taken within ``lock_timeout`` seconds (FINEGRAINED_AUTOTUNE_CONFIG; default 30 min, since the holder
    is doing a real tune) all fall through to tuning locally. Losing the lock costs redundant work,
    never correctness."""
    lock_file = None
    try:
        import fcntl

        cache_dir = getattr(cache, "cache_dir", None)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            deadline = time.time() + load_autotune_config().get("lock_timeout", 1800.0)
            lock_file = open(os.path.join(cache_dir, f"{file_name}.lock"), "w")
            while True:
                try:
                    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.time() > deadline:
                        logger.warning(
                            "[autotune] %s: tuning lock held elsewhere for >%.0fs — tuning locally",
                            file_name,
                            time.time() - (deadline - 1800),
                        )
                        lock_file.close()
                        lock_file = None
                        break
                    time.sleep(1.0)
    except Exception:
        lock_file = None
    try:
        yield
    finally:
        if lock_file is not None:
            try:
                import fcntl

                fcntl.flock(lock_file, fcntl.LOCK_UN)
            finally:
                lock_file.close()
