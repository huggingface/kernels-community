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

"""Shared-memory allocation of a CUDA tuning candidate before PTX generation."""

import hashlib
import json
from pathlib import Path

from triton import __version__, jit, knobs
from triton._C.libtriton import get_cache_invalidating_env_vars, ir
from triton.compiler.compiler import max_shared_mem, parse
from triton.runtime.cache import get_cache_key, get_cache_manager, get_override_manager
from triton.runtime.jit import JITFunction

from ..compat import is_nvidia, is_triton_greater_or_equal


def has_shared_memory_analysis():
    return not knobs.runtime.interpret and is_triton_greater_or_equal("3.8") and is_nvidia()


class SharedMemoryExceeded(RuntimeError):
    def __init__(self, required, limit):
        super().__init__(f"out of resource: shared memory, Required: {required}, Hardware limit: {limit}")
        self.required = required
        self.limit = limit


class SharedMemoryJITFunction(JITFunction):
    """Check each new specialization before Triton emits PTX, including rotated weight banks."""

    def __init__(self, fn):
        super().__init__(fn)
        self._oversized = {}

    def _do_compile(self, key, signature, device, constexprs, options, attrs, warmup):
        _, _, target, backend, _ = self.device_caches[device]
        if target.backend == "cuda" and has_shared_memory_analysis():
            limit = max_shared_mem(device)
            required = self._oversized.get((device, key))
            if required is None:
                source = self.ASTSource(self, signature, constexprs, attrs)
                required = shared_memory_bytes(source, target, backend, options)
            if required > limit:
                self._oversized[device, key] = required
                raise SharedMemoryExceeded(required, limit)
        return super()._do_compile(key, signature, device, constexprs, options, attrs, warmup)


def shared_memory_jit(fn):
    return jit(fn) if knobs.runtime.interpret else SharedMemoryJITFunction(fn)


def shared_memory_bytes(source, target, backend, options):
    """Get the final shared-memory allocation for the actual JIT specialization."""
    env_vars = get_cache_invalidating_env_vars()
    key = get_cache_key(source, backend, options, env_vars)
    if hook := knobs.runtime.add_stages_inspection_hook:
        pipeline_key, _ = hook()
        key += pipeline_key
    digest = hashlib.sha256(key.encode()).hexdigest()
    cache = get_cache_manager(digest)
    filename = f"{source.name[:150]}.json"
    metadata_path = (cache.get_group(filename) or {}).get(filename)
    if metadata_path and not knobs.compilation.always_compile:
        return json.loads(Path(metadata_path).read_text())["shared"]
    metadata = {"hash": digest, "target": target, **vars(options), **env_vars, "triton_version": __version__}
    return _allocate_shared_memory(source, target, backend, options, metadata)


def _allocate_shared_memory(source, target, backend, options, metadata):
    stages = {}
    backend.add_stages(stages, options, source.language)
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    module = source.make_ir(
        target, options, backend.get_codegen_implementation(options), backend.get_module_map(), context
    )
    overrides = get_override_manager(source.hash()) if knobs.compilation.override else None
    started = False
    for ext, stage in stages.items():
        started |= ext == source.ext
        if not started:
            continue
        module = stage(module, metadata)
        # The backend can reserve additional shared memory after placing the TTGIR local buffers.
        if ext == "llir":
            return metadata["shared"]
        if overrides is not None:
            override = overrides.get_file(f"{source.name[:150]}.{ext}")
        else:
            override = metadata.get("ir_override")
            if override is not None and not override.endswith(f".{ext}"):
                override = None
        if override:
            module = parse(override, ext, context)
    raise RuntimeError("Triton CUDA pipeline did not allocate shared memory")
