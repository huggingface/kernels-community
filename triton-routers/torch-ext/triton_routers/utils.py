from contextlib import contextmanager

import torch


@contextmanager
def device_context(device: torch.device):
    """Context manager that sets the active device for any backend (cuda, xpu, etc.)."""
    backend = getattr(torch, device.type, None)
    # Skipped while compiling: torch 2.14 regression, https://github.com/pytorch/pytorch/issues/199919
    if not torch.compiler.is_compiling() and backend is not None and hasattr(backend, "device"):
        with backend.device(device):
            yield
    else:
        yield
