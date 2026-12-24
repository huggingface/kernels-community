import functools

import torch


def on_input_device(fn):
    """Run `fn` with the device of its first argument as the current device.

    Triton launches on the current device, which differs from the input's device
    when a model is split across devices (e.g. `device_map="auto"`).
    """

    @functools.wraps(fn)
    def wrapper(x, *args, **kwargs):
        backend = getattr(torch, x.device.type, None)
        # Skipped while compiling: torch 2.14 regression, https://github.com/pytorch/pytorch/issues/199919
        if torch.compiler.is_compiling() or not hasattr(backend, "device"):
            return fn(x, *args, **kwargs)
        with backend.device(x.device):
            return fn(x, *args, **kwargs)

    return wrapper
