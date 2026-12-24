# For forward compatibility
# noinspection PyUnresolvedReferences
from .event import EventHandle

# kernels-community: tests reach these through `kernels.get_kernel` as attributes
_LAZY_SUBMODULES = {"gate", "refs", "testing"}


def __getattr__(name):
    if name in _LAZY_SUBMODULES:
        import importlib
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
