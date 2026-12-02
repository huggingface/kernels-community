from .._ops import add_op_namespace_prefix as _add_op_namespace_prefix
from .._ops import ops as _ops


# For quack we need to prefix the function name because some names
# overlap between quack and sonic-moe itself. Name the function the
# same as the function it is wrapping for the prefix check to be
# happy.
def add_op_namespace_prefix(name: str) -> str:
    return _add_op_namespace_prefix(f"quack__{name}")


# Upstream calls some of its ops as `torch.ops.quack.<name>`.
def quack_op(name: str):
    return getattr(_ops, f"quack__{name}")
