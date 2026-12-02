import torch

from ._ops import ops


def _output_shape(x, gated):
    torch._check(x.ndim > 0)
    if gated:
        torch._check(x.shape[-1] % 2 == 0)
        return x.shape[:-1] + (x.shape[-1] // 2,)
    return x.shape


def _register(forward_op, backward_op, *, gated=False, threshold=False):
    # Register against the C++ schema, not a second Python custom operator.
    forward_op = forward_op.default
    backward_op = backward_op.default

    def fake_forward(x, *args):
        return x.new_empty(_output_shape(x, gated))

    def fake_backward(grad_output, x, *args):
        return x.new_empty(x.shape)

    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[0])
        if threshold:
            ctx.threshold = inputs[1]

    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        if threshold:
            return backward_op(grad_output, x, ctx.threshold), None
        return backward_op(grad_output, x)

    torch.library.register_fake(forward_op, fake_forward)
    torch.library.register_fake(backward_op, fake_backward)
    torch.library.register_autograd(forward_op, backward, setup_context=setup_context)


def register_autograd():
    _register(ops.silu_forward, ops.silu_backward)
    _register(ops.gelu_forward, ops.gelu_backward)
    _register(ops.gelu_tanh_forward, ops.gelu_tanh_backward)
    _register(ops.gelu_fast_forward, ops.gelu_fast_backward)
    _register(ops.gelu_new_forward, ops.gelu_new_backward)
    _register(ops.gelu_quick_forward, ops.gelu_quick_backward)
    _register(ops.silu_and_mul_forward, ops.silu_and_mul_backward, gated=True)
    _register(ops.mul_and_silu_forward, ops.mul_and_silu_backward, gated=True)
    _register(ops.gelu_and_mul_forward, ops.gelu_and_mul_backward, gated=True)
    _register(ops.gelu_tanh_and_mul_forward, ops.gelu_tanh_and_mul_backward, gated=True)
    _register(ops.fatrelu_and_mul_forward, ops.fatrelu_and_mul_backward, gated=True, threshold=True)
