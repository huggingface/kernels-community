import torch
import torch.nn as nn
from torch.nn import functional as F

from .ops import dynamic_causal_conv1d, dynamic_causal_conv1d_update


class dynamic_causal_conv1d_forward(nn.Module):
    """
    Drop-in for transformers' `dynamic_causal_conv1d_forward` (Inkling 2), mapped by `kernelize`. Like causal-conv1d's
    `causal_conv1d_fn` / `causal_conv1d_update`, prefill and training run the chunked kernel, and decoding a single token
    without gradients runs a dedicated update kernel.
    """

    can_torch_compile = True

    def forward(
        self,
        hidden_states,
        static_weight,
        dynamic_weights,
        cache,
        layer_idx,
        state_idx=0,
        **kwargs,
    ):
        # The conv state and history as in transformers' reference
        seq_len = hidden_states.shape[1]
        kernel_size = dynamic_weights.shape[-1]
        context = hidden_states.transpose(1, 2)
        if cache is not None:
            context = cache.update_conv_state(
                context, layer_idx, state_idx=state_idx, conv_kernel_size=kernel_size
            )
        if seq_len == 1 and not (
            torch.is_grad_enabled()
            and (
                hidden_states.requires_grad
                or static_weight.requires_grad
                or dynamic_weights.requires_grad
            )
        ):
            # Decode: the last `kernel_size` columns of the state, read in place
            if context.shape[-1] < kernel_size:
                context = F.pad(context, (kernel_size - context.shape[-1], 0))
            return dynamic_causal_conv1d_update(
                context[..., -kernel_size:].transpose(1, 2),
                static_weight,
                dynamic_weights,
            )
        context = F.pad(context, (kernel_size - 1, 0))[
            ..., -(seq_len + kernel_size - 1) :
        ]
        return dynamic_causal_conv1d(
            context.transpose(1, 2),
            static_weight,
            dynamic_weights,
            kwargs.get("seq_idx"),
        )
