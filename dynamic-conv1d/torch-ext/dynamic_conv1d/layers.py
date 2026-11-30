import torch.nn as nn
from torch.nn import functional as F

from .ops import dynamic_causal_conv1d


class dynamic_causal_conv1d_forward(nn.Module):
    """Drop-in for transformers' `dynamic_causal_conv1d_forward` (Inkling 2), mapped by `kernelize`."""

    can_torch_compile = False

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
        context = F.pad(context, (kernel_size - 1, 0))[
            ..., -(seq_len + kernel_size - 1) :
        ]
        return dynamic_causal_conv1d(
            context.transpose(1, 2),
            static_weight,
            dynamic_weights,
            kwargs.get("seq_idx"),
        )
