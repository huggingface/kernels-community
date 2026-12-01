import torch
import torch.nn as nn

from .ops import dynamic_causal_conv1d
from .ops import dynamic_causal_conv1d_update as kernel_dynamic_causal_conv1d_update


class dynamic_causal_conv1d_fn(nn.Module):
    """
    Prefill and training, like causal-conv1d's `causal_conv1d_fn`.

    hidden_states: (batch, channels, history + seq_len), the `history` inputs before the tokens (e.g. a cached conv
        state) followed by the tokens; fewer than `kernel_size - 1` history inputs are zero-padded
    static_weight: (kernel_size, channels)
    dynamic_weights: (batch, seq_len, num_heads, kernel_size)
    seq_idx: (batch, seq_len), optional, keeps packed sequences apart; the history counts as the first token's sequence

    out: (batch, seq_len, channels), float32
    """

    can_torch_compile = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        static_weight: torch.Tensor,
        dynamic_weights: torch.Tensor,
        **kwargs,
    ):
        return dynamic_causal_conv1d(
            hidden_states,
            static_weight,
            dynamic_weights,
            kwargs.get("seq_idx"),
        )


class dynamic_causal_conv1d_update(nn.Module):
    """
    One decode step, like causal-conv1d's `causal_conv1d_update`. Forward only.

    hidden_states: (batch, channels), the token
    conv_state: (batch, channels, state_len) with state_len >= kernel_size - 1, the inputs before the token; shifted
        by one and the token appended, in place
    static_weight: (kernel_size, channels)
    dynamic_weights: (batch, num_heads, kernel_size)

    out: (batch, channels), float32
    """

    can_torch_compile = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        conv_state: torch.Tensor,
        static_weight: torch.Tensor,
        dynamic_weights: torch.Tensor,
    ):
        return kernel_dynamic_causal_conv1d_update(
            hidden_states, conv_state, static_weight, dynamic_weights
        )


__all__ = [
    "dynamic_causal_conv1d_fn",
    "dynamic_causal_conv1d_update",
]
