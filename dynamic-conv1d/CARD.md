---
license: apache-2.0
tags:
- kernel
---

![Status](https://hubwebhook.dholtz.com/shield?repo=kernels-community/dynamic-conv1d)

# Dynamic causal conv1d

Triton kernel for short causal convolutions whose taps change per token, as in the key/value convolutions of
[Inkling 2](https://huggingface.co/docs/transformers/model_doc/inkling2):

```
y[t, c] = sum over lag of (static[lag, c] + dynamic[t, head(c), lag]) * x[t - lag, c]
```

The PyTorch version materializes the windows and the summed taps as two big float32 tensors; this kernel reads them in
place. Forward and backward are both there, so it's for training as well as prefill and decoding, and it's an order of
magnitude faster.

Peak memory of one forward and backward at Inkling 2's size (8 heads of 128 channels, 4 taps, batch 1):

| tokens | PyTorch | this kernel | saving |
|---|---|---|---|
| 2k | 136 MiB | 25 MiB | 5.4x |
| 8k | 544 MiB | 101 MiB | 5.4x |
| 32k | 2,176 MiB | 438 MiB | 5.0x |
| 128k | 8,704 MiB | 1,680 MiB | 5.2x |

That's per call, and Inkling 2 makes two (keys and values) in every full-attention layer.

## Usage

Like causal-conv1d's `causal_conv1d_fn` and `causal_conv1d_update`, there are two layers:

- `dynamic_causal_conv1d_fn` for prefill and training (forward and backward). It takes the inputs channels-first,
  optionally preceded by a cached conv state, and with `seq_idx` (e.g. from
  `DataCollatorWithFlattening(return_seq_idx=True)`) taps don't cross packed sequences.
- `dynamic_causal_conv1d_update` for decoding one token. It reads the conv state and shifts the token into it in
  place, without materializing the context.

```python
from kernels import get_kernel

layers = get_kernel("kernels-community/dynamic-conv1d", version=1).layers
fn, update = layers.dynamic_causal_conv1d_fn(), layers.dynamic_causal_conv1d_update()

# x: (B, C, T), static: (W, C), dynamic: (B, T, H, W) -> (B, T, C)
y = fn(x, static, dynamic, seq_idx=seq_idx)
conv_state = x[..., -W:].clone()  # (B, C, state_len), state_len >= W - 1
# token: (B, C), dynamic_t: (B, H, W) -> (B, C); conv_state is updated in place
y_t = update(token, conv_state, static, dynamic_t)
```

Outputs are float32, like the transformers reference.

## Credits

Built on the `causal_conv1d` kernels of [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
(MIT), with the per-token tap sum of vLLM's Inkling 2 short convolution ([vLLM](https://github.com/vllm-project/vllm),
Apache-2.0).
