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
place. Forward and backward are both there, so it's for training as well as prefill, and it's an order of magnitude
faster.

Peak memory of one forward and backward at Inkling 2's size (8 heads of 128 channels, 4 taps, batch 1):

| tokens | PyTorch | this kernel | saving |
|---|---|---|---|
| 2k | 136 MiB | 25 MiB | 5.4x |
| 8k | 544 MiB | 101 MiB | 5.4x |
| 32k | 2,176 MiB | 438 MiB | 5.0x |
| 128k | 8,704 MiB | 1,680 MiB | 5.2x |

That's per call, and Inkling 2 makes two (keys and values) in every full-attention layer.

## Usage

With transformers, map it to Inkling 2's `dynamic_causal_conv1d_forward`:

```python
from kernels import LayerRepository, Mode, kernelize, use_kernel_mapping

repo = LayerRepository(repo_id="kernels-community/dynamic-conv1d", layer_name="dynamic_causal_conv1d_forward", version=1)
with use_kernel_mapping({"dynamic_causal_conv1d_forward": {"cuda": repo, "rocm": repo, "xpu": repo}}):
    model = kernelize(model, mode=Mode.TRAINING, device="cuda")
```

It keeps transformers' conv-state cache, and with `seq_idx` (e.g. from `DataCollatorWithFlattening(return_seq_idx=True)`)
taps don't cross packed sequences.

Or call it directly. `x` starts with the `kernel_size - 1` rows before the first token (zeros or a cached state):

```python
from kernels import get_kernel

dynamic_conv1d = get_kernel("kernels-community/dynamic-conv1d", version=1)
y = dynamic_conv1d.dynamic_causal_conv1d(x, static, dynamic)  # x: (B, W - 1 + T, C), static: (W, C), dynamic: (B, T, H, W)
```

The output is float32, like the transformers reference.

## Credits

Built on the `causal_conv1d` kernels of [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
(MIT), with the per-token tap sum of vLLM's Inkling 2 short convolution ([vLLM](https://github.com/vllm-project/vllm),
Apache-2.0).
