---
library_name: kernels
license: mit
tags:
  - kernel
  - metal
  - linear-attention
---

# Gated DeltaNet and Kimi Delta Attention on Apple Silicon

`fla-metal` provides Metal kernels for dense inference with Gated DeltaNet (GDN)
and Kimi Delta Attention (KDA). It also includes gated RMSNorm with SiLU or
sigmoid. The kernels run on the current PyTorch MPS stream and support
`torch.compile`.

## Prefill and decode

This example processes a prompt and reuses the final state for one more token.

```python
import torch
from kernels import get_kernel

fla = get_kernel("kernels-community/fla-metal", version=1)
prefill = fla.layers.chunk_gated_delta_rule()
decode = fla.layers.recurrent_gated_delta_rule()

q, k, v = torch.randn(3, 1, 65, 16, 128, device="mps").unbind()
g = -torch.rand(1, 65, 16, device="mps")
beta = torch.rand_like(g)

with torch.inference_mode():
    out, state = prefill(
        q[:, :64], k[:, :64], v[:, :64], g[:, :64], beta[:, :64],
        output_final_state=True, use_qk_l2norm_in_kernel=True,
    )
    next_out, state = decode(
        q[:, 64:], k[:, 64:], v[:, 64:], g[:, 64:], beta[:, 64:],
        initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True,
    )
```

For KDA, use `chunk_kimi_delta_attention` and `recurrent_kimi_delta_attention`
with one log gate per key channel.

| Input | Shape |
| --- | --- |
| Query and key | `[batch, tokens, heads, K]` |
| Value | `[batch, tokens, value_heads, V]` |
| Beta and GDN log gate | `[batch, tokens, value_heads]` |
| KDA log gate | `[batch, tokens, value_heads, K]` |
| Recurrent state | `[batch, value_heads, K, V]` |

Use finite log gates and keep all inputs on the same device. The value head
count must be a multiple of the query head count. The Metal recurrence supports
key widths of 32, 64, 96 and 128 and value widths divisible by four. Other
widths use a PyTorch fallback. Computation and state use FP32, and outputs
use the query dtype. Backward and packed sequences are unsupported.

## Choosing a prefill kernel

The default GDN prefill uses the recurrent kernel. On systems with Metal
TensorOps, try `fla.layers.tensorops_gated_delta_rule()` for long prompts
with K = 128 and V divisible by 16. It processes 32-token chunks and uses
additional memory proportional to sequence length and value head count.

Median FP32 prefill time in milliseconds on an Apple M5 Max with PyTorch
2.16.0, K = V = 128, query/key normalization and final state enabled.
Each result is the median of three runs of five timed calls after warmup.

| Batch | Tokens | Query heads | Value heads | Recurrent | TensorOps |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,048 | 16 | 16 | 2.80 | 1.46 |
| 1 | 8,192 | 16 | 16 | 8.20 | 4.85 |
| 1 | 32,768 | 16 | 16 | 32.36 | 18.15 |
| 4 | 8,192 | 16 | 32 | 30.96 | 35.92 |

## Build and test locally

The [Metal sources](./fla_metal/) compile ahead of time. To build locally,
install Xcode with Metal 4 and the Metal Toolchain component, plus PyTorch,
`kernels` and `pytest`. Run these commands from the `fla-metal` directory.

```sh
python3 stage_local.py
export LOCAL_KERNELS="kernels-community/fla-metal=$PWD"
python3 -m pytest -q tests
python3 benchmarks/prefill.py
```

The optional Transformers examples require `transformers` with GDN and KDA
kernel hooks and `accelerate`. Run `python3 examples/kimi.py` with random
weights or `python3 examples/qwen.py` with a locally cached
`Qwen/Qwen3.5-0.8B` checkpoint.
