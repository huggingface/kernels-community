---
library_name: kernels
license: apache-2.0
tags:
  - kernel
---

## softmax-topk

The softmax, the top-k and the renormalization of a softmax MoE router in one Triton kernel, with its backward.
A router makes these four library calls once per layer on a few tens of KB, so at decode row counts they are
launch-bound: one kernel instead of four is what makes it faster. It is the Triton counterpart of the Metal
[`transformers-community/topk`](https://huggingface.co/transformers-community/topk), behind the same
`SoftmaxTopKRouter` layer name.

## Usage

```python
import torch
from kernels import get_kernel

softmax_topk = get_kernel("kernels-community/softmax-topk", version=1)

logits = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)  # one row of router logits per token

# topk(softmax(logits)), renormalized to sum to one over the 8 selected experts
weights, experts = softmax_topk.softmax_topk(logits, 8, True)
```

## Layers

| layer | replaces |
|---|---|
| `SoftmaxTopKRouter` | the `forward` of `transformers` routers marked `@use_kernel_forward_from_hub("SoftmaxTopKRouter")`, e.g. `Qwen3MoeTopKRouter` |

The layer renormalizes when the router's `norm_topk_prob` is set, and always when the router has no such attribute.

## Correctness

In float32 the selected experts match `torch.topk` exactly and the values and gradients match the library calls.
In bfloat16, two experts often get bit-identical probabilities, and `torch.topk` breaks such ties in an
unspecified order, so a selected expert can differ only where it ties.
