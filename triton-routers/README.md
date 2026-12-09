---
library_name: kernels
license: apache-2.0
tags:
  - kernel
---

## triton-routers

MoE router kernels in Triton, with their backward. For now the softmax router: the softmax, the top-k and the
renormalization in one kernel.
A router makes these four library calls once per layer on a few tens of KB, so at decode row counts they are
launch-bound: one kernel instead of four is what makes it faster. It is the Triton counterpart of the Metal
[`transformers-community/topk`](https://huggingface.co/transformers-community/topk), behind the same
`SoftmaxTopKRouter` layer name.

## Usage

```python
import torch
from kernels import get_kernel

triton_routers = get_kernel("kernels-community/triton-routers", version=1)

logits = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)  # one row of router logits per token

# topk(softmax(logits)), renormalized to sum to one over the 8 selected experts
weights, experts = triton_routers.softmax_topk(logits, 8, True)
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
