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
from kernels import LayerRepository, Mode, kernelize, use_kernel_mapping

mapping = {
    "SoftmaxTopKRouter": {
        "cuda": LayerRepository(repo_id="kernels-community/triton-routers", layer_name="SoftmaxTopKRouter", version=1)
    }
}
with use_kernel_mapping(mapping):
    model = kernelize(model, mode=Mode.TRAINING)  # model: a transformers MoE model, e.g. Qwen3.5-MoE
```

## Layers

| layer | replaces |
|---|---|
| `SoftmaxTopKRouter` | the `forward` of `transformers` routers marked `@use_kernel_forward_from_hub("SoftmaxTopKRouter")`, e.g. `Qwen3MoeTopKRouter` |

The layer renormalizes when the router's `norm_topk_prob` is set, and always when the router has no such attribute.

## Correctness

The values and gradients match the library calls. Among experts with equal probabilities, which are common in
bfloat16, the kernel picks the lowest index first, where `torch.topk` picks in an unspecified order. With ties broken
that way (a stable sort), the selected experts match exactly in float32 and bfloat16.
