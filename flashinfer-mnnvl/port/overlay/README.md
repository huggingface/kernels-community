---
tags:
  - kernels
---

# flashinfer-mnnvl

FlashInfer MNNVL (Multi-Node NVLink) multicast all-reduce and fused all-reduce + residual + RMSNorm CUDA kernels, ported from [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) (`v0.7.7`).

## Supported hardware

- NVIDIA Hopper (`sm_90a`) and Blackwell datacenter (`sm_100a`) GPUs with NVLink multicast support (CUDA >= 12.8).
- Supports world sizes `2, 4, 8, 16, 32, 64` and dtypes `bfloat16`, `float16`, and `float32`.
- Self-contained: manages CUDA VMM / NVLink multicast allocations directly through `libcuda.so.1` (`dlopen`), with automatic FABRIC handle / POSIX file-descriptor selection and no external `flashinfer` or `cuda-python` runtime dependency.

## Usage with `transformers`

Pass the Hub kernel directly via `DistributedConfig.tp_all_reduce_implementation`:

```python
from transformers import AutoModelForCausalLM, DistributedConfig

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype="bfloat16",
    distributed_config=DistributedConfig(
        tp_size=8,
        tp_all_reduce_implementation="kernels-community/flashinfer-mnnvl",
    ),
)
```

## Direct usage

```python
import kernels
import torch
import torch.distributed as dist

mnnvl = kernels.get_kernel("kernels-community/flashinfer-mnnvl", version=1)
ar = mnnvl.AllReduceKernel(dist.group.WORLD, hidden_size=4096, dtype=torch.bfloat16)
out = ar(hidden_states)
ar.destroy()
```
