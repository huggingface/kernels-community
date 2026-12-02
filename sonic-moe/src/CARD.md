---
library_name: kernels
tags:
- moe
- cuda
{% if license %}license: {{ license }}
{% endif %}---

This is the repository card of {{ repo_id }} that has been pushed on the Hub. It was built to be used with the [`kernels` library](https://github.com/huggingface/kernels). This card was automatically generated.

## How to use
{% if functions %}

```python
# make sure `kernels` is installed: `pip install -U kernels`
from kernels import get_kernel

kernel_module = get_kernel("{{ repo_id }}", version={{ version }})
{{ functions[0] }} = kernel_module.{{ functions[0] }}

{{ functions[0] }}(...)
```
{% else %}

Usage example not available.
{% endif %}

## SonicMoE

Accelerating Mixture-of-Experts with IO and Tile-aware Optimizations: a MoE implementation for NVIDIA Hopper and
Blackwell GPUs, built on CuTe-DSL and Triton.

- Paper: [arXiv:2512.14080](https://arxiv.org/abs/2512.14080)
- Source: [Dao-AILab/sonic-moe](https://github.com/Dao-AILab/sonic-moe)
- Vendored dependency: [Dao-AILab/quack](https://github.com/Dao-AILab/quack) v0.6.4, as the private subpackage
  `sonic_moe.quack`. Its Torch operators are registered under this kernel's namespace, so they cannot collide with a
  user-installed `quack-kernels`.

Requirements: an NVIDIA Hopper (H100, H200) or Blackwell (B200, GB200, B300) GPU, CUDA 12.9+ (13.0+ for B300).

```python
import torch
from kernels import get_kernel

sonic_moe = get_kernel("{{ repo_id }}", version={{ version }})

moe = sonic_moe.MoE(
    num_experts=128,
    num_experts_per_tok=8,
    hidden_size=4096,
    intermediate_size=1536,
    activation_function=sonic_moe.enums.ActivationType.SWIGLU,
    add_bias=False,
    std=0.02,
).to(device="cuda", dtype=torch.bfloat16)

x = torch.randn(32768, 4096, device="cuda", dtype=torch.bfloat16)
output, aux_loss = moe(x, kernel_backend_moe=sonic_moe.KernelBackendMoE.sonicmoe)
```

### Router variants

The functional API supports both `softmax(topk(logits))` (the default) and `topk(softmax(logits))` (Qwen3-style)
routing, with optional renormalization of the top-k probabilities:

```python
out, router_logits, expert_freq = sonic_moe.moe_TC_softmax_topk_layer(
    x, moe.router.weight,
    moe.c_fc.weight.permute(1, 2, 0), moe.c_fc.bias,
    moe.c_proj.weight.permute(1, 2, 0), moe.c_proj.bias,
    K=8,
    stream_id=torch.cuda.current_stream().cuda_stream,
    is_softmax_over_topk=False,
    norm_topk_probs=True,
)
```

### Weight layout

`w1` (the gated up-projection) is expected **interleaved** (`[gate_0, up_0, gate_1, up_1, ...]`). Transformers
checkpoints (Qwen3, Mixtral, DeepSeek, ...) store `gate_up_proj` **concatenated** (`[gate_0, ..., gate_{I-1}, up_0,
..., up_{I-1}]`): pass `concat_layout=True` to `moe_TC_softmax_topk_layer` or `moe_general_routing_inputs` to use it
directly, with no permutation beforehand.

## Available functions
{% if functions %}
{% for func in functions %}
- `{{ func }}`
{% endfor %}
{% else %}

Function list not available.
{% endif %}
{% if layers %}

## Available layers
{% for layer in layers %}
- `{{ layer }}`
{% endfor %}
{% endif %}

## Benchmarks
{% if has_benchmark %}

Benchmarking script is available for this kernel. Run `kernels benchmark {{ repo_id }} --version {{ version }}`.
{% else %}

No benchmark available yet.
{% endif %}
{% if upstream %}

## Source code

Source code of this kernel originally comes from {{ upstream }} and it was repurposed for compatibility with `kernels`.
{% endif %}
