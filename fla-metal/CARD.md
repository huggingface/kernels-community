---
library_name: kernels
license: {{ license }}
tags:
  - metal
  - linear-attention
---

# Gated delta attention for Apple Silicon

This kernel provides dense inference for Gated DeltaNet and Kimi Delta Attention,
plus gated RMSNorm with SiLU or sigmoid. It runs on PyTorch's MPS stream.

```python
import torch
from kernels import get_kernel

fla = get_kernel("{{ repo_id }}", version={{ version }})
prefill = fla.layers.chunk_gated_delta_rule()
q, k, v = torch.randn(3, 1, 64, 16, 128, device="mps").unbind()
g = -torch.rand(1, 64, 16, device="mps")
beta = torch.rand_like(g)
out, state = prefill(q, k, v, g, beta, output_final_state=True,
                     use_qk_l2norm_in_kernel=True)
```

Pass the FP32 state to `fla.layers.recurrent_gated_delta_rule()` as
`initial_state` for decoding. The state uses batch, value head, key and
value dimensions in that order. On supported systems,
`fla.layers.tensorops_gated_delta_rule()` enables 32-token TensorOps prefill
for 128-wide keys and value widths divisible by 16.

{% if layers %}
## Available layers
{% for layer in layers %}
- `{{ layer }}`
{% endfor %}
{% endif %}
{% if has_benchmark %}
Run `kernels benchmark {{ repo_id }} --version {{ version }}` to measure
decode, Kimi Delta Attention and TensorOps prefill.
{% endif %}
