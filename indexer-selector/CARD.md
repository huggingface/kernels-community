---
license: apache-2.0
tags:
- kernel
---

# Indexer selector

Chunked scoring and selection for the sparse attention indexers in `transformers`.

The indexer of a model with DeepSeek Sparse Attention (DSA), or one of its variants, scores every query against every
key and keeps the top-k keys. The default `transformers` implementation builds all the `[batch, seq_len, heads, keys]`
float32 scores at once, so its memory grows with the square of the sequence length. These layers score and select a
chunk of queries at a time and keep each chunk's scores under 512 MiB. The selected tokens are the same, up to float32
rounding between nearly equal scores.

One indexer forward with the published configs (H100, bfloat16, batch 1):

| model | tokens | default | this kernel |
|---|---|---|---|
| DeepSeek-V3.2 | 8k | 48.3 GiB, 62 ms | 1.4 GiB, 70 ms |
| DeepSeek-V3.2 | 32k | out of memory | 2.5 GiB, 1.1 s |
| DeepSeek-V3.2 | 128k | out of memory | 7.1 GiB, 17.9 s |
| Qwen4-35B-A3B | 32k | 9.1 GiB, 26 ms | 1.5 GiB, 29 ms |
| Qwen4-35B-A3B | 128k | out of memory | 2.6 GiB, 371 ms |

The layers are written in PyTorch: they save memory, not time, and the compute is still quadratic.

## Usage

```python
from kernels import LayerRepository, Mode, kernelize, replace_kernel_forward_from_hub, use_kernel_mapping
from transformers.models.deepseek_v32.modeling_deepseek_v32 import DeepseekV32IndexerSelector

name = "DeepseekV32IndexerSelector"
replace_kernel_forward_from_hub(DeepseekV32IndexerSelector, name)
mapping = {
    name: {"cuda": LayerRepository("kernels-community/indexer-selector", layer_name=name, version=1)}
}
with use_kernel_mapping(mapping):
    model = kernelize(model, mode=Mode.TRAINING)  # model: a transformers DeepSeek-V3.2 model
```

## Layers

Each layer replaces the forward of the `transformers` layer with the same name, in inference and training:

| layer | model |
|---|---|
| `DeepseekV32IndexerSelector` | DeepSeek-V3.2 |
| `AXK2IndexerSelector` | A.X-K2 |
| `GlmMoeDsaIndexerSelector` | GLM-MoE-DSA |
| `MistralLarge4TextIndexerSelector` | Mistral-Large4 |
| `Dots3NoteTextIndexerSelector` | dots3.note |
| `HYV4IndexerSelector`, `HYV4VLIndexerSelector` | HY-V4, HY-V4-VL |
| `Glm5NextTextIndexerSelector` | GLM-5-Next |
| `Qwen4ExpTextIndexerSelector`, `Qwen4TextIndexerSelector`, `Qwen4MoeTextIndexerSelector` | Qwen4-Exp, Qwen4, Qwen4-MoE |
| `DeepseekV4IndexerSelector` | DeepSeek-V4 |
| `MiniMaxM3VLIndexerSelector` | MiniMax-M3-VL |
| `Bienenelfe1_1IndexerSelector`, `Kolibri1_1IndexerSelector` | Bienenelfe-1.1, Kolibri-1.1 |
