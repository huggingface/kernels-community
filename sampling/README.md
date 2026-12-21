---
library_name: kernels
license: apache-2.0
tags:
  - kernel
---

## sampling

Triton kernels for the sampling step of a batched generation loop:

- `apply_temperature_top_k_top_p` applies temperature, top-k and top-p to a batch of next-token scores without
  sorting the vocabulary. Each row has its own settings, with no limit on the top-k or on the top-p.
- `random_sample` draws the next token of each row, and can return its log probability.

## Usage

```python
import torch
from kernels import get_kernel

sampling = get_kernel("kernels-community/sampling", version=1)

scores = torch.randn(256, 151936, device="cuda")  # [rows, vocabulary], float32
temperature = torch.full((256,), 0.7, device="cuda")
top_k = torch.full((256,), 50, dtype=torch.int32, device="cuda")  # the vocabulary size or more turns it off
top_p = torch.full((256,), 0.9, device="cuda")  # 1 or more turns it off

filtered = sampling.apply_temperature_top_k_top_p(scores, temperature, top_k, top_p, float("-inf"))
next_tokens = sampling.random_sample(filtered)  # [rows], int64
# or, with the log probability of each token:
next_tokens, logprobs = sampling.random_sample(filtered, return_logprobs=True)
```

`apply_temperature_top_k_top_p` returns `scores / temperature`, with the scores that the top-k then the top-p remove
set to the last argument. Both functions can be recorded in a CUDA graph.

## Benchmarks

256 rows of 151,936 float32 scores (logits of Qwen2.5-0.5B) on one H100, in ms:

| settings | `apply_temperature_top_k_top_p` | vLLM `apply_top_k_top_p_triton` | one `torch.sort` |
|---|---|---|---|
| temperature 0.7 + top-k 50 + top-p 0.9 | 0.34 | 0.42 | 5.2 |
| top-k 1000 + top-p 0.95 | 0.37 | 1.42 | 5.2 |
| top-p 0.95 | 0.45 | 0.55 | 5.2 |

`random_sample` takes 0.06 ms, against 0.69 ms for a softmax and a `torch.multinomial`.

## Correctness

`apply_temperature_top_k_top_p` keeps what `TemperatureLogitsWarper`, `TopKLogitsWarper` and `TopPLogitsWarper` of
`transformers` keep. When top-p keeps thousands of tokens, float32 rounding can move its end by one token against a
float64 sort.

## Credits

The idea of searching for a cut-off value in a small set of candidates comes from vLLM's
[`apply_top_k_top_p_triton`](https://github.com/vllm-project/vllm). The code is written from scratch.
