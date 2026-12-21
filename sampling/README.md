---
library_name: kernels
license: apache-2.0
tags:
  - kernel
---

## sampling

Temperature, top-k and top-p on a batch of next-token scores, in one Triton kernel that never sorts the vocabulary,
and a second kernel that draws the next tokens from what is left. Each row has its own settings, and there is no
limit on the top-k or on the size of the top-p nucleus.

Sorting 150k scores per row to keep a few dozen of them is most of the cost of sampling in a batched generation
loop. This kernel instead searches for the two cut-off values of a row (the k-th largest score, and the score where
the nucleus ends) in a small set of candidate scores that it first copies next to each other.

## Usage

```python
import torch
from kernels import get_kernel

sampling = get_kernel("kernels-community/sampling", version=1)

scores = torch.randn(256, 151936, device="cuda")  # [rows, vocabulary], float32
temperature = torch.full((256,), 0.7, device="cuda")
top_k = torch.full((256,), 50, dtype=torch.int32, device="cuda")  # the vocabulary size or more turns it off
top_p = torch.full((256,), 0.9, device="cuda")  # 1 or more turns it off

filtered = sampling.filter_scores(scores, temperature, top_k, top_p, float("-inf"))
next_tokens = sampling.pick_tokens(filtered)  # [rows], int64
# or, with the log probability of each token:
next_tokens, logprobs = sampling.pick_tokens(filtered, return_logprobs=True)
```

`filter_scores` returns `scores / temperature` with the scores removed by the top-k, then by the top-p, set to the
last argument. `pick_tokens` draws one token per row with the probabilities `softmax(scores)`, in one read of the
vocabulary instead of a softmax and a `torch.multinomial` over it. It works on any scores, filtered by this kernel or
not, and follows `torch.manual_seed`. Scores that are not on CUDA go through a softmax and `torch.multinomial`. Both can be recorded in a CUDA graph: nothing in them depends on the data on the
Python side.

## Correctness

The kernel keeps what `TemperatureLogitsWarper`, `TopKLogitsWarper` and `TopPLogitsWarper` of `transformers` keep,
with two differences:

- Among scores equal to the last one kept by the top-p, which are common with bfloat16 logits, it keeps the same
  number as a sort does, starting from the lowest token index, where a sort picks in an unspecified order.
- For a nucleus of thousands of tokens, float32 rounding can move the end of the nucleus by one token (3e-7 in
  probability at most in our runs) against a float64 sort.

## Benchmarks

151,936 float32 scores per row on one H100 (Triton 3.7.1, PyTorch 2.13), in ms. The scores are the logits of
Qwen2.5-0.5B on positions of a text: real logits are far from a bell curve, and timings on random scores do not carry
over.

| rows | settings | `filter_scores` | vLLM `apply_top_k_top_p_triton` | one `torch.sort` |
|---|---|---|---|---|
| 256 | temperature 0.7 + top-k 50 + top-p 0.9 | 0.34 | 0.42 | 5.2 |
| 256 | top-k 20 | 0.32 | 0.40 | 5.2 |
| 256 | top-k 1000 + top-p 0.95 | 0.37 | 1.42 | 5.2 |
| 256 | temperature 0.7 + top-p 0.8 | 0.45 | 0.46 | 5.2 |
| 256 | top-p 0.95 (290 tokens kept on average, up to 9,975) | 0.45 | 0.55 | 5.2 |
| 32 | temperature 0.7 + top-k 50 + top-p 0.9 | 0.11 | 0.22 | 0.96 |
| 32 | top-p 0.95 | 0.16 | 0.24 | 0.96 |
| 1 | temperature 0.7 + top-k 50 + top-p 0.9 | 0.11 | 0.23 | 0.17 |
| 1 | top-p 0.95 | 0.13 | 0.19 | 0.17 |

`pick_tokens` takes 0.06 ms, against 0.69 ms for a softmax and a `torch.multinomial` on 256 rows.

These are timings of eager calls, which launch four small kernels for `filter_scores` and two for `pick_tokens`.
Recorded in a CUDA graph, the two together take 0.40 ms for 256 rows, 0.11 ms for 32 rows and 0.07 ms for one row
(temperature 0.7 + top-k 50 + top-p 0.9).

The vocabulary is read twice when the guess of the candidates holds, which it does with a top-k and for a top-p
that keeps up to about ten thousand tokens. A wider nucleus needs two more reads (1.7 ms for 48,000 tokens kept).

## Credits

The idea of searching for a cut-off value in a small set of candidates comes from vLLM's [`apply_top_k_top_p_triton`](https://github.com/vllm-project/vllm). The code is written
from scratch.
