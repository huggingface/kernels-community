---
library_name: kernels
license: apache-2.0
tags:
  - kernel
---

## sampling

Temperature, top-k and top-p on a batch of next-token scores, in one Triton kernel that never sorts the vocabulary.
Each row has its own settings, and there is no limit on the top-k or on the size of the top-p nucleus.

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
next_tokens = torch.multinomial(filtered.softmax(-1), 1)
```

`filter_scores` returns `scores / temperature` with the scores removed by the top-k, then by the top-p, set to the
last argument. It can be recorded in a CUDA graph: nothing in it depends on the data on the Python side.

## Correctness

The kernel keeps what `TemperatureLogitsWarper`, `TopKLogitsWarper` and `TopPLogitsWarper` of `transformers` keep,
with two differences:

- Among scores equal to the last one kept by the top-p, which are common with bfloat16 logits, it keeps the same
  number as a sort does, starting from the lowest token index, where a sort picks in an unspecified order.
- For a nucleus of thousands of tokens, float32 rounding can move the end of the nucleus by one token (3e-7 in
  probability at most in our runs) against a float64 sort.

## Benchmarks

Filtering 256 rows of 151,936 float32 scores on one H100 (Triton 3.7.1, PyTorch 2.13), in ms:

| settings | this kernel | vLLM `apply_top_k_top_p_triton` | one `torch.sort` |
|---|---|---|---|
| top-k 20 + top-p 0.8 | 0.30 | 0.42 | 5.4 |
| top-k 50 | 0.28 | 0.40 | 5.4 |
| top-k 1000 + top-p 0.95 | 0.40 | 0.46 | 5.4 |
| top-p 0.8 (about 2,500 tokens kept) | 0.85 | 0.61 | 5.4 |
| top-p 0.95 (about 13,600 tokens kept) | 1.19 | 0.86 | 5.4 |

With a top-k the vocabulary is read twice. Without one it is read three times, and small batches are not split over
several programs as vLLM does, so vLLM's kernel is faster there (0.2 to 0.3 ms against 0.5 to 0.8 ms for 1 to 32
rows).

## Credits

The idea of searching for a cut-off value in a small set of candidates, guessed as if the scores followed a bell
curve, comes from vLLM's [`apply_top_k_top_p_triton`](https://github.com/vllm-project/vllm). The code is written
from scratch.
