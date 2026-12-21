# Copyright 2026 The HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Triton kernels that draw the next token of each row of a batch of scores, in one read of the vocabulary: a row
is cut in chunks, a chunk is drawn with a chance equal to its share of the probability, then a token in it."""

import torch
import triton
import triton.language as tl


@triton.jit
def _chunk_mass_kernel(
    SCORES,
    ROW_STRIDE,
    CHUNK_STATS,
    VOCAB: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
):
    """One program per chunk of a row. Writes the largest score of the chunk and its probability relative to it."""
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    offsets = chunk * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(
        SCORES + row.to(tl.int64) * ROW_STRIDE + offsets,
        mask=offsets < VOCAB,
        other=-float("inf"),
    )
    largest = tl.max(x)
    STATS_ROW = CHUNK_STATS + row.to(tl.int64) * (2 * NUM_CHUNKS) + chunk
    tl.store(STATS_ROW, largest)
    tl.store(
        STATS_ROW + NUM_CHUNKS,
        tl.sum(tl.where(x > -float("inf"), tl.exp(x - largest), 0.0)),
    )


@triton.jit
def _pick_kernel(
    SCORES,
    ROW_STRIDE,
    CHUNK_STATS,
    UNIFORMS,
    TOKENS,
    LOGPROBS,
    VOCAB: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    CHUNKS_POW2: tl.constexpr,
):
    """One program per row. Picks a chunk with a chance equal to its share of the probability, then a token in it.
    Also writes the log probability of that token."""
    row = tl.program_id(0)
    STATS_ROW = CHUNK_STATS + row.to(tl.int64) * (2 * NUM_CHUNKS)
    chunks = tl.arange(0, CHUNKS_POW2)
    is_chunk = chunks < NUM_CHUNKS
    chunk_largest = tl.load(STATS_ROW + chunks, mask=is_chunk, other=-float("inf"))
    chunk_mass = tl.load(STATS_ROW + NUM_CHUNKS + chunks, mask=is_chunk, other=0.0)
    largest = tl.max(chunk_largest)
    chunk_mass = tl.where(
        chunk_largest > -float("inf"), chunk_mass * tl.exp(chunk_largest - largest), 0.0
    )
    total_mass = tl.sum(chunk_mass)
    target = tl.load(UNIFORMS + row * 2) * total_mass
    chunk = tl.sum((tl.cumsum(chunk_mass, axis=0) <= target).to(tl.int32))
    # Rounding can put the target at the very end: stay on a chunk, then on a score, that is left
    chunk = tl.minimum(chunk, tl.max(tl.where(chunk_mass > 0.0, chunks, 0)))

    offsets = tl.arange(0, BLOCK)
    x = tl.load(
        SCORES + row.to(tl.int64) * ROW_STRIDE + chunk * BLOCK + offsets,
        mask=chunk * BLOCK + offsets < VOCAB,
        other=-float("inf"),
    )
    mass = tl.where(x > -float("inf"), tl.exp(x - largest), 0.0)
    target = tl.load(UNIFORMS + row * 2 + 1) * tl.sum(mass)
    position = tl.sum((tl.cumsum(mass, axis=0) <= target).to(tl.int32))
    position = tl.minimum(position, tl.max(tl.where(mass > 0.0, offsets, 0)))
    tl.store(TOKENS + row, (chunk * BLOCK + position).to(tl.int64))
    picked_score = tl.max(tl.where(offsets == position, x, -float("inf")))
    tl.store(LOGPROBS + row, picked_score - largest - tl.log(total_mass))


def random_sample(
    scores: torch.Tensor,
    generator: torch.Generator | None = None,
    return_logprobs: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Draws one token per row with the probabilities `softmax(scores)`, without computing them over the vocabulary.

    Args:
        scores: float32 tensor of shape [B, V], on a CUDA device. Scores at `-inf` are never drawn.
        return_logprobs: also return the log probability of each token, `log_softmax(scores)` at that token.

    Returns:
        The tokens, an int64 tensor of shape [B]. With `return_logprobs`, a tuple of the tokens and of their log
        probabilities, a float32 tensor of shape [B].
    """
    if not scores.is_cuda:
        # The kernels only run on CUDA: same result with PyTorch on the other devices
        probs = scores.softmax(dim=-1)
        tokens = torch.multinomial(probs, num_samples=1, generator=generator)
        logprobs = probs.gather(dim=-1, index=tokens).log().squeeze(-1)
        return (tokens.squeeze(-1), logprobs) if return_logprobs else tokens.squeeze(-1)
    scores = scores.to(dtype=torch.float32).contiguous()
    num_rows, vocab_size = scores.shape
    tokens = torch.empty((num_rows,), dtype=torch.int64, device=scores.device)
    logprobs = torch.empty((num_rows,), dtype=torch.float32, device=scores.device)
    if num_rows == 0:
        return (tokens, logprobs) if return_logprobs else tokens
    block = 2048
    num_chunks = (vocab_size + block - 1) // block
    chunk_stats = torch.empty(
        (num_rows, 2, num_chunks), dtype=torch.float32, device=scores.device
    )
    uniforms = torch.rand((num_rows, 2), device=scores.device, generator=generator)
    _chunk_mass_kernel[(num_rows, num_chunks)](
        scores,
        scores.stride(0),
        chunk_stats,
        VOCAB=vocab_size,
        BLOCK=block,
        NUM_CHUNKS=num_chunks,
        num_warps=4,
    )
    _pick_kernel[(num_rows,)](
        scores,
        scores.stride(0),
        chunk_stats,
        uniforms,
        tokens,
        logprobs,
        VOCAB=vocab_size,
        BLOCK=block,
        NUM_CHUNKS=num_chunks,
        CHUNKS_POW2=triton.next_power_of_2(num_chunks),
        num_warps=8,
    )
    return (tokens, logprobs) if return_logprobs else tokens
