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
"""Triton kernel that applies temperature, top-k and top-p to a batch of scores without sorting the vocabulary.

A row is kept above two cut-off values, one for top-k and one for top-p. The kernel finds them by searching: it tries
16 values at once, counts the scores (or sums the probabilities) above each, and narrows the range, until the range
holds no other float. To keep that search cheap, it first copies the few scores that can be kept (the candidates) next
to each other, and searches only those.

With a top-k, the candidates are guessed from the first scores of the row, so the vocabulary is read twice: once to
gather them, once to write the result. When the guess gathers too few, or without a top-k, one more read measures the
row to choose them.

The idea of searching for a cut-off value in a small set of candidates, guessed as if the scores followed a bell
curve, comes from vLLM's `apply_top_k_top_p_triton`.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_candidates(SCORES_ROW, OUT_ROW, temperature, cutoff, VOCAB: tl.constexpr, BLOCK: tl.constexpr):
    """Copies the scores at or above `cutoff` next to each other at the start of the output row. Returns the largest
    score of the row, how many are finite and how many were copied."""
    offsets = tl.arange(0, BLOCK)
    largest = -float("inf")
    num_finite = tl.zeros((), dtype=tl.int32)
    num_candidates = tl.zeros((), dtype=tl.int32)
    for start in range(0, VOCAB, BLOCK):
        in_row = start + offsets < VOCAB
        x = tl.div_rn(tl.load(SCORES_ROW + start + offsets, mask=in_row, other=-float("inf")), temperature)
        largest = tl.maximum(largest, tl.max(x))
        num_finite += tl.sum((x > -float("inf")).to(tl.int32))
        is_candidate = x >= cutoff
        position = num_candidates + tl.cumsum(is_candidate.to(tl.int32), axis=0) - 1
        tl.store(OUT_ROW + tl.where(is_candidate, position, -1), x, mask=is_candidate)
        num_candidates += tl.sum(is_candidate.to(tl.int32))
    return largest, num_finite, num_candidates


@triton.jit
def _sampling_filter_kernel(
    SCORES,
    OUT,
    ROW_STRIDE,
    TEMPERATURE,
    TOP_K,
    TOP_P,
    VOCAB: tl.constexpr,
    FILTER_VALUE: tl.constexpr,
    BLOCK: tl.constexpr,
    PIVOTS: tl.constexpr,
    PIVOT_BLOCK: tl.constexpr,
    MAX_ROUNDS: tl.constexpr,
):
    """One program per row. `OUT` first holds the row's candidates, then the filtered scores."""
    row = tl.program_id(0)
    SCORES_ROW = SCORES + row.to(tl.int64) * ROW_STRIDE
    OUT_ROW = OUT + row.to(tl.int64) * VOCAB
    temperature = tl.load(TEMPERATURE + row)
    top_k = tl.load(TOP_K + row)
    top_p = tl.load(TOP_P + row)
    offsets = tl.arange(0, BLOCK)
    pivot_offsets = tl.arange(0, PIVOT_BLOCK)
    # Where the values tried in a round sit between the two ends of the range
    steps = (tl.arange(0, PIVOTS) + 1).to(tl.float32) / (PIVOTS + 1)

    # The first scores of the row tell roughly how its scores are spread
    in_sample = offsets < VOCAB
    sample = tl.div_rn(tl.load(SCORES_ROW + offsets, mask=in_sample, other=-float("inf")), temperature)
    is_sample_finite = sample > -float("inf")
    sample_size = tl.sum(is_sample_finite.to(tl.float32))
    mean = tl.sum(tl.where(is_sample_finite, sample, 0.0)) / tl.maximum(sample_size, 1.0)
    deviation = tl.where(is_sample_finite, sample - mean, 0.0)
    std = tl.sqrt(tl.sum(deviation * deviation) / tl.maximum(sample_size, 1.0))
    sample_largest = tl.where(sample_size > 0, tl.max(sample), 0.0)

    largest = -float("inf")
    num_finite = tl.zeros((), dtype=tl.int32)
    num_candidates = tl.zeros((), dtype=tl.int32)
    cutoff = -float("inf")
    total_mass = 0.0

    # With a top-k: guess a value with a few times top_k scores above it, as if the scores followed a bell curve
    # (`z` is how many standard deviations above the mean that value is), and gather the scores above it
    is_gathered = 0
    if (top_k < VOCAB) and (sample_size > 1.0) and (std > 0.0):
        tail = tl.minimum(2.0 * top_k.to(tl.float32) / VOCAB, 0.5)
        t = tl.sqrt(-2.0 * tl.log(tail))
        z = t - (2.515517 + 0.802853 * t + 0.010328 * t * t) / (
            1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t
        )
        cutoff = mean + 0.85 * z * std
        largest, num_finite, num_candidates = _gather_candidates(
            SCORES_ROW, OUT_ROW, temperature, cutoff, VOCAB, BLOCK
        )
        if (num_candidates >= top_k) and (top_k < num_finite):
            is_gathered = 1

    # Otherwise: count the scores, and sum the probability, at or above 16 values, then gather the scores above the
    # largest one that surely keeps every score the top-k keeps or, without a top-k, every score the top-p keeps
    is_off = 0
    if is_gathered == 0:
        # Probabilities are relative to `reference`, which has to be close to the largest score: if it turns out
        # not to be, the row is read again
        reference = sample_largest
        low = mean
        high = sample_largest + 0.5 * (sample_largest - mean)
        smallest = float("inf")
        counts = tl.zeros((PIVOTS,), dtype=tl.int32)
        masses = tl.zeros((PIVOTS,), dtype=tl.float32)
        is_measured = 0
        for attempt in range(2):
            if is_measured == 0:
                pivots = low + (high - low) * steps
                largest = -float("inf")
                smallest = float("inf")
                num_finite = tl.zeros((), dtype=tl.int32)
                counts = tl.zeros((PIVOTS,), dtype=tl.int32)
                masses = tl.zeros((PIVOTS,), dtype=tl.float32)
                total_mass = 0.0
                for start in range(0, VOCAB, PIVOT_BLOCK):
                    in_chunk = start + pivot_offsets < VOCAB
                    chunk = tl.div_rn(
                        tl.load(SCORES_ROW + start + pivot_offsets, mask=in_chunk, other=-float("inf")), temperature
                    )
                    is_chunk_finite = chunk > -float("inf")
                    largest = tl.maximum(largest, tl.max(chunk))
                    smallest = tl.minimum(smallest, tl.min(tl.where(is_chunk_finite, chunk, float("inf"))))
                    num_finite += tl.sum(is_chunk_finite.to(tl.int32))
                    chunk_mass = tl.exp(chunk - reference)
                    is_chunk_above = chunk[:, None] >= pivots[None, :]
                    counts += tl.sum(is_chunk_above.to(tl.int32), axis=0)
                    masses += tl.sum(tl.where(is_chunk_above, chunk_mass[:, None], 0.0), axis=0)
                    total_mass += tl.sum(chunk_mass)
                if (num_finite == 0) or (tl.abs(largest - reference) < 60.0):
                    is_measured = 1
                else:
                    reference = largest
                    low = smallest
                    high = largest

        has_top_k = top_k < num_finite
        if (not has_top_k) and (top_p >= 1.0):
            is_off = 1
        if (num_finite > 0) and (is_off == 0):
            pivots = low + (high - low) * steps
            if has_top_k:
                cutoff = tl.max(tl.where(counts >= top_k, pivots, smallest))
            else:
                cutoff = tl.max(tl.where(masses >= top_p * total_mass * 1.001, pivots, smallest))
            largest, num_finite, num_candidates = _gather_candidates(
                SCORES_ROW, OUT_ROW, temperature, cutoff, VOCAB, BLOCK
            )
            total_mass = total_mass * tl.exp(reference - largest)

    # Scores at or above `kth` pass the top-k. Scores above `boundary` pass the top-p, and so do the first
    # `num_boundary` scores equal to it
    kth = -float("inf")
    boundary = -float("inf")
    num_boundary = tl.zeros((), dtype=tl.int32)
    has_top_k = top_k < num_finite
    if (num_finite > 0) and (is_off == 0):
        # Top-k: the k-th largest score is the largest value with at least k candidates at or above it
        kth = cutoff
        if has_top_k:
            low = cutoff
            high = largest + (tl.abs(largest) * 1e-6 + 1e-6)
            rounds = tl.zeros((), dtype=tl.int32)
            searching = 1
            while searching == 1:
                pivots = low + (high - low) * steps
                counts = tl.zeros((PIVOTS,), dtype=tl.int32)
                for start in range(0, num_candidates, PIVOT_BLOCK):
                    is_candidate = start + pivot_offsets < num_candidates
                    x = tl.load(OUT_ROW + start + pivot_offsets, mask=is_candidate, other=-float("inf"))
                    counts += tl.sum((x[:, None] >= pivots[None, :]).to(tl.int32), axis=0)
                new_low = tl.max(tl.where(counts >= top_k, pivots, low))
                new_high = tl.min(tl.where(counts < top_k, pivots, high))
                rounds += 1
                # Stops when no float is left between the two ends
                if ((new_low <= low) and (new_high >= high)) or (rounds >= MAX_ROUNDS):
                    searching = 0
                low = new_low
                high = new_high
            kth = low

        # Top-p: a score is kept if the scores above it hold less than top_p of the probability left by the top-k
        if top_p < 1.0:
            kept_mass = total_mass
            if has_top_k:
                kept_mass = 0.0
                for start in range(0, num_candidates, PIVOT_BLOCK):
                    is_candidate = start + pivot_offsets < num_candidates
                    x = tl.load(OUT_ROW + start + pivot_offsets, mask=is_candidate, other=-float("inf"))
                    kept_mass += tl.sum(tl.where(x >= kth, tl.exp(x - largest), 0.0))
            target = top_p * kept_mass
            low = kth - (tl.abs(kth) * 1e-6 + 1e-6)
            high = largest
            rounds = tl.zeros((), dtype=tl.int32)
            searching = 1
            while searching == 1:
                pivots = low + (high - low) * steps
                masses = tl.zeros((PIVOTS,), dtype=tl.float32)
                for start in range(0, num_candidates, PIVOT_BLOCK):
                    is_candidate = start + pivot_offsets < num_candidates
                    x = tl.load(OUT_ROW + start + pivot_offsets, mask=is_candidate, other=-float("inf"))
                    mass = tl.where(x >= kth, tl.exp(x - largest), 0.0)
                    masses += tl.sum(tl.where(x[:, None] > pivots[None, :], mass[:, None], 0.0), axis=0)
                new_low = tl.max(tl.where(masses >= target, pivots, low))
                new_high = tl.min(tl.where(masses < target, pivots, high))
                rounds += 1
                if ((new_low <= low) and (new_high >= high)) or (rounds >= MAX_ROUNDS):
                    searching = 0
                low = new_low
                high = new_high

            # `boundary` is the smallest score kept. When several scores are equal to it, a sort keeps only as many
            # of them as fit in top_p, so the same number is kept here
            boundary = float("inf")
            for start in range(0, num_candidates, PIVOT_BLOCK):
                is_candidate = start + pivot_offsets < num_candidates
                x = tl.load(OUT_ROW + start + pivot_offsets, mask=is_candidate, other=-float("inf"))
                boundary = tl.minimum(boundary, tl.min(tl.where((x > low) & (x >= kth), x, float("inf"))))
            mass_above = 0.0
            for start in range(0, num_candidates, PIVOT_BLOCK):
                is_candidate = start + pivot_offsets < num_candidates
                x = tl.load(OUT_ROW + start + pivot_offsets, mask=is_candidate, other=-float("inf"))
                mass_above += tl.sum(tl.where(x > boundary, tl.exp(x - largest), 0.0))
            num_boundary = tl.ceil((target - mass_above) / tl.exp(boundary - largest)).to(tl.int32)

    # Last pass: write the scores, filtered. The largest score is always kept
    num_boundary_seen = tl.zeros((), dtype=tl.int32)
    for start in range(0, VOCAB, BLOCK):
        in_row = start + offsets < VOCAB
        x = tl.div_rn(tl.load(SCORES_ROW + start + offsets, mask=in_row, other=-float("inf")), temperature)
        is_boundary = x == boundary
        boundary_rank = num_boundary_seen + tl.cumsum(is_boundary.to(tl.int32), axis=0) - 1
        num_boundary_seen += tl.sum(is_boundary.to(tl.int32))
        is_in_nucleus = (x > boundary) | (is_boundary & (boundary_rank < num_boundary))
        is_kept = ((x >= kth) & is_in_nucleus) | (x >= largest)
        tl.store(OUT_ROW + start + offsets, tl.where(is_kept, x, FILTER_VALUE), mask=in_row)


def filter_scores(
    scores: torch.Tensor, temperature: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor, filter_value: float
) -> torch.Tensor:
    """Returns `scores / temperature` with the scores that the top-k then the top-p remove set to `filter_value`.

    Args:
        scores: float32 tensor of shape [B, V], on a CUDA device.
        temperature: float32 tensor of shape [B].
        top_k: int32 tensor of shape [B]. A value of V or more keeps every score.
        top_p: float32 tensor of shape [B]. A value of 1 or more keeps every score.
    """
    scores = scores.to(dtype=torch.float32).contiguous()
    num_rows, vocab_size = scores.shape
    out = torch.empty((num_rows, vocab_size), dtype=scores.dtype, device=scores.device)
    if num_rows == 0:
        return out
    _sampling_filter_kernel[(num_rows,)](
        scores,
        out,
        scores.stride(0),
        temperature,
        top_k,
        top_p,
        VOCAB=vocab_size,
        FILTER_VALUE=filter_value,
        BLOCK=4096,
        PIVOTS=16,
        PIVOT_BLOCK=1024,
        MAX_ROUNDS=16,
        num_warps=8,
    )
    return out
