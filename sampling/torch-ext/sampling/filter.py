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
"""Triton kernels that apply temperature, top-k and top-p to a batch of scores without sorting the vocabulary, and
that draw the next tokens from what is left.

A row is kept above two cut-off values, one for top-k and one for top-p. They are found by searching: 16 values are
tried at once, the scores (or the probability) above each are counted, and the range is narrowed until it holds no
other float. To keep that search cheap, the few scores that can be kept (the candidates) are first copied next to each
other, and only those are searched.

A row is cut in chunks of 2,048 scores, and the two reads of the vocabulary are done by one program per chunk, so that
a small batch uses the whole GPU too:

1. `_guess_kernel`, one program per row: guesses, from a sample of scores spread over the row, a value above which
   the candidates are.
2. `_gather_kernel`, one program per chunk: copies the candidates of its chunk and measures the chunk.
3. `_search_kernel`, one program per row: checks the guess, searches the candidates for the two cut-off values. When
   the guess gathered too few candidates, it reads the row itself to choose them.
4. `_write_kernel`, one program per chunk: writes the scores, filtered.

The idea of searching for a cut-off value in a small set of candidates comes from vLLM's `apply_top_k_top_p_triton`.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _sample_value_of_rank(
    SAMPLE,
    rank,
    low,
    high,
    SAMPLE_SIZE: tl.constexpr,
    PIVOTS: tl.constexpr,
    PIVOT_BLOCK: tl.constexpr,
):
    """Returns a value with at least `rank` scores of the sample at or above it, close to the largest such value."""
    steps = (tl.arange(0, PIVOTS) + 1).to(tl.float32) / (PIVOTS + 1)
    pivot_offsets = tl.arange(0, PIVOT_BLOCK)
    for _ in range(2):
        pivots = low + (high - low) * steps
        counts = tl.zeros((PIVOTS,), dtype=tl.int32)
        for start in range(0, SAMPLE_SIZE, PIVOT_BLOCK):
            x = tl.load(
                SAMPLE + start + pivot_offsets,
                mask=start + pivot_offsets < SAMPLE_SIZE,
                other=-float("inf"),
            )
            counts += tl.sum((x[:, None] >= pivots[None, :]).to(tl.int32), axis=0)
        new_low = tl.max(tl.where(counts >= rank, pivots, low))
        high = tl.min(tl.where(counts < rank, pivots, high))
        low = new_low
    return low


@triton.jit
def _guess_kernel(
    SCORES,
    OUT,
    ROW_STRIDE,
    TEMPERATURE,
    TOP_K,
    TOP_P,
    GUESS,
    VOCAB: tl.constexpr,
    PIVOTS: tl.constexpr,
    PIVOT_BLOCK: tl.constexpr,
    GUESS_SIZE: tl.constexpr,
    SAMPLE_SIZE: tl.constexpr,
    SAMPLE_STRIDE: tl.constexpr,
):
    """One program per row. Writes to `GUESS` the value above which the candidates are gathered, and the largest
    score and the mean of the sample. The sample is kept at the start of the output row meanwhile."""
    row = tl.program_id(0)
    SCORES_ROW = SCORES + row.to(tl.int64) * ROW_STRIDE
    OUT_ROW = OUT + row.to(tl.int64) * VOCAB
    temperature = tl.load(TEMPERATURE + row)
    top_k = tl.load(TOP_K + row)
    top_p = tl.load(TOP_P + row)

    sample_offsets = tl.arange(0, SAMPLE_SIZE)
    in_sample = sample_offsets * SAMPLE_STRIDE < VOCAB
    sample = tl.div_rn(
        tl.load(
            SCORES_ROW + sample_offsets * SAMPLE_STRIDE,
            mask=in_sample,
            other=-float("inf"),
        ),
        temperature,
    )
    tl.store(OUT_ROW + sample_offsets, sample, mask=sample_offsets < VOCAB)
    is_sample_finite = sample > -float("inf")
    sample_size = tl.sum(is_sample_finite.to(tl.int32))
    mean = tl.sum(tl.where(is_sample_finite, sample, 0.0)) / tl.maximum(sample_size, 1)
    sample_largest = tl.where(sample_size > 0, tl.max(sample), 0.0)
    sample_smallest = tl.where(
        sample_size > 0, tl.min(tl.where(is_sample_finite, sample, float("inf"))), 0.0
    )

    # A value with a few more scores above it than the top-k keeps or, with a top-p alone, with about GUESS_SIZE
    # scores above it: the sample holds one score in SAMPLE_STRIDE of those
    cutoff = float("inf")
    if (top_k < VOCAB) or (top_p < 1.0):
        wanted = (
            tl.where(top_k < VOCAB, top_k, GUESS_SIZE).to(tl.float32) / SAMPLE_STRIDE
        )
        rank = tl.ceil(wanted + 4.0 * tl.sqrt(wanted) + 3.0).to(tl.int32)
        if rank <= sample_size:
            cutoff = _sample_value_of_rank(
                OUT_ROW,
                rank,
                sample_smallest,
                sample_largest,
                min(SAMPLE_SIZE, VOCAB),
                PIVOTS,
                PIVOT_BLOCK,
            )
    tl.store(GUESS + row * 3, cutoff)
    tl.store(GUESS + row * 3 + 1, sample_largest)
    tl.store(GUESS + row * 3 + 2, mean)


@triton.jit
def _gather_kernel(
    SCORES,
    OUT,
    ROW_STRIDE,
    TEMPERATURE,
    TOP_K,
    GUESS,
    CHUNK_STATS,
    CHUNK_COUNTS,
    VOCAB: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
):
    """One program per chunk of a row. Copies the candidates of the chunk next to each other at the start of the chunk
    in the output row. Writes the largest score of the chunk, its probability and the one of its candidates (both
    relative to the largest score of the sample) to `CHUNK_STATS`, and how many scores are candidates and how many
    are finite to `CHUNK_COUNTS`."""
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    offsets = chunk * BLOCK + tl.arange(0, BLOCK)
    temperature = tl.load(TEMPERATURE + row)
    cutoff = tl.load(GUESS + row * 3)
    reference = tl.load(GUESS + row * 3 + 1)
    x = tl.div_rn(
        tl.load(
            SCORES + row.to(tl.int64) * ROW_STRIDE + offsets,
            mask=offsets < VOCAB,
            other=-float("inf"),
        ),
        temperature,
    )
    is_candidate = x >= cutoff
    position = chunk * BLOCK + tl.cumsum(is_candidate.to(tl.int32), axis=0) - 1
    tl.store(OUT + row.to(tl.int64) * VOCAB + position, x, mask=is_candidate)
    # The probabilities are only used to check the guess of a top-p alone
    total_mass = 0.0
    candidate_mass = 0.0
    if tl.load(TOP_K + row) >= VOCAB:
        mass = tl.exp(x - reference)
        total_mass = tl.sum(mass)
        candidate_mass = tl.sum(tl.where(is_candidate, mass, 0.0))

    STATS_ROW = CHUNK_STATS + row.to(tl.int64) * (3 * NUM_CHUNKS) + chunk
    tl.store(STATS_ROW, tl.max(x))
    tl.store(STATS_ROW + NUM_CHUNKS, total_mass)
    tl.store(STATS_ROW + 2 * NUM_CHUNKS, candidate_mass)
    COUNTS_ROW = CHUNK_COUNTS + row.to(tl.int64) * (2 * NUM_CHUNKS) + chunk
    tl.store(COUNTS_ROW, tl.sum(is_candidate.to(tl.int32)))
    tl.store(COUNTS_ROW + NUM_CHUNKS, tl.sum((x > -float("inf")).to(tl.int32)))


@triton.jit
def _search_kernel(
    SCORES,
    OUT,
    CHUNK_IDS,
    ROW_STRIDE,
    TEMPERATURE,
    TOP_K,
    TOP_P,
    GUESS,
    CHUNK_STATS,
    CHUNK_COUNTS,
    CUTS,
    TIES,
    VOCAB: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    CHUNKS_POW2: tl.constexpr,
    PIVOTS: tl.constexpr,
    PIVOT_BLOCK: tl.constexpr,
    MAX_ROUNDS: tl.constexpr,
):
    """One program per row. Writes to `CUTS` the k-th largest score, the smallest score the top-p keeps (`boundary`)
    and the largest score, and to `TIES` which of the scores equal to `boundary` are kept: the ones in the chunks
    before `tie_chunk`, and the first `tie_rank` ones of that chunk.

    The candidates are moved to the start of the output row, with the chunk each one comes from in `CHUNK_IDS`."""
    row = tl.program_id(0)
    SCORES_ROW = SCORES + row.to(tl.int64) * ROW_STRIDE
    OUT_ROW = OUT + row.to(tl.int64) * VOCAB
    IDS_ROW = CHUNK_IDS + row.to(tl.int64) * VOCAB
    STATS_ROW = CHUNK_STATS + row.to(tl.int64) * (3 * NUM_CHUNKS)
    COUNTS_ROW = CHUNK_COUNTS + row.to(tl.int64) * (2 * NUM_CHUNKS)
    temperature = tl.load(TEMPERATURE + row)
    top_k = tl.load(TOP_K + row)
    top_p = tl.load(TOP_P + row)
    cutoff = tl.load(GUESS + row * 3)
    reference = tl.load(GUESS + row * 3 + 1)
    mean = tl.load(GUESS + row * 3 + 2)
    offsets = tl.arange(0, BLOCK)
    pivot_offsets = tl.arange(0, PIVOT_BLOCK)
    # Where the values tried in a round sit between the two ends of the range
    steps = (tl.arange(0, PIVOTS) + 1).to(tl.float32) / (PIVOTS + 1)

    # What the chunks measured, summed over the row
    chunks = tl.arange(0, CHUNKS_POW2)
    is_chunk = chunks < NUM_CHUNKS
    largest = tl.max(tl.load(STATS_ROW + chunks, mask=is_chunk, other=-float("inf")))
    total_mass = tl.sum(
        tl.load(STATS_ROW + NUM_CHUNKS + chunks, mask=is_chunk, other=0.0)
    )
    candidate_mass = tl.sum(
        tl.load(STATS_ROW + 2 * NUM_CHUNKS + chunks, mask=is_chunk, other=0.0)
    )
    num_candidates = tl.sum(tl.load(COUNTS_ROW + chunks, mask=is_chunk, other=0))
    num_finite = tl.sum(
        tl.load(COUNTS_ROW + NUM_CHUNKS + chunks, mask=is_chunk, other=0)
    )

    has_top_k = top_k < num_finite
    is_off = 0
    if (num_finite == 0) or ((not has_top_k) and (top_p >= 1.0)):
        is_off = 1

    # Scores at or above `kth` pass the top-k. Scores above `boundary` pass the top-p, and so do some of the scores
    # equal to it
    kth = -float("inf")
    boundary = -float("inf")
    tie_chunk = tl.zeros((), dtype=tl.int32) - 1
    tie_rank = tl.zeros((), dtype=tl.int32)
    if is_off == 0:
        # The guess holds if the top-k, or the top_p of the probability, is among the candidates
        is_gathered = 0
        if has_top_k:
            if num_candidates >= top_k:
                is_gathered = 1
        elif (
            (total_mass > 0.0)
            and (tl.abs(largest - reference) < 60.0)
            and (candidate_mass >= top_p * total_mass * 1.001)
        ):
            is_gathered = 1
            total_mass = total_mass * tl.exp(reference - largest)

        if is_gathered == 1:
            # Move the candidates of each chunk next to each other
            num_moved = tl.zeros((), dtype=tl.int32)
            for chunk in range(NUM_CHUNKS):
                num_in_chunk = tl.load(COUNTS_ROW + chunk)
                for start in range(0, num_in_chunk, PIVOT_BLOCK):
                    is_moved = start + pivot_offsets < num_in_chunk
                    x = tl.load(
                        OUT_ROW + chunk * BLOCK + start + pivot_offsets,
                        mask=is_moved,
                        other=0.0,
                    )
                    tl.store(OUT_ROW + num_moved + pivot_offsets, x, mask=is_moved)
                    tl.store(
                        IDS_ROW + num_moved + pivot_offsets,
                        (pivot_offsets * 0 + chunk).to(tl.int16),
                        mask=is_moved,
                    )
                    num_moved += tl.minimum(num_in_chunk - start, PIVOT_BLOCK)
        else:
            # Count the scores, and sum the probability, at or above 16 values, then gather the scores above the
            # largest one that surely keeps every score the top-k keeps or, without a top-k, every score the top-p
            # keeps
            pivots = mean + (largest - mean) * steps
            smallest = float("inf")
            counts = tl.zeros((PIVOTS,), dtype=tl.int32)
            masses = tl.zeros((PIVOTS,), dtype=tl.float32)
            total_mass = 0.0
            for start in range(0, VOCAB, PIVOT_BLOCK):
                in_row = start + pivot_offsets < VOCAB
                x = tl.div_rn(
                    tl.load(
                        SCORES_ROW + start + pivot_offsets,
                        mask=in_row,
                        other=-float("inf"),
                    ),
                    temperature,
                )
                smallest = tl.minimum(
                    smallest, tl.min(tl.where(x > -float("inf"), x, float("inf")))
                )
                mass = tl.exp(x - largest)
                is_above = x[:, None] >= pivots[None, :]
                counts += tl.sum(is_above.to(tl.int32), axis=0)
                masses += tl.sum(tl.where(is_above, mass[:, None], 0.0), axis=0)
                total_mass += tl.sum(mass)
            if has_top_k:
                cutoff = tl.max(tl.where(counts >= top_k, pivots, smallest))
            else:
                cutoff = tl.max(
                    tl.where(masses >= top_p * total_mass * 1.001, pivots, smallest)
                )
            num_candidates = tl.zeros((), dtype=tl.int32)
            for start in range(0, VOCAB, BLOCK):
                x = tl.div_rn(
                    tl.load(
                        SCORES_ROW + start + offsets,
                        mask=start + offsets < VOCAB,
                        other=-float("inf"),
                    ),
                    temperature,
                )
                is_candidate = x >= cutoff
                position = (
                    num_candidates + tl.cumsum(is_candidate.to(tl.int32), axis=0) - 1
                )
                tl.store(OUT_ROW + position, x, mask=is_candidate)
                tl.store(
                    IDS_ROW + position,
                    (offsets * 0 + start // BLOCK).to(tl.int16),
                    mask=is_candidate,
                )
                num_candidates += tl.sum(is_candidate.to(tl.int32))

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
                    x = tl.load(
                        OUT_ROW + start + pivot_offsets,
                        mask=is_candidate,
                        other=-float("inf"),
                    )
                    counts += tl.sum(
                        (x[:, None] >= pivots[None, :]).to(tl.int32), axis=0
                    )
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
                    x = tl.load(
                        OUT_ROW + start + pivot_offsets,
                        mask=is_candidate,
                        other=-float("inf"),
                    )
                    kept_mass += tl.sum(tl.where(x >= kth, tl.exp(x - largest), 0.0))
            target = top_p * kept_mass
            low = kth - (tl.abs(kth) * 1e-6 + 1e-6)
            high = largest
            # After each round, only the candidates between the two ends are kept: `mass_above` is the probability
            # of the ones above `high`
            mass_above = 0.0
            rounds = tl.zeros((), dtype=tl.int32)
            searching = 1
            while searching == 1:
                pivots = low + (high - low) * steps
                masses = tl.zeros((PIVOTS,), dtype=tl.float32)
                for start in range(0, num_candidates, PIVOT_BLOCK):
                    is_candidate = start + pivot_offsets < num_candidates
                    x = tl.load(
                        OUT_ROW + start + pivot_offsets,
                        mask=is_candidate,
                        other=-float("inf"),
                    )
                    mass = tl.where(x >= kth, tl.exp(x - largest), 0.0)
                    masses += tl.sum(
                        tl.where(x[:, None] > pivots[None, :], mass[:, None], 0.0),
                        axis=0,
                    )
                masses += mass_above
                new_low = tl.max(tl.where(masses >= target, pivots, low))
                new_high = tl.min(tl.where(masses < target, pivots, high))
                rounds += 1
                if ((new_low <= low) and (new_high >= high)) or (rounds >= MAX_ROUNDS):
                    searching = 0
                low = new_low
                num_between = tl.zeros((), dtype=tl.int32)
                for start in range(0, num_candidates, PIVOT_BLOCK):
                    is_candidate = start + pivot_offsets < num_candidates
                    x = tl.load(
                        OUT_ROW + start + pivot_offsets,
                        mask=is_candidate,
                        other=-float("inf"),
                    )
                    chunk_ids = tl.load(
                        IDS_ROW + start + pivot_offsets, mask=is_candidate, other=0
                    )
                    is_between = (x > low) & (x <= new_high) & (x >= kth)
                    position = (
                        num_between + tl.cumsum(is_between.to(tl.int32), axis=0) - 1
                    )
                    tl.store(OUT_ROW + position, x, mask=is_between)
                    tl.store(IDS_ROW + position, chunk_ids, mask=is_between)
                    num_between += tl.sum(is_between.to(tl.int32))
                if num_between > 0:
                    mass_above = tl.max(tl.where(masses < target, masses, mass_above))
                    high = new_high
                    num_candidates = num_between
                else:
                    # The sums of two rounds are not rounded the same way, which can leave no candidate between the
                    # two ends: the candidates are left as they are, and the smallest one above `low` is the boundary
                    searching = 0

            # `boundary` is the smallest score kept. When several scores are equal to it, a sort keeps only as many
            # of them as fit in top_p, so the same number is kept here, in the order of the row
            boundary = float("inf")
            for start in range(0, num_candidates, PIVOT_BLOCK):
                is_candidate = start + pivot_offsets < num_candidates
                x = tl.load(
                    OUT_ROW + start + pivot_offsets,
                    mask=is_candidate,
                    other=float("inf"),
                )
                boundary = tl.minimum(
                    boundary, tl.min(tl.where((x > low) & (x >= kth), x, float("inf")))
                )
            num_ties = tl.zeros((), dtype=tl.int32)
            for start in range(0, num_candidates, PIVOT_BLOCK):
                is_candidate = start + pivot_offsets < num_candidates
                x = tl.load(
                    OUT_ROW + start + pivot_offsets,
                    mask=is_candidate,
                    other=-float("inf"),
                )
                mass_above += tl.sum(tl.where(x > boundary, tl.exp(x - largest), 0.0))
                num_ties += tl.sum((x == boundary).to(tl.int32))
            num_kept_ties = tl.ceil(
                (target - mass_above) / tl.exp(boundary - largest)
            ).to(tl.int32)
            if num_kept_ties >= num_ties:
                tie_chunk = tie_chunk + 1 + NUM_CHUNKS
            elif num_kept_ties >= 1:
                # The chunk of the last tie kept, then how many ties of that chunk are kept
                num_seen = tl.zeros((), dtype=tl.int32)
                for start in range(0, num_candidates, PIVOT_BLOCK):
                    is_candidate = start + pivot_offsets < num_candidates
                    x = tl.load(
                        OUT_ROW + start + pivot_offsets,
                        mask=is_candidate,
                        other=-float("inf"),
                    )
                    chunk_ids = tl.load(
                        IDS_ROW + start + pivot_offsets, mask=is_candidate, other=0
                    ).to(tl.int32)
                    is_tie = x == boundary
                    rank = num_seen + tl.cumsum(is_tie.to(tl.int32), axis=0)
                    tie_chunk = tl.maximum(
                        tie_chunk,
                        tl.max(
                            tl.where(is_tie & (rank == num_kept_ties), chunk_ids, -1)
                        ),
                    )
                    num_seen += tl.sum(is_tie.to(tl.int32))
                num_seen = tl.zeros((), dtype=tl.int32)
                for start in range(0, num_candidates, PIVOT_BLOCK):
                    is_candidate = start + pivot_offsets < num_candidates
                    x = tl.load(
                        OUT_ROW + start + pivot_offsets,
                        mask=is_candidate,
                        other=-float("inf"),
                    )
                    chunk_ids = tl.load(
                        IDS_ROW + start + pivot_offsets, mask=is_candidate, other=0
                    ).to(tl.int32)
                    is_tie = x == boundary
                    rank = num_seen + tl.cumsum(is_tie.to(tl.int32), axis=0)
                    tie_rank += tl.sum(
                        (
                            is_tie & (chunk_ids == tie_chunk) & (rank <= num_kept_ties)
                        ).to(tl.int32)
                    )
                    num_seen += tl.sum(is_tie.to(tl.int32))

    tl.store(CUTS + row * 3, kth)
    tl.store(CUTS + row * 3 + 1, boundary)
    tl.store(CUTS + row * 3 + 2, largest)
    tl.store(TIES + row * 2, tie_chunk)
    tl.store(TIES + row * 2 + 1, tie_rank)


@triton.jit
def _write_kernel(
    SCORES,
    OUT,
    ROW_STRIDE,
    TEMPERATURE,
    CUTS,
    TIES,
    VOCAB: tl.constexpr,
    FILTER_VALUE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per chunk of a row. Writes the scores of the chunk, filtered. The largest score is always kept."""
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    offsets = chunk * BLOCK + tl.arange(0, BLOCK)
    in_row = offsets < VOCAB
    temperature = tl.load(TEMPERATURE + row)
    kth = tl.load(CUTS + row * 3)
    boundary = tl.load(CUTS + row * 3 + 1)
    largest = tl.load(CUTS + row * 3 + 2)
    tie_chunk = tl.load(TIES + row * 2)
    tie_rank = tl.load(TIES + row * 2 + 1)
    x = tl.div_rn(
        tl.load(
            SCORES + row.to(tl.int64) * ROW_STRIDE + offsets,
            mask=in_row,
            other=-float("inf"),
        ),
        temperature,
    )
    is_tie = x == boundary
    is_tie_kept = (chunk < tie_chunk) | (
        (chunk == tie_chunk) & (tl.cumsum(is_tie.to(tl.int32), axis=0) <= tie_rank)
    )
    is_in_nucleus = (x > boundary) | (is_tie & is_tie_kept)
    is_kept = ((x >= kth) & is_in_nucleus) | (x >= largest)
    tl.store(
        OUT + row.to(tl.int64) * VOCAB + offsets,
        tl.where(is_kept, x, FILTER_VALUE),
        mask=in_row,
    )


def filter_scores(
    scores: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    filter_value: float,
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
    device = scores.device
    out = torch.empty((num_rows, vocab_size), dtype=scores.dtype, device=device)
    if num_rows == 0:
        return out
    block, pivots, pivot_block, sample_size = 2048, 16, 1024, 4096
    num_chunks = (vocab_size + block - 1) // block
    guess = torch.empty((num_rows, 3), dtype=torch.float32, device=device)
    chunk_stats = torch.empty(
        (num_rows, 3, num_chunks), dtype=torch.float32, device=device
    )
    chunk_counts = torch.empty(
        (num_rows, 2, num_chunks), dtype=torch.int32, device=device
    )
    chunk_ids = torch.empty((num_rows, vocab_size), dtype=torch.int16, device=device)
    cuts = torch.empty((num_rows, 3), dtype=torch.float32, device=device)
    ties = torch.empty((num_rows, 2), dtype=torch.int32, device=device)
    row_stride = scores.stride(0)

    _guess_kernel[(num_rows,)](
        scores,
        out,
        row_stride,
        temperature,
        top_k,
        top_p,
        guess,
        VOCAB=vocab_size,
        PIVOTS=pivots,
        PIVOT_BLOCK=pivot_block,
        GUESS_SIZE=16384,
        SAMPLE_SIZE=sample_size,
        SAMPLE_STRIDE=max(1, vocab_size // sample_size),
        num_warps=8,
    )
    _gather_kernel[(num_rows, num_chunks)](
        scores,
        out,
        row_stride,
        temperature,
        top_k,
        guess,
        chunk_stats,
        chunk_counts,
        VOCAB=vocab_size,
        BLOCK=block,
        NUM_CHUNKS=num_chunks,
        num_warps=4,
    )
    _search_kernel[(num_rows,)](
        scores,
        out,
        chunk_ids,
        row_stride,
        temperature,
        top_k,
        top_p,
        guess,
        chunk_stats,
        chunk_counts,
        cuts,
        ties,
        VOCAB=vocab_size,
        BLOCK=block,
        NUM_CHUNKS=num_chunks,
        CHUNKS_POW2=triton.next_power_of_2(num_chunks),
        PIVOTS=pivots,
        PIVOT_BLOCK=pivot_block,
        MAX_ROUNDS=16,
        num_warps=8,
    )
    _write_kernel[(num_rows, num_chunks)](
        scores,
        out,
        row_stride,
        temperature,
        cuts,
        ties,
        VOCAB=vocab_size,
        FILTER_VALUE=filter_value,
        BLOCK=block,
        num_warps=4,
    )
    return out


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


def pick_tokens(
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
