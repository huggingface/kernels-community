"""`apply_temperature_top_k_top_p` against a float64 sort.

With equal scores at the end of the nucleus, a sort keeps some of them in an unspecified order, so the tests compare
the number of scores kept in each row and their values, not their positions.
"""

import pytest
import torch

import kernels


if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

sampling = kernels.get_kernel("kernels-community/sampling", version=1)
FILTERED = float("-inf")


def reference(scores, temperature, top_k, top_p):
    """Temperature, top-k then top-p with a float64 sort. Returns which scores are kept."""
    scaled = (scores / temperature[:, None]).double()
    sorted_scores, indices = scaled.sort(-1, descending=True)
    kth = sorted_scores.gather(
        -1, (top_k.clamp(1, scaled.size(-1)) - 1).long()[:, None]
    )
    in_top_k = sorted_scores >= kth
    probs = sorted_scores.masked_fill(~in_top_k, FILTERED).softmax(-1)
    # A top-p of 1 keeps everything, also the scores whose probability rounds to zero
    in_nucleus = ((probs.cumsum(-1) - probs) < top_p[:, None].double()) | (
        top_p[:, None] >= 1
    )
    keep = in_top_k & in_nucleus
    keep[:, 0] = True
    keep = torch.zeros_like(keep).scatter_(-1, indices, keep)
    return keep & (scores > FILTERED)


def settings(num_rows, temperature, top_k, top_p):
    return (
        torch.full((num_rows,), temperature, device="cuda"),
        torch.full((num_rows,), top_k, dtype=torch.int32, device="cuda"),
        torch.full((num_rows,), top_p, device="cuda"),
    )


def check(scores, temperature, top_k, top_p, max_rows_off_by_one=0):
    out = sampling.apply_temperature_top_k_top_p(
        scores, temperature, top_k, top_p, FILTERED
    )
    kept, expected = out > FILTERED, reference(scores, temperature, top_k, top_p)
    # The scores kept are not changed, apart from the temperature
    assert torch.equal(out[kept], (scores / temperature[:, None])[kept])
    difference = (kept.sum(-1) - expected.sum(-1)).abs()
    assert difference.max() <= 1
    assert (difference > 0).sum() <= max_rows_off_by_one
    if max_rows_off_by_one == 0:
        scaled = scores / temperature[:, None]
        kept_values = scaled.masked_fill(~kept, FILTERED).sort(-1).values
        expected_values = scaled.masked_fill(~expected, FILTERED).sort(-1).values
        assert torch.equal(kept_values, expected_values)


@pytest.mark.kernels_ci
@pytest.mark.parametrize(
    "temperature, top_k, top_p",
    [
        (0.7, 20, 0.8),
        (1.0, 50, 1.0),
        (1.3, 1, 0.9),
        (0.7, 100_000, 0.8),
        (1.0, 100_000, 1.0),
        (0.5, 3000, 0.5),
    ],
)
@pytest.mark.parametrize("as_bfloat16", [False, True])
def test_matches_a_sort(temperature, top_k, top_p, as_bfloat16):
    torch.manual_seed(0)
    scores = torch.randn(64, 32000, device="cuda") * 3
    if as_bfloat16:  # as a bfloat16 model gives them: many equal scores
        scores = scores.bfloat16().float()
    check(scores, *settings(64, temperature, top_k, top_p))


@pytest.mark.kernels_ci
def test_large_nucleus():
    """With thousands of tokens kept, float32 rounding may move the end of the nucleus by one token."""
    torch.manual_seed(0)
    scores = torch.randn(64, 151936, device="cuda") * 3
    check(scores, *settings(64, 1.0, 151936, 0.95), max_rows_off_by_one=8)


@pytest.mark.kernels_ci
def test_nearly_flat_scores():
    """Nearly all the vocabulary is kept: sums of 150k probabilities are rounded differently from one round of the
    search to the next, which once left a row with a single token."""
    torch.manual_seed(0)
    for _ in range(3):
        scores = torch.randn(64, 151936, device="cuda") * 0.1
        check(scores, *settings(64, 1.0, 151936, 0.99), max_rows_off_by_one=16)


@pytest.mark.kernels_ci
def test_settings_per_row_and_removed_scores():
    torch.manual_seed(0)
    scores = torch.randn(64, 32000, device="cuda") * 3
    scores[:, ::7] = FILTERED  # already removed, by a grammar for instance
    scores[0] = FILTERED
    temperature = torch.rand(64, device="cuda") + 0.5
    top_k = torch.randint(1, 3000, (64,), dtype=torch.int32, device="cuda")
    top_k[::3] = 32000
    top_p = torch.rand(64, device="cuda") * 0.5 + 0.4
    top_p[::5] = 1.0
    check(scores, temperature, top_k, top_p)


@pytest.mark.kernels_ci
def test_replays_in_a_cuda_graph():
    torch.manual_seed(0)
    scores = torch.randn(32, 32000, device="cuda") * 3
    temperature, top_k, top_p = settings(32, 0.7, 20, 0.8)
    out = torch.empty_like(scores)
    sampling.apply_temperature_top_k_top_p(
        scores, temperature, top_k, top_p, FILTERED
    )  # compiles the kernel
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.copy_(
            sampling.apply_temperature_top_k_top_p(
                scores, temperature, top_k, top_p, FILTERED
            )
        )

    scores.copy_(torch.randn(32, 32000, device="cuda") * 3)
    top_k.fill_(7)
    top_p.fill_(0.5)
    graph.replay()
    assert torch.equal(
        out,
        sampling.apply_temperature_top_k_top_p(
            scores, temperature, top_k, top_p, FILTERED
        ),
    )


@pytest.mark.kernels_ci
@pytest.mark.parametrize(
    "temperature, top_k, top_p", [(0.7, 50, 0.9), (1.0, 20, 1.0), (0.7, 32000, 0.8)]
)
def test_scores_of_a_vocabulary(temperature, top_k, top_p):
    """Scores as a model gives them: far from a bell curve, with a few tokens well above the others and the first
    tokens of the vocabulary scored higher than the rest."""
    torch.manual_seed(0)
    scores = torch.randn(64, 32000, device="cuda") * 2.5
    scores[:, :4096] += 3
    likely = torch.randint(0, 32000, (64, 30), device="cuda")
    scores.scatter_(-1, likely, torch.rand(64, 30, device="cuda") * 12 + 8)
    check(scores, *settings(64, temperature, top_k, top_p))


@pytest.mark.kernels_ci
def test_pick_follows_the_probabilities():
    torch.manual_seed(0)
    row = torch.randn(1, 32000, device="cuda") * 3
    filtered = sampling.apply_temperature_top_k_top_p(
        row.expand(256, -1), *settings(256, 1.0, 20, 0.9), FILTERED
    )
    probs = filtered[0].double().softmax(-1)
    tokens = torch.cat([sampling.random_sample(filtered) for _ in range(200)])
    frequencies = torch.bincount(tokens, minlength=32000).double() / tokens.numel()
    assert (frequencies[probs == 0] == 0).all()
    assert (frequencies - probs).abs().max() < 0.01


@pytest.mark.kernels_ci
def test_pick_returns_the_log_probabilities():
    torch.manual_seed(0)
    scores = torch.randn(256, 151936, device="cuda") * 3
    for filtered in (
        scores,
        sampling.apply_temperature_top_k_top_p(
            scores, *settings(256, 0.7, 50, 0.9), FILTERED
        ),
    ):
        tokens, logprobs = sampling.random_sample(filtered, return_logprobs=True)
        expected = (
            filtered.double()
            .log_softmax(-1)
            .gather(-1, tokens.unsqueeze(-1))
            .squeeze(-1)
        )
        torch.testing.assert_close(logprobs.double(), expected, atol=1e-5, rtol=1e-5)


def test_pick_on_cpu():
    torch.manual_seed(0)
    scores = torch.full((3, 1000), FILTERED)
    scores[0, 7] = scores[1, 999] = scores[2, 0] = 1.0
    tokens, logprobs = sampling.random_sample(scores, return_logprobs=True)
    assert tokens.tolist() == [7, 999, 0]
    assert logprobs.tolist() == [0.0, 0.0, 0.0]
    assert torch.equal(sampling.random_sample(scores), tokens)


@pytest.mark.kernels_ci
def test_pick_only_among_the_scores_left():
    scores = torch.full((4, 151936), FILTERED, device="cuda")
    scores[0, 0] = 1.0
    scores[1, -1] = -3.0
    scores[2, 70000] = 500.0
    scores[3, 5] = scores[3, 150000] = 0.0
    tokens = torch.stack([sampling.random_sample(scores) for _ in range(100)])
    assert tokens[:, :3].unique(dim=0).tolist() == [[0, 151935, 70000]]
    assert tokens[:, 3].unique().tolist() == [5, 150000]


@pytest.mark.kernels_ci
def test_pick_is_seeded_and_replays_in_a_cuda_graph():
    torch.manual_seed(0)
    scores = torch.randn(32, 32000, device="cuda") * 3
    torch.manual_seed(1)
    tokens = sampling.random_sample(scores)
    torch.manual_seed(1)
    assert torch.equal(tokens, sampling.random_sample(scores))

    out = torch.empty_like(tokens)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.copy_(sampling.random_sample(scores))
    scores.fill_(FILTERED)
    scores[:, 123] = 0.0
    graph.replay()
    assert (out == 123).all()
