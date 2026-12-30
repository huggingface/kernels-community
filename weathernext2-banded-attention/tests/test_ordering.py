"""Reordering nodes inside each block must shrink the tile list without changing the output."""

import pytest
import torch

from .test_banded_attention import _StubAttention
from .utils import DEVICE, kernel, prepare_mask, requires_accelerator


block_order = kernel.ordering.block_order
reorder_mask = kernel.ordering.reorder_mask


def sphere_geometry(num_nodes, blocks, block_size, radius=0.35, device="cpu"):
    """Points on a sphere in latitude order, which is banded like the real mesh, and their mask."""
    sin_lat = 1 - 2 * (torch.arange(num_nodes, dtype=torch.float64) + 0.5) / num_nodes
    lon = torch.pi * (1 + 5**0.5) * torch.arange(num_nodes, dtype=torch.float64)
    features = torch.stack([sin_lat, lon.sin(), lon.cos()], dim=-1)
    cos_lat = (1 - sin_lat**2).sqrt()
    points = torch.stack([cos_lat * lon.cos(), cos_lat * lon.sin(), sin_lat], dim=-1)

    adjacency = torch.zeros(blocks * block_size, (blocks + 2) * block_size, dtype=torch.bool)
    adjacency[:num_nodes, block_size : block_size + num_nodes] = torch.cdist(points, points) < radius
    mask = torch.stack(
        [
            adjacency[b * block_size : (b + 1) * block_size, b * block_size : (b + 3) * block_size]
            for b in range(blocks)
        ]
    )
    assert mask.sum() == adjacency.sum(), "the test geometry must be banded"
    return features.float().to(device), mask.to(device)


@pytest.mark.kernels_ci
def test_order_stays_inside_blocks_and_keeps_padding_last():
    num_nodes, blocks, block_size = 1000, 4, 257
    features, _ = sphere_geometry(num_nodes, blocks, block_size)
    order = block_order(features, blocks, block_size)
    assert torch.equal(order.sort(dim=1).values, torch.arange(block_size).expand(blocks, -1))
    padding = blocks * block_size - num_nodes
    assert torch.equal(order[-1, -padding:], torch.arange(block_size - padding, block_size))


@pytest.mark.kernels_ci
def test_reordered_mask_is_the_same_adjacency():
    features, mask = sphere_geometry(1000, 4, 257)
    order = block_order(features, 4, 257)
    reordered = reorder_mask(mask, order)
    for block in range(4):
        for i, source in enumerate(range(block - 1, block + 2)):
            if 0 <= source < 4:
                expected = mask[block, :, i * 257 : (i + 1) * 257][order[block]][:, order[source]]
                assert torch.equal(reordered[block, :, i * 257 : (i + 1) * 257], expected)
    assert reordered.sum() == mask.sum()


@requires_accelerator
@pytest.mark.kernels_ci
def test_reordering_needs_fewer_tiles_and_matches_model_order():
    # Blocks must span many tiles, as on the real meshes, for the node order to matter.
    features, mask = sphere_geometry(4000, 4, 1025, radius=0.5, device=DEVICE)
    plain, reordered = prepare_mask(mask), prepare_mask(mask, features)
    assert reordered.tiles.numel() < 0.7 * plain.tiles.numel()

    torch.manual_seed(7)
    attention = _StubAttention(64, 2).to(DEVICE).eval()
    hidden_states = torch.randn(2, 4, 1025, 64, device=DEVICE)
    with torch.inference_mode():
        expected, _ = attention(hidden_states, plain)
        actual, _ = attention(hidden_states, reordered)
    # Padding rows attend to nothing, and the model drops them.
    expected, actual = (states.flatten(1, 2)[:, :4000] for states in (expected, actual))
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
