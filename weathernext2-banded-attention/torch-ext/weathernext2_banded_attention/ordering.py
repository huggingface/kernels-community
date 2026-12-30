"""Hilbert-curve node order inside each mesh block, so that query tiles touch fewer key tiles.

Reverse Cuthill-McKee keeps the adjacency banded, but 64 consecutive nodes form a thin strip around
the globe whose neighbourhoods barely overlap. Sorting along a Hilbert curve makes them a compact
patch instead. Only the order *inside* a block changes: no node moves to another block, so a block
still reaches only itself and its two neighbours. Faster-WeatherNext applies the same curve to the
whole mesh (https://github.com/Raymondlol/Faster-WeatherNext).
"""

import torch


_BITS = 10  # The curve visits 1024 cells per axis, finer than the mesh spacing.


def _hilbert_index(points: torch.Tensor) -> torch.Tensor:
    """Position along a 3D Hilbert curve of `[n, 3]` points in [-1, 1] (Skilling's algorithm)."""
    cells = 2**_BITS - 1
    x = list(((points.double() + 1) / 2 * cells).round().clamp(0, cells).long().unbind(-1))

    for bit in reversed(range(1, _BITS)):
        low_bits = (1 << bit) - 1
        for axis in range(3):
            is_set = (x[axis] >> bit) & 1 == 1
            swap = torch.where(is_set, 0, (x[0] ^ x[axis]) & low_bits)
            x[0] = torch.where(is_set, x[0] ^ low_bits, x[0] ^ swap)
            x[axis] = x[axis] ^ swap

    x[1] = x[1] ^ x[0]
    x[2] = x[2] ^ x[1]
    flip = torch.zeros_like(x[0])
    for bit in reversed(range(1, _BITS)):
        flip = torch.where((x[2] >> bit) & 1 == 1, flip ^ ((1 << bit) - 1), flip)

    index = torch.zeros_like(x[0])
    for bit in reversed(range(_BITS)):
        for axis in range(3):
            index = (index << 1) | (((x[axis] ^ flip) >> bit) & 1)
    return index


def block_order(spatial_features: torch.Tensor, num_blocks: int, block_size: int) -> torch.Tensor:
    """`[num_blocks, block_size]`: which node of its block each reordered position holds.

    `spatial_features` are the geometry's `[num_nodes, 3]` mesh features: sin(lat), sin(lon), cos(lon).
    """
    sin_lat, sin_lon, cos_lon = spatial_features.double().unbind(-1)
    cos_lat = (1 - sin_lat**2).clamp(min=0).sqrt()
    index = _hilbert_index(torch.stack([cos_lat * cos_lon, cos_lat * sin_lon, sin_lat], dim=-1))

    # Padding rows sort last, so they stay at the end of the last block.
    padded = index.new_full((num_blocks * block_size,), torch.iinfo(index.dtype).max)
    padded[: index.shape[0]] = index
    return padded.view(num_blocks, block_size).argsort(dim=1, stable=True)


def reorder_mask(mask: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """Apply `order` to the rows and columns of a `[num_blocks, block_size, 3 * block_size]` mask."""
    num_blocks, block_size, _ = mask.shape
    reordered = torch.empty_like(mask)
    for block in range(num_blocks):  # one block at a time to bound the temporary copy
        # The first and last block have no neighbour on one side; those columns are all False.
        neighbours = [min(max(block + shift, 0), num_blocks - 1) for shift in (-1, 0, 1)]
        columns = torch.cat([order[source] + i * block_size for i, source in enumerate(neighbours)])
        reordered[block] = mask[block].index_select(0, order[block]).index_select(1, columns)
    return reordered
