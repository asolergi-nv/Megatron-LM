# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Map a contiguous slice of a dense parameter to global DCP coordinates."""

from math import prod

import torch


def _tp_axis(param):
    return param.partition_dim if getattr(param, "tensor_model_parallel", False) else None


def global_shape(param, size):
    """Recover the unpartitioned size using the operator's TP metadata."""
    axis = _tp_axis(param)
    return tuple(n * size if i == axis else n for i, n in enumerate(param.shape))


def _regions(param, rank, size, start, stop):
    """Yield (global offset, size) in storage order for [start, stop)."""
    shape = tuple(param.shape)
    axis = _tp_axis(param)
    blocks = getattr(param, "partition_stride", 1) if axis is not None else 1
    if len(shape) > 2 or any(n <= 0 for n in shape):
        raise ValueError(f"Expected a dense scalar, vector or matrix, got {shape}")
    if axis is not None and not 0 <= axis < len(shape):
        raise ValueError(f"Invalid partition axis {axis} for {shape}")
    if blocks < 1 or (blocks > 1 and (axis != 0 or shape[0] % blocks)):
        raise ValueError(f"Invalid partition stride {blocks} for {shape}")
    if not 0 <= start <= stop <= prod(shape):
        raise ValueError(f"Range [{start}, {stop}) outside local shape {shape}")
    if start == stop:
        return
    if not shape:
        yield (), ()
        return

    rows = shape[0] // blocks
    width = shape[1] if len(shape) == 2 else 1
    column_offset = rank * width if axis == 1 else 0
    for block in range(blocks):
        first = block * rows * width
        pos, end = max(start - first, 0), min(stop - first, rows * width)
        row_offset = (block * size + rank) * rows if axis == 0 else 0
        while pos < end:
            row, col = divmod(pos, width)
            # A flat DP cut needs at most a partial first row, a run of
            # complete rows and a partial last row in each block.
            if col or end - pos < width:
                height, length = 1, min(width - col, end - pos)
            else:
                height, length = (end - pos) // width, width
            offset = (row_offset + row, column_offset + col)
            yield offset[: len(shape)], (height, length)[: len(shape)]
            pos += height * length


def checkpoint_view(
    param: torch.Tensor,
    storage: torch.Tensor,
    rank: int,
    size: int,
    start: int = 0,
    *,
    restore: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> torch.Tensor:
    """Attach CheckpointableTensor metadata to a detached view.

    The protocol uses equally ranked local and global coordinates. When
    the first/last rows have unequal lengths, stage only this owner's
    slice. On load, return the live/staged pairs to copy after DCP reads.
    """
    flat = storage.detach().view(-1)
    shape = tuple(param.shape)
    pieces = list(_regions(param, rank, size, start, start + flat.numel()))
    if not pieces:
        raise ValueError("An empty owner must omit the key")
    offsets, sizes = zip(*pieces)
    positions = [tuple(0 for _ in shape)]
    if len(pieces) == 1:
        local = flat.view(sizes[0])
    else:
        # Keep the common packed gate/up case zero-copy. For unequal
        # partial rows only the leading and trailing rows need extra space.
        height = sum(s[0] for s in sizes)
        width = max(s[1] for s in sizes) if len(shape) == 2 else 1
        local_shape = (height, width)[: len(shape)]
        if prod(local_shape) == flat.numel():
            local = flat.view(local_shape)
        else:
            local = flat.new_empty(local_shape)
        row = cursor = 0
        positions = []
        for extent in sizes:
            positions.append((row, 0)[: len(extent)])
            if prod(local_shape) != flat.numel():
                live = flat.narrow(0, cursor, prod(extent)).view(extent)
                staged = local[row : row + extent[0], : extent[1]]
                if restore is None:
                    staged.copy_(live)
                else:
                    restore.append((live, staged))
            cursor += prod(extent)
            row += extent[0]

    local.global_shape = global_shape(param, size)
    local.global_offsets = offsets
    local.local_offsets = tuple(positions)
    local.local_sizes = sizes
    return local
