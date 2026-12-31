# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Map a contiguous slice of a dense parameter to global DCP coordinates."""

from dataclasses import dataclass
from math import prod

import torch


@dataclass(frozen=True)
class Layout:
    """A TP-local vector or matrix in training order.

    Each block occupies consecutive rows in local storage. For gated FC1 the
    two blocks are the gate and up projections of this TP rank. Globally all
    gate rows precede all up rows, regardless of the TP degree.
    """

    shape: tuple[int, ...]
    axis: int | None = None
    rank: int = 0
    size: int = 1
    blocks: int = 1

    def __post_init__(self) -> None:
        if len(self.shape) > 2 or any(n <= 0 for n in self.shape):
            raise ValueError(f"Expected a dense scalar, vector or matrix, got {self.shape}")
        if self.axis is not None and not 0 <= self.axis < len(self.shape):
            raise ValueError(f"Invalid TP axis for {self}")
        if not 0 <= self.rank < self.size or self.blocks < 1:
            raise ValueError(f"Invalid TP layout {self}")
        if self.blocks > 1 and (self.axis != 0 or self.shape[0] % self.blocks):
            raise ValueError(f"Invalid packed rows for {self}")

    @property
    def global_shape(self) -> tuple[int, ...]:
        """Shape of the single unpartitioned checkpoint entry."""
        return tuple(n * self.size if i == self.axis else n for i, n in enumerate(self.shape))

    def regions(self, start: int, stop: int):
        """Yield (global offset, size) in storage order for [start, stop)."""
        if not 0 <= start <= stop <= prod(self.shape):
            raise ValueError(f"Range [{start}, {stop}) outside local shape {self.shape}")
        if start == stop:
            return
        if not self.shape:
            yield (), ()
            return

        rows = self.shape[0] // self.blocks
        width = self.shape[1] if len(self.shape) == 2 else 1
        column_offset = self.rank * width if self.axis == 1 else 0
        for block in range(self.blocks):
            first = block * rows * width
            pos, end = max(start - first, 0), min(stop - first, rows * width)
            row_offset = (block * self.size + self.rank) * rows if self.axis == 0 else 0
            while pos < end:
                row, col = divmod(pos, width)
                # A flat DP cut needs at most a partial first row, a run of
                # complete rows and a partial last row in each block.
                if col or end - pos < width:
                    height, length = 1, min(width - col, end - pos)
                else:
                    height, length = (end - pos) // width, width
                offset = (row_offset + row, column_offset + col)
                yield offset[: len(self.shape)], (height, length)[: len(self.shape)]
                pos += height * length

    def bind(
        self,
        storage: torch.Tensor,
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
        pieces = list(self.regions(start, start + flat.numel()))
        if not pieces:
            raise ValueError("An empty owner must omit the key")
        offsets, sizes = zip(*pieces)
        positions = [tuple(0 for _ in self.shape)]
        if len(pieces) == 1:
            local = flat.view(sizes[0])
        else:
            # Keep the common packed gate/up case zero-copy. For unequal
            # partial rows only the leading and trailing rows need extra space.
            height = sum(s[0] for s in sizes)
            width = max(s[1] for s in sizes) if len(self.shape) == 2 else 1
            shape = (height, width)[: len(self.shape)]
            if prod(shape) == flat.numel():
                local = flat.view(shape)
            else:
                local = flat.new_empty(shape)
            row = cursor = 0
            positions = []
            for size in sizes:
                positions.append((row, 0)[: len(size)])
                if prod(shape) != flat.numel():
                    live = flat.narrow(0, cursor, prod(size)).view(size)
                    staged = local[row : row + size[0], : size[1]]
                    if restore is None:
                        staged.copy_(live)
                    else:
                        restore.append((live, staged))
                cursor += prod(size)
                row += size[0]

        local.global_shape = self.global_shape
        local.global_offsets = offsets
        local.local_offsets = tuple(positions)
        local.local_sizes = sizes
        return local
