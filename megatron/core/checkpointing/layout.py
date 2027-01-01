# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Map a contiguous slice of a dense parameter to global DCP coordinates."""

from dataclasses import dataclass
from math import prod

import torch


@dataclass(frozen=True)
class Weight:
    """A logical name and TP layout shared by the master and both moments."""

    name: str
    tp_rank: int
    tp_size: int
    primary: bool


def _global_name(module, name: str) -> str:
    if not name.startswith("decoder.layers."):
        return name
    _, _, index, tail = name.split(".", 3)
    layer = module.decoder.layers[int(index)]
    return f"decoder.layers.{layer.layer_number - 1}.{tail}"


def model_layout(model):
    """Use the decoder's global layer numbers, including virtual pipeline chunks."""
    from megatron.core.utils import unwrap_model

    weights = {}
    buffers = {}
    for module in unwrap_model(model):
        tp = getattr(getattr(module, "pg_collection", None), "tp", None)
        rank, size = (tp.rank(), tp.size()) if tp is not None else (0, 1)
        for name, param in module.named_parameters():
            if param in weights:
                continue
            name = _global_name(module, name)
            tied = name == "output_layer.weight" and getattr(
                module, "share_embeddings_and_output_weights", False
            )
            if tied:
                name = "embedding.word_embeddings.weight"
            # Select one complete DP partition of each replicated tensor.
            primary = not tied and (getattr(param, "tensor_model_parallel", False) or rank == 0)
            weights[param] = Weight(name, rank, size, primary)

        buffers.update(checkpoint_buffers(module))
    return weights, buffers


def checkpoint_buffers(module):
    """Persistent buffers keep their current dtype and PyTorch detach semantics."""
    from megatron.core.utils import unwrap_model

    module = unwrap_model(module)
    for prefix, child in module.named_modules():
        for leaf, value in child.named_buffers(recurse=False):
            if leaf not in child._non_persistent_buffers_set:
                yield _global_name(module, f"{prefix}.{leaf}" if prefix else leaf), value.detach()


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
    prepare=False,
) -> torch.Tensor:
    """Describe the owned portion of a weight using the final detached view.

    If a flat DP boundary cuts a row, differently sized rectangles may require
    padding. At optimizer setup retain only the shape of that temporary on meta.
    """
    flat = storage.detach().view(-1)
    pieces = list(_regions(param, rank, size, start, start + flat.numel()))
    if not pieces:
        raise ValueError("An empty owner must omit the key")
    offsets, sizes = zip(*pieces)
    positions = [tuple(0 for _ in param.shape)]
    if len(pieces) == 1:
        shape = sizes[0]
    else:
        height = sum(s[0] for s in sizes)
        width = max(s[1] for s in sizes)
        shape = (height, width)
        positions = []
        row = 0
        for extent in sizes:
            positions.append((row, 0))
            row += extent[0]
    local = (
        flat.view(shape)
        if prod(shape) == flat.numel()
        else torch.empty(shape, device="meta", dtype=flat.dtype)
    )
    local.global_shape = global_shape(param, size)
    local.global_offsets = offsets
    local.local_offsets = tuple(positions)
    local.local_sizes = sizes
    if local.is_meta and not prepare:
        return export_view(local, storage)
    return local


def _copy_rows(template, view, storage, *, restore):
    """Copy just the rectangles of a partially owned row. Padding is never read."""
    cursor = 0
    for (row, col), (height, width) in zip(
        template.local_offsets, template.local_sizes, strict=True
    ):
        n = height * width
        live = storage.view(-1)[cursor : cursor + n].view(height, width)
        staged = view[row : row + height, col : col + width]
        if restore:
            live.copy_(staged)
        else:
            staged.copy_(live)
        cursor += n


def export_view(template, storage):
    """Reuse the master view or give an Adam moment the same coordinates."""
    if not template.is_meta and template.data_ptr() == storage.data_ptr():
        return template
    if template.is_meta:
        view = storage.new_zeros(template.shape)
    else:
        view = storage.detach().view(template.shape)
    view.global_shape = template.global_shape
    view.global_offsets = template.global_offsets
    view.local_offsets = template.local_offsets
    view.local_sizes = template.local_sizes
    if template.is_meta:
        _copy_rows(template, view, storage, restore=False)
    return view


def restore_view(template, storage, value):
    """DCP usually fills live storage directly. Also support independent state dicts."""
    if template.shape != value.shape or storage.dtype != value.dtype:
        raise ValueError(f"Expected checkpoint slice {template.shape} {storage.dtype}")
    if template.is_meta:
        _copy_rows(template, value, storage, restore=True)
    elif value.data_ptr() != storage.data_ptr():
        storage.view(template.shape).copy_(value)
