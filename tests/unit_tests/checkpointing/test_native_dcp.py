# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for the logical layout, independent of the DP bucketing strategy."""

import math
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from megatron.core.checkpointing import Checkpointer, find_checkpoint
from megatron.core.checkpointing.layout import _regions, checkpoint_view, global_shape
from megatron.core.tensor_parallel.layers import set_tensor_model_parallel_attributes


@pytest.mark.parametrize("axis", [0, 1])
def test_mid_row_dp_split(axis):
    """A rank can own a row suffix, full rows, and a row prefix."""
    tensor = torch.arange(35).reshape(5, 7)
    set_tensor_model_parallel_attributes(tensor, True, axis, 1)
    reference = torch.empty(global_shape(tensor, 2), dtype=tensor.dtype)
    reference.chunk(2, dim=axis)[1].copy_(tensor)
    shard = tensor.flatten()[4:32]
    saved = checkpoint_view(tensor, shard, 1, 2, 4)
    copies = []
    dest = torch.full_like(shard, -1)
    target = checkpoint_view(tensor, dest, 1, 2, 4, restore=copies)
    assert len(saved.global_offsets) == 3
    assert sum(map(math.prod, saved.local_sizes)) == shard.numel()
    for offsets, local, shape in zip(
        saved.global_offsets, saved.local_offsets, saved.local_sizes, strict=True
    ):
        rows, cols = shape
        x, y = offsets
        i, j = local
        actual = saved[i : i + rows, j : j + cols]
        assert torch.equal(actual, reference[x : x + rows, y : y + cols])
        target[i : i + rows, j : j + cols].copy_(actual)
    for live, staged in copies:
        live.copy_(staged)
    assert torch.equal(dest, shard)


def test_packed_gate_and_up_share_one_view():
    param = torch.randn(6, 4)
    set_tensor_model_parallel_attributes(param, True, 0, 2)
    value = checkpoint_view(param, param, 1, 4)
    assert value.global_shape == (24, 4)
    assert value.global_offsets == ((3, 0), (15, 0))
    assert value.local_offsets == ((0, 0), (3, 0))
    assert value.local_sizes == ((3, 4), (3, 4))
    assert value.data_ptr() == param.data_ptr()
    assert not hasattr(param, "global_shape")
    assert list(_regions(param, 1, 4, 2, 2)) == []
    assert list(_regions(param, 1, 4, 10, 14)) == [((5, 2), (1, 2)), ((15, 0), (1, 2))]


def test_discovery_ignores_incomplete_steps(tmp_path):
    previous = tmp_path / "iter_0000009"
    previous.mkdir()
    (previous / ".metadata").touch()
    (tmp_path / "iter_0000010").mkdir()
    assert find_checkpoint(tmp_path) == previous
    assert find_checkpoint(tmp_path, 10) is None
    assert find_checkpoint(previous) == previous
    assert find_checkpoint(previous, 9) == previous
    with pytest.raises(ValueError, match="conflicts"):
        find_checkpoint(previous, 10)


def test_legacy_tracker_rejected(tmp_path):
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("9")
    with pytest.raises(ValueError, match="legacy"):
        find_checkpoint(tmp_path)


class _Progress:
    def __init__(self):
        self.step = 17

    def state_dict(self):
        return {"step": torch.tensor(self.step)}

    def load_state_dict(self, state):
        self.step = state["step"].item()


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    pytest.importorskip("torch.distributed.checkpoint.protocol")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    own_group = not dist.is_initialized()
    if own_group:
        dist.init_process_group(
            "gloo", init_method=(tmp_path / "group").as_uri(), rank=0, world_size=1
        )
    try:
        group = dist.new_group([dist.get_rank()], backend="gloo", use_local_synchronization=True)
        model = torch.nn.Module()
        model.pg_collection = SimpleNamespace(tp=group)
        model.config = SimpleNamespace(num_layers=3)
        model.decoder = torch.nn.Module()
        layer = torch.nn.Linear(5, 3, bias=False)
        layer.layer_number = 3
        model.decoder.layers = torch.nn.ModuleList([layer])
        model.register_buffer("marker", torch.tensor([7], dtype=torch.int32))
        model.register_buffer("scratch", torch.tensor([9]), persistent=False)
        config = SimpleNamespace(save_rng=True, load_rng=True, save_optim=False, load_optim=False)
        yield model, Checkpointer(
            model=model,
            optimizer=None,
            opt_param_scheduler=None,
            train_state=_Progress(),
            config=config,
            process_group=group,
        )
    finally:
        dist.destroy_process_group(group)
        if own_group:
            dist.destroy_process_group()


def test_real_dcp_restart(tmp_path, checkpoint):
    model, ckpt = checkpoint
    weight = next(model.parameters())
    expected = weight.detach().clone()
    path = tmp_path / "iter_0000017"
    metadata = ckpt.save(path).state_dict_metadata
    assert {k for k in metadata if k.startswith("model.")} == {
        "model.decoder.layers.2.weight",
        "model.marker",
    }
    assert metadata["model.marker"].properties.dtype == torch.int32
    assert not any(name.startswith("optimizer.") for name in metadata)
    sample = (random.random(), np.random.random(), torch.rand(1).item())
    with torch.no_grad():
        weight.zero_()
        model.marker.zero_()
    ckpt.progress.step = 0
    ckpt.load(path)
    assert ckpt.progress.step == 17
    assert model.marker.item() == 7
    assert torch.equal(weight, expected)
    assert sample == (random.random(), np.random.random(), torch.rand(1).item())
    ckpt.progress.step = 0
    with torch.no_grad():
        weight.zero_()
    ckpt.load(path, weights_only=True)
    assert torch.equal(weight, expected)
    assert ckpt.progress.step == 0
    with pytest.raises(FileExistsError):
        ckpt.save(path)


@pytest.mark.parametrize("damage", ["legacy", "version", "dtype", "shape"])
def test_bad_checkpoint_rejected_before_weight_copy(tmp_path, checkpoint, damage):
    model, ckpt = checkpoint
    key = "model.decoder.layers.2.weight"
    state = ckpt.state_dict()
    state[key] = torch.ones_like(state[key])
    if damage == "legacy":
        del state["megatron.version"]
    elif damage == "version":
        state["megatron.version"] += 1
    elif damage == "dtype":
        state[key] = state[key].bfloat16()
    else:
        state[key] = state[key].T.contiguous()
    path = tmp_path / "bad"
    dcp.save(
        state,
        checkpoint_id=path,
        process_group=ckpt.group,
        planner=dcp.DefaultSavePlanner(flatten_state_dict=False),
    )
    before = next(model.parameters()).detach().clone()
    with pytest.raises(ValueError, match="checkpoint"):
        ckpt.load(path)
    assert torch.equal(before, next(model.parameters()))


def test_tied_pipeline_weights_use_one_name(checkpoint):
    from megatron.core.checkpointing.dense import model_layout

    model, _ = checkpoint
    model.share_embeddings_and_output_weights = True
    model.embedding = torch.nn.Module()
    model.embedding.word_embeddings = torch.nn.Embedding(7, 5)
    model.output_layer = torch.nn.Linear(5, 7, bias=False)
    weights, _ = model_layout([model])
    first = weights[model.embedding.word_embeddings.weight]
    last = weights[model.output_layer.weight]
    assert first.name == last.name == "embedding.word_embeddings.weight"
    assert first.primary and not last.primary


def test_empty_adam_owner():
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    optimizer = DistributedOptimizer.__new__(DistributedOptimizer)
    optimizer.model_param_gbuf_map = {}
    param = torch.nn.Parameter(torch.zeros(7, 5))
    assert optimizer.local_checkpoint_tensors(param, include_optimizer=True) == (0, {})


def test_failed_asset_write_does_not_publish_checkpoint(tmp_path, checkpoint):
    _, ckpt = checkpoint

    def fail(directory):
        raise OSError("Asset write failed")

    with pytest.raises(OSError, match="Asset write failed"):
        ckpt.save(tmp_path / "iter_0000004", write_assets=fail)
    assert find_checkpoint(tmp_path) is None


def test_rng_requires_matching_topology(tmp_path, checkpoint):
    _, ckpt = checkpoint
    path = tmp_path / "iter_0000017"
    ckpt.save(path)
    size, tp, pp, cp = ckpt.topology
    ckpt.topology = (size, tp * 2, pp, cp)
    with pytest.raises(ValueError, match="--no-load-rng"):
        ckpt.load(path)
    ckpt.config.load_rng = False
    ckpt.load(path)


def test_model_only_loader(tmp_path, checkpoint):
    from megatron.training.checkpointing import load_weights

    model, ckpt = checkpoint
    ckpt.save(tmp_path / "iter_0000017")
    weight = model.decoder.layers[0].weight
    saved = weight.detach().clone()
    weight.detach().zero_()
    model.marker.zero_()
    load_weights(model, tmp_path, step=17, process_group=ckpt.group)
    assert torch.equal(weight, saved)
    assert model.marker.item() == 7


def test_local_recovery_checks_all_ranges_before_copy(checkpoint):
    model, ckpt = checkpoint
    source = {k: v.clone() for k, v in ckpt.state_dict(local=True).items()}
    manager = SimpleNamespace(load=lambda: (SimpleNamespace(state_dict=source), None))
    weight = model.decoder.layers[0].weight
    expected = weight.detach().clone()
    weight.detach().zero_()
    model.marker.zero_()
    ckpt.progress.step = 0

    key = next(k for k in source if k.endswith("decoder.layers.2.weight"))
    saved = source[key]
    source[key] = saved[1:]
    with pytest.raises(ValueError, match="ownership changed"):
        ckpt.load_local(manager)
    assert not model.marker.item()
    assert ckpt.progress.step == 0

    source[key] = saved
    ckpt.load_local(manager)
    assert torch.equal(weight, expected)
    assert model.marker.item() == 7
    assert ckpt.progress.step == 17
