# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check a distributed Adam restart against independent updates at the destination TP.

Run with torchrun. Save with TP 2 and load the same directory with a new world size
or TP 4. No training data or model assets are required.
"""

import argparse
import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from megatron.core import parallel_state as ps
from megatron.core.checkpointing import Checkpointer
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.layers import set_tensor_model_parallel_attributes
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.state import TrainState


def _partition(global_value, group, *, gated):
    # Partition the global reference by TP before computing any DP ranges.
    def shard(tensor, dim):
        return tensor.chunk(group.size(), dim=dim)[group.rank()]

    if gated:
        gate, up = global_value.chunk(2)
        return torch.cat([shard(gate, 0), shard(up, 0)])
    return shard(global_value, 1).contiguous()


def _values(group, step):
    for rows, cols, gated in [(264, 67, True), (133, 132, False)]:
        coords = torch.arange(rows * cols, device="cuda").view(rows, cols)
        value = ((coords * (2 * step + 1) + step) % 37 - 18).float() / 32
        yield _partition(value, group, gated=gated).bfloat16()


def _fixture(args, *, reference=False):
    pg = ProcessGroupCollection.use_mpu_process_groups()
    cfg = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        bf16=True,
        params_dtype=torch.bfloat16,
        perform_initialization=False,
        tensor_model_parallel_size=args.tp,
        gated_linear_unit=True,
    )
    model = torch.nn.Module()
    model.config = cfg
    model.pg_collection = pg
    for axis, data in enumerate(_values(pg.tp, 0)):
        projection = torch.nn.Module()
        model.add_module("linear_fc1" if axis == 0 else "linear_fc2", projection)
        projection.weight = torch.nn.Parameter(data)
        set_tensor_model_parallel_attributes(projection.weight, True, axis, 2 if axis == 0 else 1)
    model.register_buffer("marker", torch.tensor([42], device="cuda", dtype=torch.int32))
    ddp = DistributedDataParallel(
        cfg,
        DistributedDataParallelConfig(
            use_distributed_optimizer=True,
            overlap_grad_reduce=True,
            bucket_size=100_000 if args.mode == "save" else 1024,
        ),
        model,
        pg_collection=pg,
    )
    optimizer = get_megatron_optimizer(
        OptimizerConfig(
            optimizer="adam",
            lr=0.003,
            bf16=True,
            use_distributed_optimizer=True,
            clip_grad=0.0,
            weight_decay=0.1,
        ),
        [ddp],
        pg_collection=pg,
    )
    progress = TrainState()
    checkpointer = Checkpointer(
        model=[ddp],
        optimizer=optimizer,
        opt_param_scheduler=None,
        train_state=progress,
        config=SimpleNamespace(save_optim=True, load_optim=True, save_rng=False, load_rng=False),
    )
    if reference or args.mode == "save":
        for step in (1, 2):
            _step(model, optimizer, step)
            progress.iteration = step
    else:
        model.marker.zero_()
    return model, optimizer, checkpointer


def _step(model, optimizer, step):
    for param, grad in zip(model.parameters(), _values(model.pg_collection.tp, step), strict=True):
        param.main_grad.copy_(grad)
    assert optimizer.step()[0]


def _compare(actual, reference, *, weights_only=False):
    model, optimizer, ckpt = actual
    target, reference_optimizer, expected = reference
    owner = optimizer.chained_optimizers[0]
    other = reference_optimizer.chained_optimizers[0]
    assert ckpt.progress.iteration == (0 if weights_only else expected.progress.iteration)
    assert torch.equal(model.marker, target.marker)
    for p, q in zip(model.parameters(), target.parameters(), strict=True):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
        if p not in owner.model_param_gbuf_map:
            assert q not in other.model_param_gbuf_map
            continue
        live = owner._get_main_param_and_optimizer_states(p)
        ref = other._get_main_param_and_optimizer_states(q)
        if weights_only:
            torch.testing.assert_close(live["param"], ref["param"], rtol=0, atol=0)
            continue
        assert live.keys() == ref.keys()
        for k in live:
            torch.testing.assert_close(live[k], ref[k], rtol=0, atol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("save", "load"))
    parser.add_argument("path")
    parser.add_argument("--tp", type=int, required=True)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    ps.initialize_model_parallel(tensor_model_parallel_size=args.tp)
    try:
        actual = _fixture(args)
        ckpt = actual[2]
        if args.mode == "save":
            # Planning the state dict must perform no DP data movement.
            with (
                patch.object(dist, "all_gather_into_tensor", side_effect=AssertionError),
                patch.object(dist, "all_gather", side_effect=AssertionError),
                patch.object(dist, "gather", side_effect=AssertionError),
            ):
                state = ckpt.state_dict()
                model, optimizer, _ = actual
                weights = ckpt.chunks[0].state_dict()
                adam = optimizer.state_dict()
                assert set(adam) == {"state", "param_groups"}
                assert {n for g in adam["param_groups"] for n in g["params"]} >= set(adam["state"])
                for name, param in model.named_parameters():
                    if param.main_param is None:
                        assert name not in weights and name not in adam["state"]
                        continue
                    view = weights[name]
                    assert view.dtype == torch.float32
                    assert set(adam["state"][name]) == {"exp_avg", "exp_avg_sq"}
                    assert name in state["model"]
                    for moment in adam["state"][name].values():
                        for field in (
                            "global_shape",
                            "global_offsets",
                            "local_offsets",
                            "local_sizes",
                        ):
                            assert getattr(view, field) == getattr(moment, field)
            ckpt.save(args.path)
            index = dcp.FileSystemReader(args.path).read_metadata().state_dict_metadata
            for layer, shape in (("linear_fc1", (264, 67)), ("linear_fc2", (133, 132))):
                for key in (
                    f"model.{layer}.weight",
                    f"optimizer.state.{layer}.weight.exp_avg",
                    f"optimizer.state.{layer}.weight.exp_avg_sq",
                ):
                    assert tuple(index[key].size) == shape
                    assert index[key].properties.dtype == torch.float32
            assert any(key.startswith("optimizer.param_groups.") for key in index)
            assert not any(
                "bucket" in key or "fp32_param" in key or "chained_" in key for key in index
            )
            ckpt.config.save_optim = False
            metadata = ckpt.save(args.path + "-weights").state_dict_metadata
            assert not any(k.startswith("optimizer.") for k in metadata)
            assert metadata["model.linear_fc1.weight"].properties.dtype == torch.float32
        else:
            ckpt.load(args.path)
            reference = _fixture(args, reference=True)
            _compare(actual, reference)
            fresh = _fixture(args)
            fresh[2].load(args.path + "-weights", weights_only=True)
            _compare(fresh, reference, weights_only=True)
            # A weights-only restore must leave Adam able to initialize fresh slots.
            _step(*fresh[:2], 1)
            for model, optimizer, _ in (actual, reference):
                _step(model, optimizer, 3)
            _compare(actual, reference)
        if dist.get_rank() == 0:
            print(f"PASS {args.mode} TP={args.tp} world={dist.get_world_size()}", flush=True)
    finally:
        ps.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
