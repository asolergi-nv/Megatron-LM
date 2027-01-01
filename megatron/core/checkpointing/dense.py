# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Native checkpoint entries for dense GPT and distributed Adam."""

import json
from dataclasses import dataclass

import torch

from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.optimizer import get_param_group_identifier_tuple
from megatron.core.utils import unwrap_model

from .layout import checkpoint_view, global_shape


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
    weights = {}
    buffers = {}
    for module in unwrap_model(model):
        tp = module.pg_collection.tp
        rank, size = tp.rank(), tp.size()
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

        for prefix, child in module.named_modules():
            for leaf, value in child.named_buffers(recurse=False):
                if leaf in child._non_persistent_buffers_set:
                    continue
                name = _global_name(module, f"{prefix}.{leaf}" if prefix else leaf)
                if name in buffers:
                    raise ValueError(f"Duplicate persistent buffer {name}")
                buffers[name] = value.detach()
    return weights, buffers


def adam_optimizers(optimizer):
    """Unwrap chains without encoding their positions in the checkpoint."""
    if optimizer is None:
        return
    if hasattr(optimizer, "chained_optimizers"):
        for child in optimizer.chained_optimizers:
            yield from adam_optimizers(child)
        return
    if not isinstance(optimizer, DistributedOptimizer):
        raise ValueError("Native training checkpoints require distributed Adam")
    if optimizer.is_stub_optimizer:
        return
    if (
        optimizer.config.optimizer != "adam"
        or optimizer.ddp_config.use_megatron_fsdp
        or optimizer.config.optimizer_cpu_offload
        or optimizer.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8
        or tuple(optimizer.optimizer_state_keys) != ("exp_avg", "exp_avg_sq")
        or optimizer.grad_scaler is not None
    ):
        raise ValueError("Expected dense distributed Adam with FP32 masters and moments")
    yield optimizer


def group_key(group):
    """Name a logical parameter group independently of rank and group ordering."""
    identity = json.dumps(get_param_group_identifier_tuple(group), separators=(",", ":"))
    return f"optimizer.groups.{identity}"


def adam_groups(optimizers):
    """Only nonempty groups have an authoritative step on this rank."""
    result = {}
    for opt in optimizers:
        saved = opt.state_dict()["optimizer"]["param_groups"]
        for group, live in zip(saved, opt.optimizer.param_groups, strict=True):
            if live["params"]:
                key = group_key(live)
                if key in result:
                    raise ValueError(f"Ambiguous Adam group {key}")
                result[key] = group
    return result


def restore_groups(optimizers, records):
    """Let DistributedOptimizer allocate Adam slots before DCP fills them."""
    for opt in optimizers:
        groups = []
        for live in opt.optimizer.param_groups:
            key = group_key(live)
            if key in records:
                groups.append(records[key])
            elif not live["params"]:
                groups.append({k: v for k, v in live.items() if k != "params"})
            else:
                raise ValueError(f"Missing active Adam group {key}")
        opt.load_state_dict({"optimizer": {"param_groups": groups}})


class DenseState:
    """Bind model coordinates once. Refresh optimizer views at each save/load."""

    def __init__(self, model, optimizer) -> None:
        self.weights, self.buffers = model_layout(model)
        self.optimizers = list(adam_optimizers(optimizer))
        self.has_optimizer = optimizer is not None
        self.owners = {}
        managed = set()
        for opt in self.optimizers:
            for buffer in opt.buffers:
                managed.update(buffer.params)
            for param in opt.model_param_gbuf_map:
                if param not in self.weights or param in self.owners:
                    raise ValueError("Adam parameter has no unique model entry")
                self.owners[param] = opt
        if self.has_optimizer:
            for param, weight in self.weights.items():
                if param.requires_grad and param not in managed:
                    raise ValueError(f"No distributed Adam buffer for {weight.name}")

    def expected(self, include_optimizer):
        """Check all local model parameters, even when this rank owns no optimizer slice."""
        for param, weight in self.weights.items():
            yield f"model.{weight.name}", global_shape(param, weight.tp_size), torch.float32
            if include_optimizer and param.requires_grad:
                for field in ("exp_avg", "exp_avg_sq"):
                    yield f"optimizer.state.{weight.name}.{field}", global_shape(
                        param, weight.tp_size
                    ), torch.float32
        for name, value in self.buffers.items():
            yield f"model.{name}", tuple(value.shape), value.dtype

    @torch.no_grad()
    def tensors(self, include_optimizer, *, restore=None, local=False):
        """Build the flat DCP state dict directly from local ranges, never from buckets."""
        result = {f"model.{k}": v for k, v in self.buffers.items()}
        aliases = []
        for index, (param, weight) in enumerate(self.weights.items()):
            if not local and restore is None and not weight.primary:
                continue
            key = f"model.{weight.name}"
            if not param.requires_grad or not self.has_optimizer:
                if restore is None and param.dtype != torch.float32:
                    raise ValueError(f"No FP32 source for {key}")
                start = 0
                fields = {"param": param}
            else:
                owner = self.owners.get(param)
                if owner is None:
                    continue  # This DP rank has no elements of the parameter.
                start, fields = owner.local_checkpoint_tensors(
                    param, include_optimizer=include_optimizer
                )

            for field, value in fields.items():
                fqn = key if field == "param" else f"optimizer.state.{weight.name}.{field}"
                if local:
                    # Local recovery always uses the same ranks and optimizer ranges.
                    # Tied weights on virtual PP stages can share an FQN but own
                    # different physical slices. Local snapshots preserve both.
                    result[f"local.{index}.{start}.{fqn}"] = value.detach()
                    continue
                view = checkpoint_view(
                    param, value, weight.tp_rank, weight.tp_size, start, restore=restore
                )
                if fqn in result:
                    # Tied embeddings can appear twice on the same virtual pipeline rank.
                    source = result[fqn]
                    if (
                        restore is None
                        or source.global_offsets != view.global_offsets
                        or source.local_sizes != view.local_sizes
                    ):
                        raise ValueError(f"Conflicting local entries for {fqn}")
                    aliases.append((view, source))
                else:
                    result[fqn] = view
        if restore is not None:
            restore[:0] = aliases
        return result
