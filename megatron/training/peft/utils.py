# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Target matching, recompute, initialization, and checkpoint utilities for PEFT."""

from fnmatch import fnmatchcase

import torch

from megatron.core.transformer.peft.wrappers import AdapterWrapper
from megatron.core.utils import unwrap_model

from .config import LoRAConfig


def matches(pattern: str, path: str) -> bool:
    """Match a full module path or an unqualified leaf name."""
    return fnmatchcase(path, pattern) or (
        "." not in pattern and fnmatchcase(path.rsplit(".", 1)[-1], pattern)
    )


def selected_components(config: LoRAConfig, path: str) -> tuple[set[str], set[str]]:
    """Return selected logical projections and the user patterns that selected them."""
    if any(matches(pattern, path) for pattern in config.exclude_modules):
        return set(), set()
    parent, _, leaf = path.rpartition(".")
    if leaf == "linear_qkv" and config.canonical_qkv_projections:
        components = ("linear_q", "linear_k", "linear_v")
    elif leaf == "linear_fc1" and config.canonical_mlp_projections:
        components = ("linear_fc1_gate", "linear_fc1_up")
    else:
        components = (leaf,)
    selected, matched = set(), set()
    for component in components:
        component_path = f"{parent}.{component}" if parent else component
        if any(matches(pattern, component_path) for pattern in config.exclude_modules):
            continue
        for pattern in config.target_modules:
            if matches(pattern, path) or matches(pattern, component_path):
                selected.add(component)
                matched.add(pattern)
    return selected, matched


# ================= recompute utilities =================


def _require_input_grad(module, args, kwargs):
    if not module.training or not torch.is_grad_enabled():
        return args, kwargs
    hidden = args[0] if args else kwargs.get("hidden_states")
    if torch.is_tensor(hidden) and hidden.is_floating_point() and not hidden.requires_grad:
        hidden = hidden.detach().requires_grad_(True)
        if args:
            args = (hidden, *args[1:])
        else:
            kwargs = {**kwargs, "hidden_states": hidden}
    return args, kwargs


def enable_recompute_input_grad(chunks):
    """Enable gradients on checkpointed block inputs without unfreezing base parameters."""
    from megatron.core.models.hybrid.hybrid_block import HybridStack
    from megatron.core.transformer.transformer_block import TransformerBlock

    for chunk in chunks:
        for module in chunk.modules():
            if isinstance(module, (TransformerBlock, HybridStack)):
                config = module.config
                if config.recompute_granularity is not None:
                    module.register_forward_pre_hook(_require_input_grad, with_kwargs=True)


# ================= initialization utilities =================


def prepare_lora_model(model, *, config):
    """Restore the base, then attach adapters before DDP/FSDP and optimizer creation."""
    from .transform import apply_lora

    chunks = unwrap_model(model)
    if not isinstance(chunks, list):
        chunks = [chunks]
    pg_collection = chunks[0].pg_collection
    from megatron.training.checkpointing import load_weights

    load_weights(chunks, config.checkpoint.pretrained_checkpoint)
    apply_lora(chunks, config.model.peft, pg_collection=pg_collection)
    optimizer = getattr(config, "optimizer", None)
    if optimizer is not None and optimizer.optimizer in ("muon_h", "muon_ht"):
        # LoRA owns both projections' initialization. In particular, the zero-initialized
        # output must be free to grow, not constrained to a sphere of radius zero.
        for chunk in chunks:
            for module in chunk.modules():
                if isinstance(module, AdapterWrapper):
                    for param in module.adapter.parameters():
                        param.use_muon = False
    return model


# ================= checkpoint utilities =================
