# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Adapted from Megatron Bridge's weights-only model_load_save/checkpointing flow:
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/53c20f81cb575f19af34ff0ae1749fb13b07999b/src/megatron/bridge/training
# Source license: Apache-2.0.
"""Read native DCP run configuration and model metadata for Bridge."""

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.checkpointing import find_checkpoint
from megatron.training.models.base import ModelConfig
from megatron.training.utils.checkpoint_utils import (
    get_checkpoint_run_config_filename,
    read_run_config,
)


@contextmanager
def temporary_distributed_context(backend: str = "gloo") -> Iterator[None]:
    """Own a single-rank process group only when the caller did not supply one."""
    if dist.is_initialized():
        yield
        return
    dist.init_process_group(backend=backend, store=dist.HashStore(), world_size=1, rank=0)
    try:
        # AutoBridge initializes model-parallel groups from the supplied model config.
        yield
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


def resolve_checkpoint_path(path: str | Path, *, ckpt_step: int | None = None) -> Path:
    """Resolve an explicit or latest completed DCP checkpoint."""
    checkpoint = find_checkpoint(path, ckpt_step)
    if checkpoint is None:
        raise FileNotFoundError(f"No completed DCP checkpoint in {path}")
    return checkpoint


def load_model_config(path: str | Path) -> tuple[ModelConfig, None]:
    """Read native builder metadata; legacy args/provider reconstruction is not ported."""
    from megatron.training.config.instantiate_utils import _resolve_target

    checkpoint = resolve_checkpoint_path(path)
    metadata = read_run_config(get_checkpoint_run_config_filename(str(checkpoint)))
    model_dict = metadata["model"]

    def check_targets(value: Any, key: str) -> None:
        # from_dict reconstructs nested dataclasses directly. Preserve the same
        # target allowlist as instantiate before allowing those imports.
        if isinstance(value, dict):
            if "_target_" in value:
                _resolve_target(value["_target_"], full_key=f"{key}._target_", check_callable=False)
            for name, item in value.items():
                check_targets(item, f"{key}.{name}")
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                check_targets(item, f"{key}.{index}")

    check_targets(model_dict, "model")
    model_config_cls = _resolve_target(model_dict["_target_"], full_key="model._target_")
    if not isinstance(model_config_cls, type) or not issubclass(model_config_cls, ModelConfig):
        raise TypeError("This conversion port requires a builder-backed model config")
    # Match Bridge's loader: model-specific from_dict restores activation callables
    # and other serialized fields before reverse HF config translation consumes them.
    return model_config_cls.from_dict(model_dict), None


def get_hf_source_from_model_config(config: ModelConfig) -> tuple[str | None, str | None]:
    """Read the source id and revision that AutoBridge records on native configs."""
    metadata = config.extra_checkpoint_metadata or {}
    return metadata.get("hf_model_id"), metadata.get("hf_model_revision")


def get_hf_model_id_from_checkpoint(path: str | Path) -> str | None:
    """Return the saved HF source id without constructing a model."""
    config, _ = load_model_config(path)
    return get_hf_source_from_model_config(config)[0]
