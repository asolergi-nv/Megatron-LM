# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Standalone ModelOpt checkpoint lifecycle and failure handling."""

from unittest.mock import Mock

import pytest
import torch

from megatron.bridge.conversion import checkpoint
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.models.gpt import GPTModelConfig


def _config(**kwargs):
    return GPTModelConfig(
        transformer=TransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=2), **kwargs
    )


def test_missing_required_modelopt_state_fails_only_on_reconstruction(tmp_path, monkeypatch):
    saved = _config(
        restore_modelopt_state=True, extra_checkpoint_metadata={"hf_model_id": "org/model"}
    ).as_dict()
    monkeypatch.setattr(checkpoint, "resolve_checkpoint_path", lambda path: tmp_path)
    monkeypatch.setattr(checkpoint, "read_run_config", lambda path: {"model": saved})

    assert checkpoint.get_hf_model_id_from_checkpoint(tmp_path) == "org/model"
    bridge = Mock()
    with pytest.raises(FileNotFoundError, match="ModelOpt reconstruction state is missing"):
        checkpoint.load_megatron_model(bridge, tmp_path)
    bridge.get_model.assert_not_called()


def test_modelopt_virtual_chunks_rejected_before_save(tmp_path, modelopt_checkpointing):
    model = torch.nn.Module()
    model.model_config = _config()
    model.converted = True
    with pytest.raises(ValueError, match="virtual pipeline chunks"):
        checkpoint.save_megatron_model([model, model], tmp_path)
    assert not (tmp_path / "iter_0000000").exists()
