# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
"""
Utility helpers for mimo models.
"""

import torch

from megatron.training.checkpointing import load_weights


def load_submodule_ckpt(module: torch.nn.Module, ckpt_dir: str):
    """Read weights from a native training checkpoint."""
    load_weights(module, ckpt_dir)
