# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Loading distillation weights through the native model reader."""

from megatron.core.utils import unwrap_model
from megatron.training.checkpointing import load_weights


def load_kd_teacher_checkpoint(model, distillation=None, *, student_checkpoint=None):
    """Load the teacher after wrapping the student model."""
    if distillation is not None:
        load_weights([unwrap_model(model[0]).teacher_model], distillation.teacher_load)
