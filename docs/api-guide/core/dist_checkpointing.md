{/*
   Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Training checkpoints

Megatron-LM uses `megatron.core.checkpointing.Checkpointer` for synchronous training
checkpoints with PyTorch Distributed Checkpoint (DCP). Use `--save` and `--load`
to specify the checkpoint directories.

The training path supports dense FP32 and BF16 GPT models with distributed Adam.
Each rank saves its portion of each FP32 master weight and both Adam moments.
DCP maps those entries to the ranks that own them when training resumes.
The reader requires the native schema. Older checkpoints cannot be loaded.
