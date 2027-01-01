{/*
   Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Migrate from GPTModel to HybridModel

This guide describes how `HybridModel` differs from `GPTModel`. Training checkpoint conversion between them is currently unsupported.

## 1. What Is HybridModel?

A standard `GPTModel` decoder layer contains both a self-attention sublayer and
an MLP or MoE sublayer under one layer index. `HybridModel` instead builds an
ordered stack in which every position represents one layer family. The order is
described by `--hybrid-layer-pattern`:

| Symbol | Layer family |
|--------|--------------|
| `M` | Mamba-2 state-space layer |
| `G` | Gated Delta Network (GDN) layer |
| `*` | Self-attention layer |
| `D` | DeepSeek Sparse Attention (DSA) layer |
| `-` | Dense MLP layer |
| `E` | Mixture-of-Experts (MoE) layer |

One pattern symbol is one HybridModel layer. Consequently, one GPT transformer
block becomes two HybridModel layers when preserving the original architecture:

| Source architecture | Equivalent HybridModel pattern | Hybrid layer count |
|---------------------|--------------------------------|--------------------|
| Two dense GPT blocks | `*-*-` | 4 |
| Two all-layer MoE GPT blocks | `*E*E` | 4 |

For example, source GPT layer 0 is split between Hybrid layers 0 and 1:
its attention parameters move to the first `*`, and its MLP parameters move to
the first `-` or `E`. Source GPT layer 1 maps to the next pair, and so on.

The pattern can also describe execution layout. A `|` marks a pipeline segment
boundary, and `/` introduces a repeated Multi-Token Prediction (MTP) pattern.
For example, `*-*-|*-*-` places four GPT-equivalent blocks across two pipeline
segments. Separators do not count as layers. Square brackets mark which layers
the EP-overlap scheduler runs together. See [Bracketed layer groups](#bracketed-layer-groups).

HybridModel provides the following benefits:

- Different layer families can be composed in one model without forcing every
  decoder block to have the same structure.
- Attention and dense or expert MLP layers can be placed and configured
  independently.
- Mamba, GDN, standard or DeepSeek attention, dense MLP, and MoE layers can use
  one pattern-driven model interface.
- Patterns that include Mamba can replace some quadratic attention layers with
  subquadratic sequence mixing and fixed-size recurrent inference state.
- Pipeline and virtual-pipeline segmentation can be expressed with the model
  pattern instead of a separate layer layout.
- The same model abstraction can describe a pure transformer (`*-` repeated),
  a pure Mamba model, or a heterogeneous architecture.

These capabilities do not imply an automatic throughput or quality improvement.
An architecture-preserving `*-` or `*E` migration should be validated for
numerical equivalence, and a pattern that adds another layer family should be
treated as a new architecture and benchmarked independently.

### Bracketed layer groups

With `--overlap-moe-expert-parallel-comm`, square brackets mark consecutive
layers that share one 1F1B schedule entry. For example, `[M*E]` groups Mamba,
attention and MoE so the scheduler can overlap one microbatch's MoE all-to-all
with another microbatch's compute. An unbracketed layer gets its own entry.

`[*E][*E]` and `*E*E` both register four physical layers under `decoder.layers`.
They have the same eager forward path, module names and layer numbers. You can
load a checkpoint saved with either pattern into the other and use different
groupings on the trainer and receiver during live weight refit. FP8 layer ranges
and hash-routed MoE thresholds refer to the physical layer numbers.

Groups have the following constraints:

- A group cannot be empty or nested, cannot span a `|` pipeline boundary, and
  cannot appear in an MTP pattern.
- An MoE layer must be the last layer of its group.
- EP overlap requires built-in layers. It does not support MTP, mHC connections,
  wide residual streams or MoE shortcut connections.

Code that reads a pattern segment parses it with `HybridLayerPattern.parse()`.
`layers` lists one symbol per physical layer, and `schedule_group_sizes` lists
the number of layers in each schedule entry. `validate_segment_layers()` and
`select_pipeline_segment()` return one layer config per physical layer, so their
callers do not handle brackets.
