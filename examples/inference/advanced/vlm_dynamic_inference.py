# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Helpers for VLM dynamic-batching inference.

Exposes the small surface that the dynamic text generation server needs to
support multimodal checkpoints:

  * :func:`add_vlm_inference_args` — argparse group for VLM-specific args
  * :func:`get_model` — build and load either a GPT or LLaVA model
"""

from copy import deepcopy
from functools import partial
from typing import Optional

import torch

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import get_pg_size
from megatron.inference.utils import quantize_model_weights_for_inference
from megatron.training import get_args
from megatron.training import get_model as _get_model
from megatron.training import get_run_config
from megatron.training.checkpointing import load_weights

# NOTE: ``get_model`` below does a ``from model import model_provider`` for the
# ``examples/multimodal/model.py`` file, whose siblings use bare imports like
# ``from config import ...``. The *caller* of this module (typically
# ``tools/run_dynamic_text_generation_server.py``) is expected to have already
# added the repo root and ``examples/multimodal/`` to ``sys.path`` before
# invoking `get_model`. This module does not mutate sys.path itself.


def add_vlm_inference_args(parser):
    """Add VLM-specific inference arguments on top of the standard inference args."""
    from megatron.inference.utils import add_inference_args

    parser = add_inference_args(parser)
    group = parser.add_argument_group(title="VLM dynamic inference")
    group.add_argument(
        "--input-image-path",
        type=str,
        default=None,
        help="Path to input image(s). Can be a single image or directory.",
    )
    group.add_argument(
        "--input-prompts-json",
        type=str,
        default=None,
        help="Path to JSON file with prompts and image paths. "
        'Format: [{"prompt": "...", "image": "path/to/image.jpg"}, ...]',
    )
    return parser


def _shard_transformer_config(
    config: TransformerConfig, pg_collection: ProcessGroupCollection
) -> TransformerConfig:
    """Return a copy of `config` whose parallel sizes match one inference shard's groups.

    The global config describes the launch-wide layout, which a role-tagged inference shard
    may override. The language, vision and projection configs of both VLM providers start
    from this copy. The global config is left unchanged.
    """
    shard_config = deepcopy(config)
    for field, group in (
        ("tensor_model_parallel_size", pg_collection.tp),
        ("pipeline_model_parallel_size", pg_collection.pp),
        ("context_parallel_size", pg_collection.cp),
        ("expert_model_parallel_size", pg_collection.ep),
        ("expert_tensor_parallel_size", pg_collection.expt_tp),
    ):
        setattr(shard_config, field, get_pg_size(group))
    # Settings derived from those sizes.
    if shard_config.tensor_model_parallel_size == 1:
        # As argument validation does for TP=1; SP and TP overlap need TP > 1.
        shard_config.sequence_parallel = False
        shard_config.tp_comm_overlap = False
    # Inference shards never rematerialize weights (their GTP_remat groups are singletons).
    shard_config.tensor_parallel_num_weight_shards = None
    shard_config.gtp_weight_remat_size = 1
    shard_config.expert_tensor_parallel_num_weight_shards = None
    shard_config.expert_gtp_weight_remat_size = 1
    return shard_config


def get_model(
    is_vlm: bool,
    pg_collection: Optional[ProcessGroupCollection] = None,
    checkpoint_group: Optional[torch.distributed.ProcessGroup] = None,
) -> MegatronModule:
    """Build and load the model; dispatches to the right model_provider.

    Args:
        is_vlm: Build the vision-language model rather than the GPT backbone.
        pg_collection: Process groups to build and load the model on, e.g. one
            disaggregated inference shard's groups. Defaults to the MPU globals.
        checkpoint_group: Ranks forming this model replica's complete checkpoint view.
    """
    args = get_args()

    if is_vlm:
        from model import model_provider  # examples/multimodal/model.py

        provider = partial(model_provider)
    else:
        from gpt_builders import gpt_builder  # examples/inference/gpt
        from model_provider import model_provider

        provider = partial(model_provider, gpt_builder)
    cfg = get_run_config()
    if pg_collection is None:
        model = _get_model(provider, wrap_with_ddp=False)
    else:
        # The providers build every sub-model config from the one passed here.
        model = _get_model(
            provider,
            wrap_with_ddp=False,
            config=_shard_transformer_config(cfg.model.transformer, pg_collection),
            pg_collection=pg_collection,
        )

    checkpoint = cfg.checkpoint
    assert checkpoint.load is not None
    # Inference must not start from random weights.
    load_weights(model, checkpoint.load, step=checkpoint.ckpt_step, process_group=checkpoint_group)

    assert len(model) == 1, "Virtual PP not supported for VLM inference"
    model = model[0]
    model.eval()

    # Same MXFP8 weight conversion as the text path (get_model_for_inference). It converts
    # only the inference-optimized layers; TE layers, such as the vision encoder and
    # projector or a language model built with a TE spec, keep their TE storage.
    quantize_model_weights_for_inference(model, args)
    return model
