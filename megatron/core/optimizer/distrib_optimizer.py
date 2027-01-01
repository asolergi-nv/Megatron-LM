# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Megatron distributed optimizer."""

import itertools
import logging
from logging import getLogger
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional

from megatron.core.fusions.fused_float_upcast import upcast_storage_range_to_fp32
from megatron.core.utils import get_model_config, log_single_rank

HAVE_APEX_OR_TE = True
USING_TE_OPTIMIZER = False
USING_APEX_OPTIMIZER = False
try:
    from transformer_engine.pytorch.optimizers import FusedAdam as Adam

    USING_TE_OPTIMIZER = True
except ImportError:
    try:
        from apex.optimizers import FusedAdam as Adam

        USING_APEX_OPTIMIZER = True
    except ImportError:
        from torch.optim import Adam as Adam

        HAVE_APEX_OR_TE = False

from megatron.core.optimizer.cpu_offloading import HybridDeviceOptimizer

from .. import tensor_parallel
from ..config_logger import has_config_logger_enabled, log_config_to_disk
from ..distributed.param_and_grad_buffer import (
    _ParamAndGradBuffer,
    group_params_for_buffers,
    partition_buckets,
)
from ..fp4_utils import is_grouped_nvfp4tensor, is_nvfp4tensor, quantize_nvfp4_param_shard
from ..fp8_utils import (
    dequantize_fp8_tensor,
    get_grouped_quantized_members,
    is_float8tensor,
    is_grouped_tensor_with_quantized_storage,
    is_mxfp8tensor,
    quantize_param_shard,
)
from ..full_cuda_graph import FullIterationGradCopy
from ..transformer.module import MegatronModule
from . import rounding
from .grad_scaler import MegatronGradScaler
from .optimizer import (
    MixedPrecisionOptimizer,
    _zero_grad_group_helper,
    copy_optimizer_param_metadata,
)
from .optimizer_config import OptimizerConfig
from .param_layout import FullParamLayout, PerBufferParamLayout, pad_bucket_end, pad_param_start
from .param_norm_constraints import (
    ParamNormCheck,
    ParamNormPlan,
    _collect_param_norm_constraints,
    get_param_norm_recipe,
)

logger = getLogger(__name__)

def _get_dtype_key(param_dtype):
    """Identify a buffer by storage dtype, independently of the gradient dtype."""
    return f'param_{param_dtype}'.replace('.', ':')


def _check_reuse_grad_buf_config(ddp_config, config) -> None:
    """Reject a DDP config that reuses the grad buffer for the MXFP8 param all-gather while the
    optimizer config does not.

    With that mismatch the optimizer never stages its main params into the grad buffer, and the
    param all-gather quantizes whatever the grad buffer holds.
    """
    if ddp_config.use_megatron_fsdp:
        return
    if (
        ddp_config.reuse_grad_buf_for_mxfp8_param_ag
        and not config.reuse_grad_buf_for_mxfp8_param_ag
    ):
        raise ValueError(
            "DistributedDataParallelConfig.reuse_grad_buf_for_mxfp8_param_ag is set but "
            "OptimizerConfig.reuse_grad_buf_for_mxfp8_param_ag is not; set both."
        )


class Range:
    """
    A range represents a start and end points for indexing a shard
    from a full tensor.

    Args:
        start (int): Start index.
        end (int): End index.
    """

    def __init__(self, start: int, end: int):
        self.start = start
        self.end = end
        self.size = end - start

    def normalize(self, start: int = 0):
        """Shift start/end indexes to start at new start index.

        Both start and end indexes will be shifted by [new start] - [old start].

        Args:
            start (int): New start index.
        """
        return Range(start, start + self.size)

    def __str__(self):
        return "%d,%d [%d]" % (self.start, self.end, self.size)

    def __repr__(self):
        return str(self)

    def __len__(self):
        return self.end - self.start


class DistributedOptimizer(MixedPrecisionOptimizer):
    """Optimizer that shards state across data-parallel ranks.

    This class reduces memory usage by distributing optimizer states (like
    momentum and variance buffers) across GPUs in the data-parallel group.

    Attributes:
        model_chunks (List[MegatronModule]): Model segments being optimized.
        per_model_buffers (Dict): Buffers managing contiguous params/grads.
        data_parallel_group (ProcessGroup): Group for sharding and all-gathers.
    """

    @classmethod
    def _build_model_gbuf_param_range_map(
        cls,
        param_world_index_map: Dict[torch.nn.Parameter, Tuple],
        gbuf_world_range: Range,
        bucket_offset: int,
    ):
        """Build mapping from param reference to grad buffer shard ranges.

        This method builds a mapping from parameter references to grad
        buffer shard ranges, specific to each data-parallel (DP) rank's
        set of 'owned' parameters. Each grad buffer (padded to be an even
        multiple of DP-world-size) is conceptually divided into DP-world-size
        contiguous regions, where each DP rank 'owns' a contiguous region.
        Ownership in this sense means DP rank is responsible for reducing
        the relevant subset of grads, and updating the relevant subset of
        params.

        This conceptual partitioning of the grad buffer does NOT respect
        parameter boundaries, and as such it is assumed that each created
        range references a shard (or subset) of the full parameter. It is
        easiest to think of each DP rank as operating (i.e., reducing,
        gathering) purely on views into the grad buffer, for all model-to-
        main & main-to-model operations.

        This method creates four ranges:
          - gbuf_world: The param's range within the entire grad buffer (world index).
          - gbuf_world_in_bucket: The param's range within the relevant grad bucket's buffer.
          - gbuf_local: The param's range within the DP rank's local view of the grad buffer.
          - param: The param's range within itself (i.e., its shard).

        Args:
            param_world_index_map (Dict): Mapping from parameter to its world indexes.
            gbuf_world_range (Range): The range of the grad buffer owned by this rank.
            bucket_offset (int): The offset of the current bucket within the grad buffer.
        """

        # Param range map.
        param_range_map = {}
        for param, param_world_indexes in param_world_index_map.items():

            # Param range.
            param_world_start, param_world_end, _ = param_world_indexes
            param_local_start = max(0, param_world_start - gbuf_world_range.start)
            param_local_end = min(gbuf_world_range.size, param_world_end - gbuf_world_range.start)

            # Add param, if within local gbuf range.
            if param_local_end > param_local_start:
                param_local_range = Range(param_local_start, param_local_end)
                param_world_range = param_local_range.normalize(
                    param_local_start + gbuf_world_range.start
                )
                param_world_range_in_bucket = Range(
                    param_world_range.start - bucket_offset, param_world_range.end - bucket_offset
                )
                sub_param_start = max(0, gbuf_world_range.start - param_world_start)
                sub_param_range = param_local_range.normalize(sub_param_start)
                param_range_map[param] = {
                    "gbuf_world": param_world_range,
                    "gbuf_world_in_bucket": param_world_range_in_bucket,
                    "gbuf_local": param_local_range,
                    "param": sub_param_range,
                }

        return param_range_map

    @classmethod
    def _build_model_gbuf_range(cls, param_and_grad_buffer: _ParamAndGradBuffer, bucket_index: int):
        """
        Build mapping between params and their grad buffers.

        This method does the initial setup for the method above. This setup
        includes determining this data-parallel (DP) rank's shard range into
        the param_and_grad_buffer. The range comes from
        _ParamAndGradBucket.get_shard_range, which also gives the local views
        for the reduce-scatter and all-gather.
        """

        data_parallel_rank = param_and_grad_buffer.data_parallel_group.rank()
        data_parallel_world_size = param_and_grad_buffer.data_parallel_group.size()

        # The layout records how many shards it was built for. That count has to match the group
        # the reduce-scatter and all-gather run over, which is the intra-instance group when
        # there are several optimizer instances. If the layout was sized by a larger group, the
        # trailing shards of every bucket belong to no rank: those params are never updated and
        # drop out of grad-norm, num-zeros and params-norm, which sum over owned shards only.
        num_optimizer_shards = param_and_grad_buffer.num_optimizer_shards
        assert num_optimizer_shards is None or num_optimizer_shards == data_parallel_world_size, (
            f"Parameter layout was built for {num_optimizer_shards} optimizer shards but the "
            f"buffer's data-parallel group has {data_parallel_world_size} ranks. Size the layout "
            f"by the group the optimizer shards over."
        )

        # Local DP rank's shard of this bucket; the reduce-scatter and all-gather use the same one.
        bucket = param_and_grad_buffer.buckets[bucket_index]
        gbuf_world_start, gbuf_world_end = bucket.get_shard_range(
            data_parallel_rank, data_parallel_world_size
        )
        # Add bucket's offset in grad buffer.
        gbuf_world_range = Range(gbuf_world_start + bucket.offset, gbuf_world_end + bucket.offset)

        # Get each param's ranges.
        param_range_map = cls._build_model_gbuf_param_range_map(
            param_and_grad_buffer.param_index_map, gbuf_world_range, bucket.offset
        )

        # Group into dict.
        data = {"param_map": param_range_map}

        return data

    @classmethod
    def _build_gbuf_range_map(cls, param_and_grad_buffer: _ParamAndGradBuffer):
        """Builds a map between parameters and their ranges in the grad buffer.

        These mappings are partitioned according to data type. This method
        iterates through all buckets of a grad buffer to construct param
        ranges that this rank "owns" (the dp_rank'th shard of each bucket,
        where each shard is 1/dp_world_size of the bucket).

        Args:
            param_and_grad_buffer (_ParamAndGradBuffer): The buffer to map.

        Returns:
            Dict: Mapping of parameter dtypes to bucket ranges.
        """
        return {
            _get_dtype_key(param_and_grad_buffer.param_dtype): [
                cls._build_model_gbuf_range(param_and_grad_buffer, bucket_index)
                for bucket_index in range(len(param_and_grad_buffer.buckets))
            ]
        }

    @classmethod
    def _build_model_param_gbuf_map(
        cls, gbuf_ranges: List[Dict]
    ) -> Dict[torch.nn.Parameter, Tuple]:
        """
        Create a reverse of the gbuf_ranges, for referencing in opposite direction.
        """
        param_gbuf_map = {}
        for gbuf_index, gbuf_range_map in enumerate(gbuf_ranges):
            for dtype, gbuf_range_map_for_all_buckets in gbuf_range_map.items():
                for bucket_index, gbuf_range_map in enumerate(gbuf_range_map_for_all_buckets):
                    for param, _ in gbuf_range_map["param_map"].items():
                        assert param not in param_gbuf_map, (
                            "Param should not be in param_gbuf_map; each param only belongs "
                            "to a single bucket."
                        )
                        param_gbuf_map[param] = (gbuf_index, dtype, bucket_index)
        return param_gbuf_map

    @classmethod
    def _build_optimizer_group_ranges(cls, param_groups: List[Dict], gbuf_ranges: List[Dict]):
        """
        Create optimizer groups.

        Given the set of parameter shard ranges that are owned by the current
        data-parallel (DP) rank, gather the set of parameters that will be
        used (in the method below) to create the current DP's optimizer
        groups.
        """

        # Param group map.
        # World param group map.
        # - Store a mapping of <model_parameter:group_index> for all parameters
        #   across all DP ranks. This is necessary because it is our first
        #   cross reference between the DDP mappings and the optimizer group
        #   parameters. This mapping only for use in the next step of building
        #   the local mapping over this DP rank's parameters.
        world_param_group_map = {}
        for group_index, group in enumerate(param_groups):
            for param in group["params"]:
                assert param.requires_grad
                world_param_group_map[param] = group_index

        # Optimizer group ranges & param-group mapping.
        # - Build a mapping from groups to their contained parameters, and also
        #   from parameters to their containing group index and order within
        #   the group. The group index and order are particularly important for
        #   saving and loading checkpoints.
        local_param_group_map = {}
        group_ranges = [{"params": []} for _ in param_groups]
        for gbuf_range_map in gbuf_ranges:
            for dtype, gbuf_range_map_for_all_buckets in gbuf_range_map.items():
                for gbuf_range_map in gbuf_range_map_for_all_buckets:
                    for param in gbuf_range_map["param_map"]:
                        group_index = world_param_group_map[param]
                        group_range = group_ranges[group_index]
                        group_range["params"].append(param)

        # Finalize group ranges and checkpoint indices.
        for group_index, group_range in enumerate(group_ranges):
            # Optimizer parameter groups put shards of FP32 model parameters before
            # those derived from FP16/BF16 model parameters. Checkpoint lookups use this order,
            # even when gradient buffers encountered the low-precision dtype first.
            # Keep this partition in sync with both orig_group["params"] branches
            # in _build_model_and_main_param_groups.
            main_param_order = [
                param for param in group_range["params"] if param.dtype == torch.float32
            ] + [param for param in group_range["params"] if param.dtype != torch.float32]
            for group_order, param in enumerate(main_param_order):
                local_param_group_map[param] = (group_index, group_order)
            group_range["orig_group"] = param_groups[group_index]
            group_range["orig_group_idx"] = param_groups[group_index]

        return local_param_group_map, group_ranges

    @classmethod
    def _build_model_and_main_param_groups(
        cls,
        gbuf_ranges: List[Dict],
        param_gbuf_map: Dict[torch.nn.Parameter, Tuple],
        opt_group_ranges: List,
        config: OptimizerConfig,
    ):
        """
        Create main parameter groups needed for the optimizer step.

        These groups encompass both: 1) groups used by this class, for
        reducing/gather, and 2) groups used by the inner optimizer for the
        parameter update. Given that the conceptual grad buffer partitioning
        (created in earlier method) doesn't respect parameter boundaries,
        the optimizer operates on shards of the model parameters, rather than
        the full parameters.
        """

        # Parameter groups:
        #   model_float16_groups: original float16 parameters
        #   model_fp32_groups: original fp32 parameters
        #   shard_float16_groups: shards of original float16 parameters
        #   shard_fp32_groups: shards of original fp32 parameters
        #   shard_fp32_from_float16_groups: fp32 copy of float16 parameters
        model_float16_groups = []
        model_fp32_groups = []
        shard_float16_groups = []
        shard_fp32_groups = []
        shard_fp32_from_float16_groups = []

        # Allocate (or slice) each group's param shard.
        for group_range in opt_group_ranges:

            # Params of this group.
            model_float16_params_this_group = []
            model_fp32_params_this_group = []
            shard_float16_params_this_group = []
            shard_fp32_params_this_group = []
            shard_fp32_from_float16_params_this_group = []
            model_float16_groups.append(model_float16_params_this_group)
            model_fp32_groups.append(model_fp32_params_this_group)
            shard_float16_groups.append(shard_float16_params_this_group)
            shard_fp32_groups.append(shard_fp32_params_this_group)
            shard_fp32_from_float16_groups.append(shard_fp32_from_float16_params_this_group)

            for model_param in group_range["params"]:

                assert model_param.requires_grad

                gbuf_index, dtype, bucket_index = param_gbuf_map[model_param]
                gbuf_range = gbuf_ranges[gbuf_index][dtype][bucket_index]
                param_range = gbuf_range["param_map"][model_param]["param"]

                # fp16, bf16 params.
                if model_param.type() in ['torch.cuda.HalfTensor', 'torch.cuda.BFloat16Tensor']:

                    # Generate sharded model param.
                    if cls._quantized_param_lacks_flat_view(model_param, config.fp8_recipe):
                        # MXFP8Tensor, BlockwiseQTensor, grouped quantized tensors, and NVFP4Tensor
                        # don't support view(-1): it would dequantize the whole tensor.
                        shard_model_param = None
                    else:
                        shard_model_param = model_param.detach().view(-1)[
                            param_range.start : param_range.end
                        ]
                        tensor_parallel.copy_tensor_model_parallel_attributes(
                            shard_model_param, model_param
                        )
                        tensor_parallel.copy_gtp_attributes(shard_model_param, model_param)
                        copy_optimizer_param_metadata(shard_model_param, model_param)
                        shard_model_param.gtp_pad_zeros = tensor_parallel.gtp_local_pad_zero_count(
                            model_param, param_range.start, param_range.end
                        )

                    # Generate main param.
                    if not config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
                        # If we use FP8 params to initialize FP32 main params (compared to using the
                        # bf16/fp16 params to initialize the main params), there will be a loss of
                        # precision at the beginning of training (this problem will not occur if the
                        # training is long enough or if the main params are loaded from a
                        # checkpoint).
                        if is_nvfp4tensor(model_param) or cls._is_distopt_quantized_param(
                            model_param
                        ):
                            if hasattr(model_param, 'get_high_precision_init_val'):
                                shard_main_param = (
                                    model_param.get_high_precision_init_val()
                                    .view(-1)[param_range.start : param_range.end]
                                    .clone()
                                    .to(model_param.device)
                                    .float()
                                )
                                model_param.clear_high_precision_init_val()
                            else:
                                shard_main_param = model_param.float().view(-1)[
                                    param_range.start : param_range.end
                                ]
                        else:
                            shard_main_param = shard_model_param.clone().float()

                        tensor_parallel.copy_tensor_model_parallel_attributes(
                            shard_main_param, model_param
                        )
                        tensor_parallel.copy_gtp_attributes(shard_main_param, model_param)
                        copy_optimizer_param_metadata(shard_main_param, model_param)
                        shard_main_param.gtp_pad_zeros = tensor_parallel.gtp_local_pad_zero_count(
                            model_param, param_range.start, param_range.end
                        )
                    else:
                        # When using precision-aware optimizer, main params are held by FusedAdam.
                        shard_main_param = None

                    # Store handle to main_param.
                    model_param.main_param = shard_main_param
                    model_param.main_param_sharded = True

                    # Add to group.
                    model_float16_params_this_group.append(model_param)
                    shard_float16_params_this_group.append(shard_model_param)
                    shard_fp32_from_float16_params_this_group.append(shard_main_param)

                # fp32 params.
                elif model_param.type() == 'torch.cuda.FloatTensor':
                    shard_model_param = model_param.detach().view(-1)[
                        param_range.start : param_range.end
                    ]
                    model_fp32_params_this_group.append(model_param)
                    shard_fp32_params_this_group.append(shard_model_param)
                    tensor_parallel.copy_tensor_model_parallel_attributes(
                        shard_model_param, model_param
                    )
                    tensor_parallel.copy_gtp_attributes(shard_model_param, model_param)
                    copy_optimizer_param_metadata(shard_model_param, model_param)
                    shard_model_param.gtp_pad_zeros = tensor_parallel.gtp_local_pad_zero_count(
                        model_param, param_range.start, param_range.end
                    )

                else:
                    raise TypeError(
                        'Wrapped parameters must be one of '
                        'torch.cuda.FloatTensor,  '
                        'torch.cuda.HalfTensor, or '
                        'torch.cuda.BFloat16Tensor. '
                        'Received {}'.format(model_param.type())
                    )

            # Update optimizer's params.
            # _build_optimizer_group_ranges assigns checkpoint indices in this order.
            if not config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
                group_range["orig_group"]["params"] = [
                    *shard_fp32_params_this_group,
                    *shard_fp32_from_float16_params_this_group,
                ]
            else:
                group_range["orig_group"]["params"] = [
                    *shard_fp32_params_this_group,
                    *shard_float16_params_this_group,
                ]

        return (
            model_float16_groups,
            model_fp32_groups,
            shard_float16_groups,
            shard_fp32_groups,
            shard_fp32_from_float16_groups,
        )

    @staticmethod
    def _compute_per_buffer_param_layout(
        params: List[torch.nn.Parameter],
        bucket_size: Optional[int],
        data_parallel_world_size: int,
        ddp_config,
        param_indices: Optional[List[int]] = None,
    ) -> 'PerBufferParamLayout':
        """Compute how parameters should be laid out in the contiguous buffer.

        Iterates params in reverse order (backprop order), applies 64-byte param
        alignment, bucket-end padding for DP divisibility, and shared-embedding
        bucket splitting.

        Args:
            params: List of parameters to lay out.
            bucket_size: Approximate number of elements per bucket, or None for single bucket.
            data_parallel_world_size: Size of the data-parallel group.
            ddp_config: DistributedDataParallel config object.
            param_indices: Optional indices for each param among same-dtype params.

        Returns:
            PerBufferParamLayout with the computed mapping.
        """

        def _does_param_require_new_bucket(param):
            return getattr(param, "shared_embedding", False)

        param_index_map = {}
        bucket_indices = []
        per_bucket_numel_unpadded = []

        param_start_index = 0
        bucket_start_index = 0
        bucket_params = set()
        bucket_id = 0

        def _finalize_bucket(param_end_index, bucket_start_index, bucket_id):
            per_bucket_numel_unpadded.append(param_end_index - bucket_start_index)
            bucket_end_index = pad_bucket_end(
                param_end_index,
                data_parallel_world_size,
                ddp_config.pad_buckets_for_high_nccl_busbw,
            )
            bucket_indices.append((bucket_start_index, bucket_end_index))
            return bucket_end_index, bucket_id + 1

        for param in params[::-1]:
            param_start_index = pad_param_start(param_start_index)

            # Split shared embedding params into separate bucket.
            if _does_param_require_new_bucket(param) and len(bucket_params) > 0:
                bucket_start_index, bucket_id = _finalize_bucket(
                    param_start_index, bucket_start_index, bucket_id
                )
                bucket_params = set()
                param_start_index = bucket_start_index

            param_numel = param.data.nelement()
            param_end_index = param_start_index + param_numel
            param_index_map[param] = (param_start_index, param_end_index, bucket_id)
            bucket_params.add(param)

            if (
                bucket_size is not None and (param_end_index - bucket_start_index) >= bucket_size
            ) or _does_param_require_new_bucket(param):
                bucket_start_index, bucket_id = _finalize_bucket(
                    param_end_index, bucket_start_index, bucket_id
                )
                bucket_params = set()
                param_start_index = bucket_start_index
            else:
                param_start_index = param_end_index

        if len(bucket_params) > 0:
            _finalize_bucket(param_end_index, bucket_start_index, bucket_id)

        return PerBufferParamLayout(
            param_index_map=param_index_map,
            bucket_indices=bucket_indices,
            per_bucket_numel_unpadded=per_bucket_numel_unpadded,
            param_indices=param_indices if param_indices is not None else [],
            num_optimizer_shards=data_parallel_world_size,
        )

    @staticmethod
    def compute_full_param_layout(
        params: List[torch.nn.Parameter],
        bucket_size: Optional[int],
        data_parallel_world_size: int,
        ddp_config,
        expert_data_parallel_world_size: Optional[int] = None,
    ) -> 'FullParamLayout':
        """Compute parameter layouts for all buffer groups.

        Groups parameters by (param_dtype, grad_dtype, is_expert_parallel), then
        computes a padded PerBufferParamLayout for each group. Expert-parallel groups use
        expert_data_parallel_world_size for padding alignment.

        Args:
            params: List of all parameters to lay out.
            bucket_size: Approximate number of elements per bucket, or None for single bucket.
            data_parallel_world_size: Size of the data-parallel group for dense params.
            ddp_config: DistributedDataParallel config object.
            expert_data_parallel_world_size: Size of the expert data-parallel group.
                Required if any expert-parallel params are present. Defaults to
                data_parallel_world_size if not provided.

        Returns:
            FullParamLayout with a PerBufferParamLayout per buffer group.
        """
        buffer_groups = group_params_for_buffers(params, ddp_config.grad_reduce_in_fp32)
        layouts = {}
        for buffer_key, (group_params, param_indices) in buffer_groups.items():
            if buffer_key.is_expert_parallel:
                dp_world_size = (
                    expert_data_parallel_world_size
                    if expert_data_parallel_world_size is not None
                    else data_parallel_world_size
                )
            else:
                dp_world_size = data_parallel_world_size
            layout = DistributedOptimizer._compute_per_buffer_param_layout(
                group_params, bucket_size, dp_world_size, ddp_config, param_indices
            )
            layouts[buffer_key] = layout
        return FullParamLayout(layouts=layouts)

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        config: OptimizerConfig,
        grad_scaler: MegatronGradScaler,
        init_state_fn: Optional[Callable],
        model_chunks: List[MegatronModule],
        per_model_buffers: Dict[int, List[_ParamAndGradBuffer]],
        data_parallel_group: torch.distributed.ProcessGroup,
        distributed_optimizer_instance_id: int,
        param_norm_check: Optional[ParamNormCheck] = None,
    ):
        """Initializes the distributed optimizer for FP16, BF16, and FP32.

        The steps in this method create the core mapping between param and grad
        buffers, parameters, and parameter shard ranges, that is needed for
        converting between model param indexes and main parameter shard indexes.
        This method also updates the optimizer parameter groups with the
        newly created shards.

        Args:
            optimizer (torch.optim.Optimizer): Base optimizer such as Adam or SGD.
            config (OptimizerConfig): Configuration object for the optimizer.
            grad_scaler (MegatronGradScaler): Used for scaling gradients. Note that
                this can be None for BF16 training if no loss scale is used.
                For FP16, a grad scaler is always required.
            init_state_fn (Callable, optional): Function to initialize state in
                the optimizer.
            model_chunks (List[MegatronModule]): List of model chunks to optimize.
            per_model_buffers (Dict[int, List[_ParamAndGradBuffer]]): The
                implementation of the distributed optimizer is centered on using
                a contiguous buffer for communicating grads & params between
                the model state and the optimizer state. For a detailed
                description, see `docs/source/distrib_optimizer.md`.
            data_parallel_group (ProcessGroup): Data-parallel group used to
                all-gather params after optimizer.step().
            distributed_optimizer_instance_id (int): Unique identifier for the
                distributed optimizer instance.
            param_norm_check (ParamNormCheck, optional): Receives local plan setup errors so
                get_megatron_optimizer can raise them on every construction peer. Direct callers
                receive binding errors immediately and must supply matching configs, parameter
                groups and buffers on DP peers.
        """

        if has_config_logger_enabled(config):
            log_config_to_disk(config, locals(), prefix=type(self).__name__)

        super().__init__(optimizer, config, grad_scaler, init_state_fn)
        self.model_chunks = model_chunks
        self.ddp_config = self.model_chunks[0].ddp_config
        for model_chunk in self.model_chunks:
            assert self.ddp_config == model_chunk.ddp_config
        _check_reuse_grad_buf_config(self.ddp_config, config)
        self.distributed_optimizer_instance_id = distributed_optimizer_instance_id
        self._param_norm_plan = None

        assert (
            isinstance(optimizer, (Adam, torch.optim.AdamW, HybridDeviceOptimizer))
            or optimizer is None
            or init_state_fn is not None
        ), (
            "Only Adam, HybridDeviceOptimizer, and optimizers with an init_state_fn "
            "(e.g., Lion) are currently supported, due to checkpointing requirements."
        )

        # when freezing sub-models we have no real optimizer
        # but still need a stub DistributedOptimizer class
        if optimizer is None:
            self.is_stub_optimizer = True
            return

        self.is_stub_optimizer = False
        if self.ddp_config.use_megatron_fsdp:
            if get_param_norm_recipe(config) is not None:
                raise ValueError("embedding_min_norm is not supported with Megatron FSDP")
            # Megatron-FSDP will manage optimizer weights and gradients.
            return

        self._cudagraphed_grad_copy = None
        if (
            getattr(get_model_config(self.model_chunks[0]), "cuda_graph_impl", "none")
            == "full_iteration"
            and not config.optimizer_cuda_graph
            and not config.use_precision_aware_optimizer_no_fp8_or_ds_fp8
            and not config.optimizer_cpu_offload
        ):
            self._cudagraphed_grad_copy = FullIterationGradCopy()

        # Model grad buffer ranges.
        assert per_model_buffers is not None, "per_model_buffers must be provided"
        self.buffers = list(itertools.chain(*per_model_buffers.values()))
        self.per_model_buffers = per_model_buffers
        self.data_parallel_group = data_parallel_group

        self.gbuf_idx_to_model_idx_map = {}
        gbuf_idx = 0
        for model_idx, buffers in self.per_model_buffers.items():
            for _ in buffers:
                self.gbuf_idx_to_model_idx_map[gbuf_idx] = model_idx
                gbuf_idx += 1

        self.per_model_bucket_groups = {}
        for model_idx, buffers in self.per_model_buffers.items():
            self.per_model_bucket_groups[model_idx] = partition_buckets(buffers)

        self.gbuf_ranges = [self._build_gbuf_range_map(buffer) for buffer in self.buffers]
        self.model_param_gbuf_map = self._build_model_param_gbuf_map(self.gbuf_ranges)

        self._configure_param_norm_constraints(param_norm_check)

        # Add main_param field to each parameter. We will use this fp32 copy to compute
        # the param norm.
        # For parameters with optimizer state on this rank, None will be overwritten by
        # the corresponding sharded main_param tensor.
        for param_group in self.optimizer.param_groups:
            # For all the parameters in this group.
            for param in param_group['params']:
                if param.requires_grad:
                    # fp32 copy only needed for 16-bit parameters.
                    if param.type() in ['torch.cuda.HalfTensor', 'torch.cuda.BFloat16Tensor']:
                        param.main_param = None
                        param.main_param_sharded = True

        # Optimizer ranges.
        self.model_param_group_index_map, self.opt_group_ranges = (
            self._build_optimizer_group_ranges(self.optimizer.param_groups, self.gbuf_ranges)
        )

        # Allocate main param shards.
        (
            self.model_float16_groups,
            self.model_fp32_groups,
            self.shard_float16_groups,
            self.shard_fp32_groups,
            self.shard_fp32_from_float16_groups,
        ) = self._build_model_and_main_param_groups(
            self.gbuf_ranges, self.model_param_gbuf_map, self.opt_group_ranges, config
        )

        if isinstance(self.optimizer, HybridDeviceOptimizer):
            self.optimizer = HybridDeviceOptimizer(
                params=[g["orig_group"] for g in self.opt_group_ranges], **self.optimizer.defaults
            )
        else:
            self.optimizer.param_groups = [g["orig_group"] for g in self.opt_group_ranges]
            self.optimizer.load_state_dict(self.optimizer.state_dict())

    def _get_model_param_range_map(self, param: torch.nn.Parameter):
        """
        Given a model param, get the index sub-range of the param that this
        data-parallel rank owns.
        """
        gbuf_index, dtype, bucket_index = self.model_param_gbuf_map[param]
        gbuf_range_map = self.gbuf_ranges[gbuf_index][dtype][bucket_index]
        param_range_map = gbuf_range_map["param_map"][param]
        return param_range_map

    def _local_param_range(self, param: torch.nn.Parameter) -> Tuple[int, int]:
        """Return this rank's flat [start, end) within a model parameter, or (0, 0) if none."""
        if param not in self.model_param_gbuf_map:
            return 0, 0
        param_range = self._get_model_param_range_map(param)["param"]
        return param_range.start, param_range.end

    def local_checkpoint_tensors(
        self, param: torch.nn.Parameter, *, include_optimizer: bool
    ) -> Tuple[int, Dict[str, torch.Tensor]]:
        """Return the local offset and FP32 views for one model parameter.

        The offset is relative to the TP-local weight, independent of bucket
        placement and inter-parameter padding. An empty dict means another DP
        rank holds the entire weight. Query after Adam has allocated its slots
        (or after restoring the parameter groups for a cold restart).
        """
        start, end = self._local_param_range(param)
        if start == end:
            return start, {}
        tensors = self._get_main_param_and_optimizer_states(param)
        if include_optimizer:
            tensors.pop("step", None)  # Step is stored once with the optimizer group.
            if tensors.keys() != {"param", "exp_avg", "exp_avg_sq"}:
                raise ValueError("Expected an FP32 master and both initialized Adam moments")
        else:
            tensors = {"param": tensors["param"]}
        for name, tensor in tensors.items():
            if tensor.numel() != end - start or tensor.dtype != torch.float32:
                raise ValueError(f"Expected {end - start} owned FP32 values for {name}")
        return start, tensors

    def _configure_param_norm_constraints(self, param_norm_check: Optional[ParamNormCheck]) -> None:
        """Build the local plan and report setup errors to the factory check, if supplied."""
        # The check carries any caller-supplied recipe. Direct construction uses the config.
        recipe = (
            param_norm_check.recipe
            if param_norm_check is not None
            else get_param_norm_recipe(self.config)
        )
        if recipe is not None:
            try:
                if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
                    selector = (
                        "embedding_min_norm"
                        if self.config.embedding_min_norm is not None
                        else "param_norm_recipe"
                    )
                    raise ValueError(
                        f"{selector} requires optimizer-managed FP32 master parameters"
                    )
                buffered = {param for buffer in self.buffers for param in buffer.params}
                owned = [
                    p
                    for group in self.optimizer.param_groups
                    for p in group["params"]
                    if p in buffered
                ]
                # The builder evaluates the recipe once per chunk. Each optimizer takes its
                # own parameters' constraints from that list. Direct callers collect them here.
                constraints = (
                    param_norm_check.constraints_for(owned)
                    if param_norm_check is not None
                    else _collect_param_norm_constraints(self.model_chunks, recipe, owned)
                )
                self._param_norm_plan = ParamNormPlan.build(
                    constraints,
                    self.model_chunks,
                    local_range=self._local_param_range,
                    data_parallel_group=self.data_parallel_group,
                    report_metrics=self.distributed_optimizer_instance_id == 0,
                )
            except Exception as error:  # Peers wait for this rank in the factory's check.
                if param_norm_check is None:
                    raise
                param_norm_check.record_error(error)

    @torch.no_grad()
    def _post_optimizer_step(self) -> None:
        """Apply parameter norm constraints before the updated parameters are published."""
        if self._param_norm_plan is not None:
            self._param_norm_plan.apply_()

    @torch.no_grad()
    def _consume_embedding_min_norm_stats(self) -> Optional[torch.Tensor]:
        """Return and clear ``[scaled, checked, delta squared, zero]`` interval stats."""
        if self._param_norm_plan is None:
            return None
        return self._param_norm_plan.consume_stats()

    def get_grad_stats_parallel_group(self) -> torch.distributed.ProcessGroup:
        """
        With the distributed optimizer, gradient statistics (num_zeros & norm) are reduced over
        all ranks in the distributed optimizer instance (versus only the model-parallel ranks
        with the non-distributed optimizer).
        """
        return getattr(self, 'grad_stats_parallel_group', None)

    @property
    def optimizer_state_keys(self):
        """Return the optimizer's tensor state keys, e.g., ('exp_avg', 'exp_avg_sq') for Adam
        or ('exp_avg',) for Lion."""
        _OPTIMIZER_STATE_KEYS = {"lion": ("exp_avg",)}
        optimizer_name = self.config.optimizer
        # When Muon is the top-level optimizer, the DistributedOptimizer wrapping
        # scalar parameters uses muon_scalar_optimizer (e.g., Lion) as the actual
        # optimizer, so look up state keys by that name instead.
        if optimizer_name in ("muon", "muon_h", "muon_ht"):
            optimizer_name = self.config.muon_scalar_optimizer
        return _OPTIMIZER_STATE_KEYS.get(optimizer_name, ("exp_avg", "exp_avg_sq"))

    def _get_state_key_dtype(self, key):
        """Return the dtype for a given optimizer state key."""
        dtype_map = {
            "exp_avg": self.config.exp_avg_dtype,
            "exp_avg_sq": self.config.exp_avg_sq_dtype,
        }
        return dtype_map.get(key, torch.float32)

    @staticmethod
    def _common_group_step(param_groups):
        """Return the step shared by non-empty groups, or None if none has a step."""
        steps = {group["step"] for group in param_groups if group["params"] and "step" in group}
        assert len(steps) <= 1, f"steps: {steps}"
        return next(iter(steps), None)

    def state_dict(self):
        """Return group settings and counters. DCP reads tensors from the owner views."""
        inner_state_dict = self.optimizer.state_dict()
        state_dict = {}

        # Extract 'step', for non-Apex/TE support.
        if not HAVE_APEX_OR_TE:
            steps = list(set([s["step"].item() for s in inner_state_dict["state"].values()]))
            assert len(steps) == 1
            step = steps[0]
        elif isinstance(self.optimizer, HybridDeviceOptimizer):
            step = None
            for optimizer in self.optimizer.sub_optimizers:
                if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
                    if len(optimizer.state) == 0:
                        continue
                    steps = list(set([s["step"].item() for s in optimizer.state.values()]))
                    assert len(steps) == 1, f"steps: {optimizer.state}"
                    step = steps[0]
                    break
            if step is None:
                # No CPU-owned state on this rank: use the FusedAdam counters that
                # the hybrid optimizer mirrors into its groups, so that groups that
                # are empty on this rank are still saved with the current step.
                step = self._common_group_step(self.optimizer.param_groups)
        elif USING_TE_OPTIMIZER or USING_APEX_OPTIMIZER:
            # Extract 'step', for TE FusedAdam support.
            step = self._common_group_step(inner_state_dict["param_groups"])

        # Optimizer state (do not store parameter state here).
        state_dict['optimizer'] = {k: v for k, v in inner_state_dict.items() if k != "state"}
        for param_group in state_dict["optimizer"]["param_groups"]:
            del param_group["params"]
            if not HAVE_APEX_OR_TE:
                # Native PyTorch param group requires step (i.e., iteration).
                param_group["step"] = step
            elif (
                USING_TE_OPTIMIZER
                or USING_APEX_OPTIMIZER
                or isinstance(self.optimizer, HybridDeviceOptimizer)
            ) and step is not None:
                # TE FusedAdam will not accumulate step for empty param groups, so we need to
                # align the step across param groups.
                param_group["step"] = int(step)

        # Grad scaler state.
        if self.grad_scaler:
            state_dict['grad_scaler'] = self.grad_scaler.state_dict()

        return state_dict

    def load_state_dict(self, state_dict):
        """Restore group settings and allocate the local slots that DCP will fill."""
        if self.ddp_config.use_megatron_fsdp:
            self.optimizer.load_state_dict(state_dict)
            return

        if len(self.optimizer.state) == 0:
            if isinstance(self.optimizer, HybridDeviceOptimizer):
                self.optimizer.dummy_step()

        # The checkpoint reader has matched groups by their stable identifiers.
        inner_state_dict = self.optimizer.state_dict()
        state_dict_param_groups = [
            {**saved, "params": current["params"]}
            for saved, current in zip(
                state_dict["optimizer"]["param_groups"], inner_state_dict["param_groups"], strict=True
            )
        ]

        # Allocate or retrieve optimizer state (i.e., tensors).
        if len(self.optimizer.state) == 0:
            # Allocate empty optimizer state if not previously initialized.
            # - If len(self.optimizer.state) == 0, this means that the optimizer
            #   state has not been previously initialized. Once it has been
            #   initialized, we skip this code block to avoid reallocating
            #   empty tensors (i.e., torch.empty), which in turn reduces memory
            #   fragmentation.
            # - Real data is filled directly by DCP.
            state_dict_state = []
            for gbuf_range_maps in self.gbuf_ranges:
                for gbuf_range_map_for_all_buckets in gbuf_range_maps.values():
                    for gbuf_range_map in gbuf_range_map_for_all_buckets:
                        for model_param, param_range_map in gbuf_range_map["param_map"].items():

                            # Get parameter ordering information (see method docstring
                            # for details).
                            group_index, group_order = self.model_param_group_index_map[model_param]
                            state_order = inner_state_dict["param_groups"][group_index]["params"][
                                group_order
                            ]

                            # Allocate dummy tensors.
                            numel = len(param_range_map["gbuf_world"])
                            init_shard = lambda dtype=torch.float32: torch.empty(
                                (numel,), dtype=dtype, device=torch.cuda.current_device()
                            )

                            # For precision_aware_optimizer, the empty tensors should also be
                            #  initialized with the correct dtype.
                            tensors = {
                                key: init_shard(self._get_state_key_dtype(key))
                                for key in self.optimizer_state_keys
                            }
                            if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
                                if self.config.store_param_remainders and self.config.bf16:
                                    tensors["master_param"] = init_shard(torch.int16)
                                else:
                                    tensors["master_param"] = init_shard(
                                        self.config.main_params_dtype
                                    )
                            state_dict_state.append((state_order, tensors))

            # Sort by state order (see method docstring for details).
            state_dict_state.sort(key=lambda s: s[0])
            state_dict_state = {s[0]: s[1] for s in state_dict_state}

        else:
            # Retrieve existing optimizer state.
            state_dict_state = inner_state_dict["state"]

        # Extract 'step', for non-Apex/TE support.
        if not HAVE_APEX_OR_TE:
            steps = list(set([g["step"] for g in state_dict["optimizer"]["param_groups"]]))
            assert len(steps) == 1
            step = torch.tensor(steps[0], dtype=torch.float)

            for s in state_dict_state.values():
                # Native PyTorch state dict requires step (i.e., iteration).
                s["step"] = step.detach().clone()
        elif isinstance(self.optimizer, HybridDeviceOptimizer):
            # Handle Torch AdamW special case, which, unlike FusedAdam, Torch AdamW
            # has an extra optimizer state "step".
            steps = list(
                set([g["step"] for g in state_dict["optimizer"]["param_groups"] if "step" in g])
            )
            if len(steps) != 0:
                assert len(steps) == 1, f"steps: {steps}"
                step = torch.tensor(steps[0], dtype=torch.float32, device="cpu")
                for v in state_dict_state.values():
                    if "step" in v:
                        v["step"] = step.detach().clone()

        # Optimizer.
        self.optimizer.load_state_dict(
            {"state": state_dict_state, "param_groups": state_dict_param_groups}
        )

        if self.grad_scaler is not None:
            self.grad_scaler.load_state_dict(state_dict["grad_scaler"])

    def _get_main_param_and_optimizer_states(self, model_param):
        """Return a dict containing the main param and optimizer states corresponding to the input
        model_param.

        The returned dict always contains "param" and one entry per optimizer state tensor
        (e.g., "exp_avg" and "exp_avg_sq" for Adam, or just "exp_avg" for Lion).
        """
        group_index, group_order = self.model_param_group_index_map[model_param]
        if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
            sharded_model_param = self.optimizer.param_groups[group_index]["params"][group_order]
            tensors = {}
            for k in self.optimizer.state[sharded_model_param]:
                if not isinstance(self.optimizer.state[sharded_model_param][k], torch.Tensor):
                    continue
                if isinstance(self.optimizer, HybridDeviceOptimizer):
                    tensors[k] = self.optimizer.state[sharded_model_param][k]
                    continue

                tensors[k] = self.optimizer.get_unscaled_state(sharded_model_param, k)
            tensors["param"] = tensors.pop("master_param")
        else:
            main_param = self.optimizer.param_groups[group_index]["params"][group_order]
            # A weights-only restore can precede Adam's lazy state initialization.
            optim_state = self.optimizer.state.get(main_param, {})
            tensors = {"param": main_param}
            for k, v in optim_state.items():
                if isinstance(v, torch.Tensor):
                    tensors[k] = v
        return tensors

    @staticmethod
    def _is_grouped_quantized_tensor(tensor: torch.Tensor) -> bool:
        """Check if tensor is a TE GroupedTensor using quantized storage."""
        return is_grouped_tensor_with_quantized_storage(tensor)

    @classmethod
    def _quantized_param_lacks_flat_view(cls, model_param: torch.Tensor, fp8_recipe) -> bool:
        """Whether a quantized model param has no cheap flat view for its shard.

        Decided by the param's own type, not only by the global fp8_recipe: an FP4 model whose
        quant_recipe gives some linears MXFP8 params has the default "delayed" fp8_recipe.
        """
        if is_nvfp4tensor(model_param):
            return True
        if not cls._is_distopt_quantized_param(model_param):
            return False
        return (
            fp8_recipe != "delayed"
            or is_mxfp8tensor(model_param)
            or cls._is_grouped_quantized_tensor(model_param)
        )

    @classmethod
    def _is_distopt_quantized_param(cls, tensor: torch.Tensor) -> bool:
        """Check if tensor should follow quantized parameter path in dist optimizer."""
        return is_float8tensor(tensor) or cls._is_grouped_quantized_tensor(tensor)

    @classmethod
    def _get_grouped_quantized_members(cls, tensor: torch.Tensor) -> List[torch.Tensor]:
        """Return cached member tensors from a grouped quantized parameter."""
        return get_grouped_quantized_members(tensor, create_if_missing=True)

    @classmethod
    def _is_grouped_nvfp4_param(cls, tensor: torch.Tensor) -> bool:
        """Check if a grouped quantized parameter stores NVFP4 member tensors."""
        return is_grouped_nvfp4tensor(tensor)

    @classmethod
    def _is_fp8_param_for_param_gather(cls, tensor: torch.Tensor) -> bool:
        """Check if a quantized param should use the FP8/MXFP8 param-gather cast path."""
        return cls._is_distopt_quantized_param(tensor) and not cls._is_grouped_nvfp4_param(tensor)

    @classmethod
    def _expand_quantized_param_shard_for_cast(
        cls,
        model_param: torch.Tensor,
        shard_main_param: Optional[torch.Tensor],
        start_offset: Optional[int],
    ):
        """Expand one quantized model param to cast-ready entries.

        For grouped quantized tensors, split into member quantized tensors and map the sharded
        master slice to per-member offset ranges, while preserving deterministic ordering across
        DP ranks.
        """
        if not cls._is_grouped_quantized_tensor(model_param):
            return [model_param], [shard_main_param], [start_offset]

        quantized_members = cls._get_grouped_quantized_members(model_param)

        shard_start = 0 if start_offset is None else start_offset
        shard_size = 0 if shard_main_param is None else shard_main_param.numel()
        shard_end = shard_start + shard_size
        shard_flat = None if shard_main_param is None else shard_main_param.view(-1)

        expanded_model_params = []
        expanded_shard_main_params = []
        expanded_start_offsets = []
        member_offset = 0
        for member in quantized_members:
            member_numel = member.numel()
            member_start = member_offset
            member_end = member_start + member_numel
            overlap_start = max(member_start, shard_start)
            overlap_end = min(member_end, shard_end)

            member_master = None
            member_start_offset = None
            if overlap_start < overlap_end:
                local_start = overlap_start - shard_start
                local_end = overlap_end - shard_start
                member_master = shard_flat[local_start:local_end]
                member_start_offset = overlap_start - member_start

            expanded_model_params.append(member)
            expanded_shard_main_params.append(member_master)
            expanded_start_offsets.append(member_start_offset)
            member_offset = member_end

        return expanded_model_params, expanded_shard_main_params, expanded_start_offsets

    def zero_grad(self, set_to_none: bool = True):
        """
        Zeroes grads for the model related parameters, i.e., model_float16_groups
        and model_fp32_groups. We additionally zero the remaining groups as a
        memory optimization to reduce fragmentation; in the case of
        set_to_none==True, the space used by this field can be safely deallocated.

        Args:
            set_to_none (bool): if true, set grads to None.
        """
        if self.ddp_config.use_megatron_fsdp:
            for model_chunk in self.model_chunks:
                # Zero gradients managed by Megatron-FSDP.
                model_chunk.zero_grad_buffer()
            return

        if self.is_stub_optimizer:
            return
        total_groups = [
            self.model_float16_groups,
            self.model_fp32_groups,
            self.shard_float16_groups,  # grad empty/unused here?
            self.shard_fp32_groups,  # throws grad-access warning
        ]
        if not self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
            total_groups.append(self.shard_fp32_from_float16_groups)
        for groups in total_groups:
            for group in groups:
                _zero_grad_group_helper(
                    group, set_to_none, self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8
                )

    def _collect_main_grad_data_for_unscaling(self):
        """
        Note: this should be equivalent to the float-16 optimizer's method,
        but written differently, so the two should be combined.
        """
        if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
            return [
                param.decoupled_grad.data
                for group in self.optimizer.param_groups
                for param in group["params"]
            ]
        else:
            return [
                param.grad.data
                for group in self.optimizer.param_groups
                for param in group["params"]
            ]

    def _get_model_and_main_params_data_float16(self):
        """
        Get aligned list of model and main params.
        """
        model_data = []
        main_data = []
        for model_group, main_group in zip(
            self.shard_float16_groups, self.shard_fp32_from_float16_groups
        ):
            for model_param, main_param in zip(model_group, main_group):
                model_data.append(model_param.data)
                if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
                    main_data.append(None)
                else:
                    main_data.append(main_param.data)
        return model_data, main_data

    def _get_fp8_params_and_shard_fp32_from_fp8(self):
        """
        Get lists of FP8 model params, corresponding shard main params, and the starting index of
        the shard main param in the FP8 param. Parameters in all three lists are in the same order.
        """
        fp8_params = []
        shard_fp32_from_fp8 = []
        shard_offsets_in_fp8 = []

        if self.ddp_config.use_megatron_fsdp:
            # Retrieve Megatron-FSDP compute weights.
            buffers = []
            for m in self.model_chunks:
                for group in m.param_and_grad_buffer.parameter_groups:
                    mbuf = group.model_weight_buffer
                    buffers.append(mbuf)
        else:
            buffers = self.buffers

        # Iterate over all parameters inside this optimizer to find FP8 parameters.
        fp8_param_to_idx_map = {}
        idx = 0
        for buffer in buffers:
            for param in buffer.params:
                if self._is_fp8_param_for_param_gather(param):
                    fp8_params.append(param)
                    shard_fp32_from_fp8.append(None)
                    shard_offsets_in_fp8.append(None)
                    fp8_param_to_idx_map[param] = idx
                    idx += 1

        def get_shard_fp32_from_fp8(shard_main_groups, model_groups):
            """
            Traverse the param groups and collect the fp8 params, their corresponding main params
            and the starting offsets of the main params in the model params. Store them into three
            different lists.
            """
            for shard_main_group, model_group in zip(shard_main_groups, model_groups):
                for shard_main_param, model_param in zip(shard_main_group, model_group):
                    if self._is_fp8_param_for_param_gather(model_param):
                        param_range_map = self._get_model_param_range_map(model_param)
                        param_range = param_range_map["param"]
                        assert param_range.size == shard_main_param.nelement()
                        idx = fp8_param_to_idx_map[model_param]
                        shard_fp32_from_fp8[idx] = shard_main_param
                        shard_offsets_in_fp8[idx] = param_range.start

        get_shard_fp32_from_fp8(self.shard_fp32_from_float16_groups, self.model_float16_groups)
        get_shard_fp32_from_fp8(self.shard_fp32_groups, self.model_fp32_groups)

        return fp8_params, shard_fp32_from_fp8, shard_offsets_in_fp8

    def _get_nvfp4_params_and_shard_fp32_from_nvfp4(self):
        """
        Get lists of NVFP4 model params, corresponding shard main params, and the starting index of
        the shard main param in the NVFP4 param.
        """
        nvfp4_params = []
        shard_fp32_from_nvfp4 = []
        shard_offsets_in_nvfp4 = []

        buffers = self.buffers if not self.ddp_config.use_megatron_fsdp else []

        # Map param to index in lists
        nvfp4_param_to_idx_map = {}
        idx = 0
        for buffer in buffers:
            for param in buffer.params:
                if is_nvfp4tensor(param):
                    nvfp4_params.append(param)
                    shard_fp32_from_nvfp4.append(None)
                    shard_offsets_in_nvfp4.append(None)
                    nvfp4_param_to_idx_map[param] = idx
                    idx += 1
                elif self._is_grouped_nvfp4_param(param):
                    members = self._get_grouped_quantized_members(param)
                    nvfp4_params.extend(members)
                    shard_fp32_from_nvfp4.extend([None] * len(members))
                    shard_offsets_in_nvfp4.extend([None] * len(members))
                    nvfp4_param_to_idx_map[param] = list(range(idx, idx + len(members)))
                    idx += len(members)

        def _get_shard_fp32_from_nvfp4(shard_main_groups, model_groups):
            """Populate shard_fp32_from_nvfp4 and shard_offsets_in_nvfp4 for NVFP4 params."""
            for shard_main_group, model_group in zip(shard_main_groups, model_groups):
                for shard_main_param, model_param in zip(shard_main_group, model_group):
                    if is_nvfp4tensor(model_param):
                        param_range_map = self._get_model_param_range_map(model_param)
                        param_range = param_range_map["param"]
                        assert param_range.size == shard_main_param.nelement()
                        idx = nvfp4_param_to_idx_map[model_param]
                        shard_fp32_from_nvfp4[idx] = shard_main_param
                        shard_offsets_in_nvfp4[idx] = param_range.start
                    elif self._is_grouped_nvfp4_param(model_param):
                        param_range_map = self._get_model_param_range_map(model_param)
                        param_range = param_range_map["param"]
                        assert param_range.size == shard_main_param.nelement()
                        (
                            expanded_model_params,
                            expanded_shard_main_params,
                            expanded_start_offsets,
                        ) = self._expand_quantized_param_shard_for_cast(
                            model_param, shard_main_param, param_range.start
                        )
                        indices = nvfp4_param_to_idx_map[model_param]
                        assert len(indices) == len(expanded_model_params)
                        for idx, member, member_master, member_offset in zip(
                            indices,
                            expanded_model_params,
                            expanded_shard_main_params,
                            expanded_start_offsets,
                        ):
                            assert nvfp4_params[idx] is member
                            shard_fp32_from_nvfp4[idx] = member_master
                            shard_offsets_in_nvfp4[idx] = member_offset

        _get_shard_fp32_from_nvfp4(self.shard_fp32_from_float16_groups, self.model_float16_groups)
        _get_shard_fp32_from_nvfp4(self.shard_fp32_groups, self.model_fp32_groups)

        return nvfp4_params, shard_fp32_from_nvfp4, shard_offsets_in_nvfp4

    def _copy_model_grads_to_main_grads(self):
        """
        Copy model grads to main grads.

        Since this step follows a reduce-scatter through the DDP's grad
        buffer, this method is responsible for copying the updated grads
        from the grad buffer to the main shard's grad field.
        """
        if self.is_stub_optimizer:
            return

        if self.ddp_config.use_megatron_fsdp:
            # Megatron-FSDP manages unsharded gradient buffer allocation
            # (with zero-copy if using NCCL UB and wgrad accum fusion)
            # during the backward pass.
            return

        if self._cudagraphed_grad_copy is None:
            return self._copy_model_grads_to_main_grads_eager()

        self._cudagraphed_grad_copy.copy(
            self._copy_model_grads_to_main_grads_eager,
            itertools.chain(
                zip(self.model_float16_groups, self.shard_fp32_from_float16_groups),
                zip(self.model_fp32_groups, self.shard_fp32_groups),
            ),
            source_fn=self._model_grad_shard,
        )

    def _model_grad_shard(self, model_param: torch.nn.Parameter) -> torch.Tensor:
        """This rank's shard of ``model_param.main_grad``, as read by the conversion."""
        span = self._get_model_param_range_map(model_param)["param"]
        return model_param.main_grad.view(-1)[span.start : span.end]

    def _copy_model_grads_to_main_grads_eager(self):
        """Convert model gradient shards without graph capture or replay."""

        # Utility method for copying group grads.
        def copy_group_grads(model_groups, shard_main_groups):
            for model_group, shard_main_group in zip(model_groups, shard_main_groups):
                for model_param, shard_main_param in zip(model_group, shard_main_group):

                    param_range_map = self._get_model_param_range_map(model_param)
                    param_range = param_range_map["param"]
                    assert param_range.size == shard_main_param.nelement()

                    model_grad = model_param.main_grad
                    shard_model_grad = model_grad.view(-1)[param_range.start : param_range.end]
                    if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
                        # Pytorch requires a param and its' grad to be the same dtype, but we want
                        # their types to be different in precision-aware optimizer. So we use
                        # ".decoupled_grad" to replace ".grad".
                        # Note that this requires corresponding modifications in the optimizer (Let
                        # the optimizer read gradients from ".decoupled_grad" instead of ".grad").
                        shard_main_param.decoupled_grad = shard_model_grad
                    else:
                        shard_main_param.grad = shard_model_grad.float()

        # Copy model groups to shard groups.
        if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
            copy_group_grads(self.model_float16_groups, self.shard_float16_groups)
            copy_group_grads(self.model_fp32_groups, self.shard_fp32_groups)
        elif getattr(self.config, "fused_main_grad_copy", False):
            self._copy_model_grads_to_main_grads_by_run()
        else:
            copy_group_grads(self.model_float16_groups, self.shard_fp32_from_float16_groups)
            copy_group_grads(self.model_fp32_groups, self.shard_fp32_groups)

    # Largest gap, in elements, between two gradient shards converted by one kernel.
    _MAX_RUN_GAP = 65536

    def _main_grad_copy_runs(self):
        """Group this rank's gradient shards into runs of nearby shards of one grad buffer.

        Returns a list of ``(model_param, start, end, members)``. ``start`` and ``end`` are
        element offsets into the storage of ``model_param.main_grad``, and ``members`` lists
        ``(shard_main_param, start, numel)`` for the shards in the run. BF16 and FP16 shards up
        to ``_MAX_RUN_GAP`` elements apart join one run, so normally each bucket's shard is one
        run. Other gradients form one run per parameter.
        """
        entries = []
        for model_groups, shard_main_groups in (
            (self.model_float16_groups, self.shard_fp32_from_float16_groups),
            (self.model_fp32_groups, self.shard_fp32_groups),
        ):
            for model_group, shard_main_group in zip(model_groups, shard_main_groups):
                for model_param, shard_main_param in zip(model_group, shard_main_group):
                    param_range = self._get_model_param_range_map(model_param)["param"]
                    assert param_range.size == shard_main_param.nelement()
                    model_grad = model_param.main_grad
                    assert model_grad.is_contiguous()
                    entries.append(
                        (
                            model_grad.untyped_storage().data_ptr(),
                            str(model_grad.dtype),
                            model_grad.storage_offset() + param_range.start,
                            param_range.size,
                            model_param,
                            shard_main_param,
                        )
                    )
        entries.sort(key=lambda e: e[:3])
        runs = []
        last_key = None
        for storage, dtype, start, numel, model_param, shard_main_param in entries:
            groupable = model_param.main_grad.dtype in (torch.bfloat16, torch.float16)
            if (
                groupable
                and last_key == (storage, dtype)
                and 0 <= start - runs[-1][2] <= self._MAX_RUN_GAP
            ):
                runs[-1][2] = start + numel
                runs[-1][3].append((shard_main_param, start, numel))
            else:
                runs.append([model_param, start, start + numel, [(shard_main_param, start, numel)]])
            last_key = (storage, dtype) if groupable else None
        return [tuple(run) for run in runs]

    def _copy_model_grads_to_main_grads_by_run(self):
        """Same FP32 main grads as ``shard_main_param.grad = shard_model_grad.float()``, with
        one vectorized conversion per run of nearby gradient shards (see
        ``_main_grad_copy_runs``) instead of one cast kernel per parameter. Each main grad is a
        view of its run's FP32 tensor. The conversion is exact, so the values are identical."""
        runs = getattr(self, "_main_grad_runs", None)
        if runs is None or any(
            model_param.main_grad.untyped_storage().data_ptr() != storage
            for model_param, _, _, _, storage in runs
        ):
            runs = [
                (*run, run[0].main_grad.untyped_storage().data_ptr())
                for run in self._main_grad_copy_runs()
            ]
            self._main_grad_runs = runs
        for model_param, start, end, members, _ in runs:
            grad = model_param.main_grad
            if grad.dtype in (torch.bfloat16, torch.float16):
                flat = upcast_storage_range_to_fp32(grad, start, end)
            else:
                flat = grad.as_strided((end - start,), (1,), start).float()
            for shard_main_param, shard_start, numel in members:
                shard_main_param.grad = flat[shard_start - start : shard_start - start + numel]

    def _copy_main_params_to_model_params(self):
        """
        Copy main params to model params.

        Since this step is followed by an all-gather through the DDP's grad
        buffer, this method is responsible for copying the updated params
        from the main shards into the correct position in the grad buffer.
        """
        if self.is_stub_optimizer:
            return

        if self.ddp_config.use_megatron_fsdp:
            # Update Megatron-FSDP's compute weights with optimized main weights.
            # If using quantized parameters, this will also perform quantization.
            for model_chunk in self.model_chunks:
                model_chunk.param_and_grad_buffer.copy_main_weights_to_model_weights()
            return

        # When using precision-aware optimizer, main params are held by self.optimizer. It will also
        # do the work of copying data from main params to model params.
        if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
            return

        if self.ddp_config.fp8_param_gather:
            # Grouped quantized tensors expose one logical parameter backed by multiple TE
            # quantized members. Expand them so quantize_param_shard receives member-aligned
            # master shards instead of a shard over the grouped wrapper.
            fp8_params, shard_fp32_from_fp8, shard_offsets_in_fp8 = (
                self._get_fp8_params_and_shard_fp32_from_fp8()
            )
            expanded_fp8_params = []
            expanded_shard_fp32_from_fp8 = []
            expanded_shard_offsets_in_fp8 = []
            for model_param, shard_main_param, start_offset in zip(
                fp8_params, shard_fp32_from_fp8, shard_offsets_in_fp8
            ):
                sub_model_params, sub_shard_main_params, sub_start_offsets = (
                    self._expand_quantized_param_shard_for_cast(
                        model_param, shard_main_param, start_offset
                    )
                )
                expanded_fp8_params.extend(sub_model_params)
                expanded_shard_fp32_from_fp8.extend(sub_shard_main_params)
                expanded_shard_offsets_in_fp8.extend(sub_start_offsets)

            quantize_param_shard(
                expanded_fp8_params,
                expanded_shard_fp32_from_fp8,
                expanded_shard_offsets_in_fp8,
                self.data_parallel_group,
            )
        elif self.ddp_config.fp4_param_gather:
            # Quantize FP32 master shards back to NVFP4 model params (rowwise only)
            quantize_nvfp4_param_shard(
                *self._get_nvfp4_params_and_shard_fp32_from_nvfp4(), self.data_parallel_group
            )
        else:
            pass

        # Utility method for copying group params.
        def copy_group_params(shard_main_groups, model_groups):
            for shard_main_group, model_group in zip(shard_main_groups, model_groups):
                for shard_main_param, model_param in zip(shard_main_group, model_group):

                    param_range_map = self._get_model_param_range_map(model_param)
                    world_range = param_range_map["gbuf_world_in_bucket"]

                    assert world_range.size == shard_main_param.nelement()

                    gbuf_index, _, bucket_id = self.model_param_gbuf_map[model_param]
                    model_param_buffer = self.buffers[gbuf_index].buckets[bucket_id].param_data

                    shard_model_param = model_param_buffer.view(-1)[
                        world_range.start : world_range.end
                    ]

                    if self._is_distopt_quantized_param(model_param):
                        # FP8 params are quantized in the above "quantize_param_shard" function.
                        continue
                    elif is_nvfp4tensor(model_param):
                        # NVFP4 params are quantized in the above "quantize_nvfp4_param_shard"
                        # function.
                        continue
                    else:
                        rounding.round(
                            shard_model_param.data,
                            shard_main_param,
                            self.config.main_params_rounding,
                            self.config.main_params_rounding_seed,
                        )

        # Copy shard groups to model groups.
        copy_group_params(self.shard_fp32_from_float16_groups, self.model_float16_groups)
        copy_group_params(self.shard_fp32_groups, self.model_fp32_groups)

    @torch.no_grad()
    def prepare_model_params_for_param_sync(self) -> None:
        """Stage FP32 master shards into DDP param buffers before explicit param sync."""
        if self.is_stub_optimizer:
            return
        if not (self.config.reuse_grad_buf_for_mxfp8_param_ag and self.config.overlap_param_gather):
            return

        for model_chunk in self.model_chunks:
            model_chunk.zero_grad_buffer()
        self._copy_main_params_to_param_buffer()

    @torch.no_grad()
    def _stage_model_params_from_main_params(self) -> None:
        if self.is_stub_optimizer:
            return
        if self.config.reuse_grad_buf_for_mxfp8_param_ag:
            # MXFP8 reuses the grad buffer for the param all-gather; the quantization
            # happens after the all-gather, in _post_param_sync.
            self._copy_main_params_to_param_buffer()
        else:
            self._copy_main_params_to_model_params()

    @torch.no_grad()
    def quantize_and_sync_model_params_from_main_params(self) -> None:
        """Re-derive and all-gather the model params (see MegatronOptimizer)."""
        if self.is_stub_optimizer:
            return
        self._stage_model_params_from_main_params()
        # Each rank only owns a shard of the main params, so the full params have to be
        # gathered. The caller is outside the training loop, so gather synchronously
        # instead of relying on the next step's overlapped gather.
        for model_chunk in self.model_chunks:
            model_chunk.start_param_sync(force_sync=True)

    def _copy_main_params_to_param_buffer(self):
        """
        This function is only used for MXFP8 params.
        Copy FP32 main params directly to param buffer for param all-gather since
        param buffer is not mapped to model params for MXFP8 case.

        In an FP4 model with MXFP8 non-expert params (fp4_param_gather), the NVFP4 params keep
        their packed param buffer and are quantized from their main params instead.
        """
        if self.ddp_config.use_megatron_fsdp:
            raise NotImplementedError(
                "_copy_main_params_to_param_buffer not supported for Megatron-FSDP."
            )
        if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
            # FusedAdam holds the master weights, so shard_fp32_from_float16_groups is all None.
            raise NotImplementedError(
                "reuse_grad_buf_for_mxfp8_param_ag is not supported with the precision-aware "
                "optimizer in this precision mode (use_precision_aware_optimizer without an "
                "FP8 recipe other than delayed, non-FP32 main params, or optimizer CPU offload)."
            )
        for shard_main_group, model_group in zip(
            self.shard_fp32_from_float16_groups, self.model_float16_groups
        ):
            for shard_main_param, model_param in zip(shard_main_group, model_group):
                if is_nvfp4tensor(model_param) or self._is_grouped_nvfp4_param(model_param):
                    # Quantized below.
                    continue
                # Get position in param buffer
                param_range_map = self._get_model_param_range_map(model_param)
                world_range = param_range_map["gbuf_world_in_bucket"]

                # Get param buffer
                gbuf_index, _, bucket_id = self.model_param_gbuf_map[model_param]
                param_buffer = self.buffers[gbuf_index].buckets[bucket_id].param_data

                # Get the correct slice of param buffer
                shard_param_buffer = param_buffer.view(-1)[world_range.start : world_range.end]

                shard_param_buffer.copy_(shard_main_param)

        if self.ddp_config.fp4_param_gather:
            # Quantize FP32 master shards back to the NVFP4 model params (rowwise only), whose
            # packed storage is the param buffer, as _copy_main_params_to_model_params does.
            quantize_nvfp4_param_shard(
                *self._get_nvfp4_params_and_shard_fp32_from_nvfp4(), self.data_parallel_group
            )

        # Staging params into the DDP param buffer invalidates any prior "already
        # dispatched" state. The next forward pre-hook must run post-sync cleanup,
        # especially when MXFP8 reuses grad_data as the param AG buffer.
        for model_chunk in self.model_chunks:
            model_chunk.reset_param_sync_dispatch_state()

    def _copy_model_params_to_main_params(self, state_dict=None):
        """
        Copy model params to main params.

        During finetuning, this method is used to reload the main params from
        the model params. This copy does not make use of the grad buffer as
        an intermediary.
        """
        if isinstance(self.optimizer, HybridDeviceOptimizer):
            self.optimizer.update_fp32_param_by_new_param()
            return

        if self.ddp_config.use_megatron_fsdp:
            raise NotImplementedError(
                "Megatron-FSDP does not implement a model-to-main parameter update."
            )

        # When using precision-aware optimizer, main params are held by self.optimizer. It will also
        # do the work of copying data from main params to model params.
        if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
            return

        if state_dict is not None:
            raise ValueError("Load FP32 masters directly with Checkpointer.load")

        # Utility method for copying group params.
        def copy_group_params(model_groups, shard_main_groups):
            for model_group, shard_main_group in zip(model_groups, shard_main_groups):
                for model_param, shard_main_param in zip(model_group, shard_main_group):

                    param_range_map = self._get_model_param_range_map(model_param)
                    param_range = param_range_map["param"]
                    assert param_range.size == shard_main_param.nelement()

                    if self._is_distopt_quantized_param(model_param):
                        if self._is_grouped_quantized_tensor(model_param):
                            dequantized_model_param = model_param.float()
                        else:
                            dequantized_model_param = dequantize_fp8_tensor(model_param)
                        shard_model_param = dequantized_model_param.view(-1)[
                            param_range.start : param_range.end
                        ]
                    else:
                        shard_model_param = model_param.view(-1)[
                            param_range.start : param_range.end
                        ]
                    shard_main_param.data.copy_(shard_model_param)

        # Copy model groups to shard groups.
        copy_group_params(self.model_float16_groups, self.shard_fp32_from_float16_groups)
        copy_group_params(self.model_fp32_groups, self.shard_fp32_groups)

    def start_param_sync_for_bucket_group_subset(self) -> None:
        """Trigger ``start_param_sync`` on DistOpt-managed bucket groups only.

        Walks each model chunk's DDP bucket groups and skips those tagged
        ``is_managed_by_layer_wise_optimizer=True`` (so a sibling
        :class:`LayerWiseDistributedOptimizer` does not double-sync the same
        buckets). When no LayerWise tagging is present every bucket group is
        included — matching the previous ``model_chunk.start_param_sync()``
        behaviour. Uses :meth:`DistributedDataParallel._start_bucket_group_param_sync`
        so FP8 post-all-gather processing (and MXFP8 copy) still runs.
        """
        # Deferred import: layer_wise_optimizer's compute_full_param_layout
        # lazily imports DistributedOptimizer, so importing the helper at
        # module load here would create a cycle.
        from .layer_wise_optimizer import _bucket_is_managed_by_layer_wise_optimizer

        for model_chunk in self.model_chunks:
            # The same dispatch order as DistributedDataParallel.start_param_sync.
            dispatch_order = getattr(model_chunk, "param_gather_bucket_groups", None)
            if dispatch_order is not None:
                bucket_groups = dispatch_order()
            else:
                bucket_groups = (
                    model_chunk.bucket_groups + model_chunk.expert_parallel_bucket_groups
                )
            for bucket_group in bucket_groups:
                if not bucket_group.buckets:
                    continue
                if _bucket_is_managed_by_layer_wise_optimizer(bucket_group.buckets[0]):
                    continue
                model_chunk._start_bucket_group_param_sync(bucket_group, force_sync=False)

    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        """Step the optimizer with ready gradients, return successful.
        Under the hood, either launch synchronous param all-gathers or get ready to launch
        asynchorous all-gathers that get overlapped with the next forward pass.
        """
        update_successful = super().step_with_ready_grads()

        should_sync_params = not self.ddp_config.overlap_param_gather and not getattr(
            self, '_defer_param_sync', False
        )
        timers = self.config.timers
        if timers is not None and (self.ddp_config.use_megatron_fsdp or should_sync_params):
            timers('params-all-gather', log_level=1).start(barrier=self.config.barrier_with_L1_time)
        if self.ddp_config.use_megatron_fsdp:
            # Optionally all-gather Megatron-FSDP sharded main weights
            # early in preparation for the subsequent forward pass.
            for model_chunk in self.model_chunks:
                model_chunk.start_param_sync()
        else:
            # If not overlapping all-gather for parameters, launch synchronous all-gather
            # communication calls here. If overlapping all-gather for parameters, the following
            # the first all-gather is launched asynchronously in the next optimizer.zero_grad()
            # call and subsequent all-gathers are launched in the forward pre-hook.
            if should_sync_params:
                # Only sync DistOpt-managed bucket groups so a sibling
                # LayerWiseDistributedOptimizer's own ``start_param_sync`` call
                # is not duplicated for the same buckets.
                self.start_param_sync_for_bucket_group_subset()
        if timers is not None and (self.ddp_config.use_megatron_fsdp or should_sync_params):
            timers('params-all-gather').stop()

        return update_successful
