# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""MCore optimizer wrapper for experimental Megatron-FSDP v2."""

from functools import partial
from typing import Callable, List, Optional, override

import torch

from ..config_logger import has_config_logger_enabled, log_config_to_disk
from ..distributed.fsdp.src.megatron_fsdp.experimental.parameter_group import (
    get_containing_parameter_group,
    sync_model_weights_from_main_weights,
)
from ..transformer.module import MegatronModule, param_is_not_shared
from ..utils import is_te_min_version
from .grad_scaler import MegatronGradScaler
from .optimizer import MixedPrecisionOptimizer
from .optimizer_config import OptimizerConfig
from .param_norm_constraints import get_param_norm_recipe

try:
    from transformer_engine.pytorch.optimizers import multi_tensor_applier, multi_tensor_l2norm
except ImportError:
    _te_l2_norm = None
else:
    _te_l2_norm = partial(multi_tensor_applier, multi_tensor_l2norm)


def count_replication(parameter: torch.nn.Parameter) -> int:
    """Return how many ranks hold an identical copy of ``parameter``'s local gradient shard.

    A sharded mesh axis holds disjoint pieces that must all be counted; a replicated
    axis holds identical copies that must be counted once, so a gradient statistic
    summed over the grad-stats group has to divide by this. The layout comes from the
    buffer that owns the finalized gradient.
    """
    parameter_group = get_containing_parameter_group(parameter)
    if not parameter_group.has_finalized_gradients():
        raise RuntimeError(
            "MFSDP v2 gradient is not finalized when gradient statistics are taken; "
            "its outer reduction must run first."
        )
    buffer = parameter_group.pre_optimizer_main_grad
    replication = 1
    for axis, placement in enumerate(buffer.placements):
        if placement.is_replicate():
            replication *= buffer.mesh.size(axis)
    return replication


class FullyShardedOptimizer(MixedPrecisionOptimizer):
    """MCore optimizer wrapper for MFSDP-owned sharded parameters and gradients.

    MFSDP v2 owns the optimizer-facing parameter and gradient shards directly.
    Unlike :class:`DistributedOptimizer`, this wrapper does not build DDP
    param-and-grad-buffer range maps or allocate separate main-parameter shards.
    It preserves MCore's mixed-precision optimizer step contract while making
    MFSDP-specific storage operations explicit.
    """

    # Gradient replication must be counted by this wrapper even when chained
    # optimizers share the same final reduction group.
    requires_individual_grad_stats = True

    @override
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        config: OptimizerConfig,
        grad_scaler: Optional[MegatronGradScaler],
        init_state_fn: Callable,
        model_chunks: List[MegatronModule],
    ) -> None:
        """Initialize the MFSDP optimizer wrapper.

        Args:
            optimizer: Base optimizer such as Adam or SGD.
            config: Optimizer configuration.
            grad_scaler: Optional loss scaler. Currently unsupported for MFSDP v2,
                but accepted to match the MCore optimizer construction contract.
            init_state_fn: Function used to initialize optimizer state.
            model_chunks: MFSDP v2 model chunks optimized by this wrapper.
        """
        FullyShardedOptimizer._validate_config(config, model_chunks)
        if has_config_logger_enabled(config):
            log_config_to_disk(config, locals(), prefix=type(self).__name__)
        if grad_scaler is not None:
            raise ValueError("MFSDP v2 does not currently support loss scaling.")

        super().__init__(optimizer, config, grad_scaler, init_state_fn)
        self.model_chunks = model_chunks
        self.ddp_config = self.model_chunks[0].ddp_config
        for model_chunk in self.model_chunks:
            if self.ddp_config != model_chunk.ddp_config:
                raise ValueError("All MFSDP v2 model chunks must share the same ddp_config.")
        self.is_stub_optimizer = optimizer is None
        self._casted_grads = []

    @staticmethod
    def _validate_config(config: OptimizerConfig, model_chunks: List[MegatronModule]) -> None:
        """Validate the MFSDP v2 optimizer support contract."""
        # Multiple model chunks are allowed: VPP shares a single FsdpContext across
        # chunks, and FullyShardedOptimizer optimizes every chunk's parameters together.
        if not model_chunks:
            raise ValueError("MFSDP v2 requires at least one model chunk.")
        if config.use_distributed_optimizer:
            raise ValueError("MFSDP v2 currently requires use_distributed_optimizer=False.")
        if config.loss_scale is not None:
            raise ValueError("MFSDP v2 does not currently support loss scaling.")
        if config.fp16:
            raise ValueError(
                "MFSDP v2 does not currently support FP16 training because FP16 triggers "
                "loss unscale."
            )
        if config.overlap_param_gather_with_optimizer_step:
            raise ValueError("MFSDP v2 does not support optimizer-step parameter-gather overlap.")
        if config.optimizer_cpu_offload:
            raise ValueError("MFSDP v2 does not currently support optimizer CPU offload.")
        if config.use_layer_wise_distributed_optimizer:
            raise ValueError(
                "MFSDP v2 does not currently support layer-wise distributed optimizer."
            )
        # MFSDP v2 rebinds parameters without the word-embedding marker, as v1 does.
        if get_param_norm_recipe(config) is not None:
            raise ValueError("embedding_min_norm is not supported with Megatron FSDP")

    @override
    def state_dict(self):
        """Expose the wrapped optimizer's rank-local state."""
        return self.optimizer.state_dict()

    @override
    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict)

    @override
    def get_grad_norm(self):
        """Compute the global gradient L2 norm from each owning buffer's layout.

        MFSDP v2 buffers record how gradients are distributed, and the
        dense and expert gradients do not share a device mesh: with EP=2 over eight
        ranks the dense gradients live on all eight while the expert gradients live on
        the four-rank expert-DP stripe. Reading each owning buffer's layout keeps the
        norm correct without assuming a single mesh for all of them.

        Each rank contributes ``||local||^2`` divided by the product of its replicated
        mesh-axis sizes. A sharded axis holds disjoint pieces that must all be added; a
        replicated axis holds identical copies that must be counted once. Summing that
        over the grad-stats group is then exact, because every shard is held by exactly
        one rank in that group.

        ``get_grad_norm_fp32`` cannot do this: ``get_main_grads_for_grad_norm``
        replaces each DTensor with ``grad._local_tensor`` before it runs, so
        ``get_data_parallel_group_if_dtensor`` always sees plain tensors, returns None,
        and the layout is gone by the time the norm is taken.
        """
        return self._get_grad_norm(self.get_parameters())

    @override
    def get_dsa_split_grad_norms(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the DSA indexer and non-indexer gradient norms like ``get_grad_norm``.

        The base implementation goes through ``get_grad_norm_fp32``, which requires every
        DTensor gradient to share one mesh; the non-indexer half mixes dense and expert
        gradients.
        """
        indexer_params, non_indexer_params = self.get_dsa_split_parameters()
        return self._get_grad_norm(indexer_params), self._get_grad_norm(non_indexer_params)

    def _get_grad_norm(self, parameters: List[torch.nn.Parameter]) -> torch.Tensor:
        """Global gradient L2 norm of ``parameters``; see ``get_grad_norm``."""
        total_norm_squared = torch.zeros(
            (), dtype=torch.float32, device=torch.cuda.current_device()
        )
        # One batch per dtype: the kernel dispatches on the first tensor and returns one FP32 norm.
        fused_grads_by_dtype: dict[torch.dtype, list[torch.Tensor]] = {
            torch.float32: [],
            torch.bfloat16: [],
            torch.float16: [],
        }
        for parameter in parameters:
            # Match MegatronOptimizer's shared-parameter filtering so pipeline-shared
            # weights are not counted more than once.
            if not param_is_not_shared(parameter):
                continue
            # MFSDP v2 reduces into parameter.grad; it never populates decoupled_grad,
            # which is a v1 param-and-grad-buffer concept.
            grad = parameter.grad
            if grad is None:
                continue
            replication = count_replication(parameter)
            local_grad = grad.to_local()
            numel = local_grad.numel()
            if not numel:
                continue
            fused_batch = fused_grads_by_dtype.get(local_grad.dtype)
            # A replicated shard needs its own divisor; the fused kernel returns one unweighted
            # norm for the batch. TE before 2.17 also indexes elements with a signed 32-bit int:
            # https://github.com/NVIDIA/TransformerEngine/commit/5d1dddfe23971a776d8cde9c1e942040b9171cb2
            if (
                _te_l2_norm is not None
                and replication == 1
                and fused_batch is not None
                and local_grad.device == total_norm_squared.device
                and local_grad.is_contiguous()
                and numel < 2**31
            ):
                fused_batch.append(local_grad)
            else:
                total_norm_squared += local_grad.float().pow(2).sum() / replication

        if _te_l2_norm is not None:
            for fused_batch in fused_grads_by_dtype.values():
                if not fused_batch:
                    continue
                unused_overflow_flag = torch.zeros(
                    1, dtype=torch.int32, device=total_norm_squared.device
                )
                local_norm, _ = _te_l2_norm(unused_overflow_flag, [fused_batch], False)
                total_norm_squared += local_norm.reshape(()).square()

        torch.distributed.all_reduce(
            total_norm_squared,
            op=torch.distributed.ReduceOp.SUM,
            group=self.get_grad_stats_parallel_group(),
        )
        return total_norm_squared.sqrt()

    @override
    def count_zeros(self) -> float:
        """Count zero gradient entries using each owning buffer's layout.

        ``count_zeros_fp32`` has the same single-mesh assumption as the grad-norm path,
        and additionally rejects the combination of a Megatron-FSDP parameter with a
        DTensor-derived data-parallel group. Counting here keeps MFSDP v2 off that path,
        and matches how ``get_grad_norm`` reduces: each rank contributes its own shard,
        divided by the size of any replicated mesh axis, summed over the grad-stats group.
        """
        total_zeros = torch.zeros((), dtype=torch.float32, device=torch.cuda.current_device())
        for parameter in self.get_parameters():
            grad = parameter.grad
            if grad is None:
                continue
            replication = count_replication(parameter)
            local_grad = grad.to_local()
            if local_grad.numel() > 0:
                zeros = local_grad.numel() - torch.count_nonzero(local_grad)
                total_zeros += zeros.float() / replication

        torch.distributed.all_reduce(
            total_zeros,
            op=torch.distributed.ReduceOp.SUM,
            group=self.get_grad_stats_parallel_group(),
        )
        return total_zeros.item()

    @override
    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear optimizer-visible sharded grads."""
        # install_sharded_grads() binds .grad to a persistent main_grad view from
        # Python during backward, and graph replay re-executes only GPU kernels. So
        # unbinding here is never undone on a replayed step: .grad stays None, the
        # optimizer skips every parameter, and the run silently stops training with
        # a 0.0 grad norm. Zero in place to keep the binding alive.
        #
        # Overriding rather than asserting: ChainedOptimizer forwards its own True
        # default positionally, so set_to_none is always True here regardless of
        # caller intent, and an assert would fire on every graphed step.
        if any(model_chunk.config.cuda_graph_impl != "none" for model_chunk in self.model_chunks):
            set_to_none = False

        # A skipped update never reaches step_with_ready_grads(), so restore the casts here too.
        self._restore_model_grads()
        if not self.is_stub_optimizer:
            self.optimizer.zero_grad(set_to_none=set_to_none)

        if not is_te_min_version("2.18.0"):
            # Older TE omits empty local shards, so clear their gradients through the model.
            for model_chunk in self.model_chunks:
                model_chunk.zero_grad(set_to_none=set_to_none)

    def _copy_model_grads_to_main_grads(self) -> None:
        """Install optimizer-compatible gradients for non-precision-aware optimizers."""
        if self.config.use_precision_aware_optimizer:
            return

        assert not self._casted_grads
        for parameter in self.get_parameters():
            if parameter.grad is None:
                continue
            if parameter.grad.dtype == parameter.data.dtype:
                continue

            original_grad = parameter.grad
            parameter.grad = None
            parameter.grad_dtype = parameter.data.dtype
            parameter.grad = original_grad.to(dtype=parameter.data.dtype)
            self._casted_grads.append((parameter, original_grad))

    @override
    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        """Step the optimizer and restore MFSDP gradient dtypes."""
        success = super().step_with_ready_grads()
        self._restore_model_grads()
        return success

    def _restore_model_grads(self) -> None:
        """Undo _copy_model_grads_to_main_grads() and restore the MFSDP gradient dtypes."""
        for parameter, original_grad in self._casted_grads:
            parameter.grad = None
            parameter.grad_dtype = original_grad.dtype
            parameter.grad = original_grad
        self._casted_grads.clear()

    def _copy_main_params_to_model_params(self) -> None:
        """Refresh MFSDP V2 compute weights after updating optimizer weights."""
        sync_model_weights_from_main_weights(self.get_parameters())

    def _copy_model_params_to_main_params(self, state_dict=None) -> None:
        """No-op: model loads already write into MFSDP v2's main weights."""
