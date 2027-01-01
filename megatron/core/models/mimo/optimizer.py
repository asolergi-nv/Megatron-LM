# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Optimizer for MIMO models with heterogeneous parallelism."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch

from megatron.core.optimizer.clip_grads import clip_grad_by_total_norm_fp32
from megatron.core.optimizer.optimizer import MegatronOptimizer
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import unwrap_model

if TYPE_CHECKING:
    from megatron.core.hyper_comm_grid import HyperCommGrid
    from megatron.core.models.mimo.model.base import MimoModel


@dataclass
class ModuleOptimizerInfo:
    """Optimizer info for a single module."""

    optimizer: Optional[MegatronOptimizer]
    grid: Optional[HyperCommGrid]
    pg_collection: Optional[ProcessGroupCollection]
    is_active: bool


class MimoOptimizer(MegatronOptimizer):
    """
    Optimizer for MimoModel with heterogeneous parallelism.

    Each module gets its own optimizer. Global gradient norm is computed
    across all modules via all_reduce MAX.
    """

    def __init__(self, module_infos: Dict[str, ModuleOptimizerInfo], config: OptimizerConfig):
        self.module_infos = module_infos
        self.config = config
        self._active_optimizers: List[MegatronOptimizer] = [
            info.optimizer
            for info in module_infos.values()
            if info.is_active and info.optimizer is not None
        ]
        self.is_stub_optimizer = len(self._active_optimizers) == 0
        self.optimizer = None  # Base class compat

    @torch.no_grad()
    def prepare_grads(self) -> bool:
        """Prepare gradients for all active module optimizers."""
        found_inf = False
        for opt in self._active_optimizers:
            found_inf |= opt.prepare_grads()
        return found_inf

    @torch.no_grad()
    def get_grad_norm(self) -> float:
        """Compute global gradient norm across all modules via all_reduce MAX."""
        num_modules = len(self.module_infos)
        norm_sq = torch.zeros(num_modules, device="cuda", dtype=torch.float32)

        for i, (name, info) in enumerate(sorted(self.module_infos.items())):
            if info.is_active and info.optimizer:
                module_norm = info.optimizer.get_grad_norm()
                if module_norm is not None:
                    module_norm = torch.as_tensor(
                        module_norm, device=norm_sq.device, dtype=norm_sq.dtype
                    ).reshape(())
                    norm_sq[i].copy_(module_norm.square())

        torch.distributed.all_reduce(norm_sq, op=torch.distributed.ReduceOp.MAX)
        return torch.sqrt(norm_sq.sum()).item()

    @torch.no_grad()
    def step(self) -> Tuple[bool, Optional[float], Optional[int]]:
        """Run one optimizer step across all active module optimizers."""
        found_inf = self.prepare_grads()
        # Synchronize found_inf across all ranks to prevent deadlock:
        # if encoder ranks detect inf but LLM ranks don't, the early return
        # would skip the all_reduce in get_grad_norm(), causing a hang.
        found_inf_tensor = torch.tensor([found_inf], dtype=torch.float32, device="cuda")
        torch.distributed.all_reduce(found_inf_tensor, op=torch.distributed.ReduceOp.MAX)
        found_inf = found_inf_tensor.item() > 0
        if found_inf:
            return False, None, None

        grad_norm = self.get_grad_norm()

        # Clip with global norm
        for opt in self._active_optimizers:
            if getattr(opt, "is_stub_optimizer", False):
                continue
            params = opt.get_parameters()
            if params and opt.config.clip_grad > 0.0:
                clip_grad_by_total_norm_fp32(
                    params,
                    max_norm=opt.config.clip_grad,
                    total_norm=grad_norm,
                    use_decoupled_grad=opt.config.use_precision_aware_optimizer,
                )

        num_zeros = self.count_zeros() if self.config.log_num_zeros_in_grad else None
        success = self.step_with_ready_grads()

        # Reduce update success across the world (MIN) so disjoint-grid ranks agree.
        success_tensor = torch.tensor([1 if success else 0], dtype=torch.int, device="cuda")
        torch.distributed.all_reduce(success_tensor, op=torch.distributed.ReduceOp.MIN)
        success = bool(success_tensor.item())

        return success, grad_norm, num_zeros

    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        """Step active optimizers after gradients have been prepared."""
        success = True
        for opt in self._active_optimizers:
            success &= opt.step_with_ready_grads()
        return success

    def zero_grad(self, set_to_none: bool = True):
        """Clear gradients on all active module optimizers."""
        for opt in self._active_optimizers:
            opt.zero_grad(set_to_none)

    @property
    def chained_optimizers(self) -> List[MegatronOptimizer]:
        """Expose leaf optimizers to stock training, checkpoint, and rerun lifecycle hooks."""
        optimizers = []
        for opt in self._active_optimizers:
            optimizers.extend(getattr(opt, 'chained_optimizers', [opt]))
        return optimizers

    def prepare_model_params_for_param_sync(self) -> None:
        """Stage parameters for explicit synchronization in all active module optimizers."""
        for opt in self._active_optimizers:
            opt.prepare_model_params_for_param_sync()

    def quantize_and_sync_model_params_from_main_params(self) -> None:
        """Re-derive model params from main params in all active module optimizers."""
        for opt in self._active_optimizers:
            opt.quantize_and_sync_model_params_from_main_params()

    def get_loss_scale(self) -> torch.Tensor:
        """Return the loss scale tensor from the first active optimizer."""
        if self._active_optimizers:
            return self._active_optimizers[0].get_loss_scale()
        return torch.tensor([1.0], dtype=torch.float32, device="cuda")

    def count_zeros(self) -> int:
        """Count zero gradients per module (world-MAX so disjoint grids agree), then sum."""
        module_counts = torch.zeros(len(self.module_infos), device="cuda", dtype=torch.int64)
        for index, (_, info) in enumerate(sorted(self.module_infos.items())):
            if info.is_active and info.optimizer is not None:
                module_counts[index] = info.optimizer.count_zeros()
        torch.distributed.all_reduce(module_counts, op=torch.distributed.ReduceOp.MAX)
        return int(module_counts.sum().item())

    @property
    def param_groups(self) -> List[dict]:
        """Combined param groups from all active module optimizers."""
        groups = []
        for opt in self._active_optimizers:
            groups.extend(opt.param_groups)
        return groups

    # Checkpointing

    def state_dict(self):
        """Return per-module optimizer state dicts."""
        return {
            name: info.optimizer.state_dict() if info.is_active and info.optimizer else None
            for name, info in self.module_infos.items()
        }

    def load_state_dict(self, state_dict: Dict):
        """Restore each active optimizer from its corresponding module."""
        for name, info in self.module_infos.items():
            if info.is_active and info.optimizer is not None:
                info.optimizer.load_state_dict(state_dict[name])

    def reload_model_params(self, state_dict=None):
        """Reload model parameters in all active module optimizers."""
        for opt in self._active_optimizers:
            opt.reload_model_params(state_dict)


def _optimizer_config_for_module(
    config: OptimizerConfig, module: torch.nn.Module
) -> OptimizerConfig:
    """Derive an optimizer config whose param-gather overlap matches the module's DDP config."""
    ddp_config = getattr(module, 'ddp_config', None)
    if ddp_config is None:
        raise ValueError("Active MIMO modules must be DDP-wrapped before optimizer construction.")
    overlap_param_gather = ddp_config.overlap_param_gather
    return replace(
        config,
        overlap_param_gather=overlap_param_gather,
        overlap_param_gather_with_optimizer_step=(
            config.overlap_param_gather_with_optimizer_step and overlap_param_gather
        ),
    )


def get_mimo_optimizer(mimo_model: "MimoModel", config: OptimizerConfig) -> MimoOptimizer:
    """Create optimizer for MimoModel with heterogeneous parallelism."""
    from megatron.core.optimizer import get_megatron_optimizer

    grid_map = mimo_model.mimo_config.module_to_grid_map
    from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY

    lang_key = MIMO_LANGUAGE_MODULE_KEY

    module_infos: Dict[str, ModuleOptimizerInfo] = {}

    for module_name, grid in grid_map.items():
        optimizer = None
        pg_collection = None
        is_active = False

        if grid.is_current_rank_in_grid():
            if module_name == lang_key:
                module = mimo_model.language_model
            else:
                module = mimo_model.modality_submodules[module_name]

            if module is not None and any(
                parameter.requires_grad for parameter in module.parameters()
            ):
                is_active = True
                pg_collection = getattr(unwrap_model(module), 'pg_collection', None)
                assert (
                    pg_collection is not None
                ), f"Module '{module_name}' must own a ProcessGroupCollection for optimizer setup"
                module_config = _optimizer_config_for_module(config, module)
                assert module.ddp_config.num_distributed_optimizer_instances == 1, (
                    "MIMO optimizer does not yet support "
                    "num_distributed_optimizer_instances > 1. "
                    f"Module '{module_name}' has "
                    f"{module.ddp_config.num_distributed_optimizer_instances} instances."
                )
                optimizer = get_megatron_optimizer(
                    config=module_config,
                    model_chunks=[module],
                    pg_collection=pg_collection,
                    param_group_process_group=pg_collection.intra_dist_opt,
                )

        module_infos[module_name] = ModuleOptimizerInfo(
            optimizer=optimizer, grid=grid, pg_collection=pg_collection, is_active=is_active
        )

    return MimoOptimizer(module_infos, config)
