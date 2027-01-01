# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from NVIDIA-NeMo/Megatron-Bridge (Apache-2.0).
# Source: https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/
# c031e61d82dafbe4655a2e2d7e742b88f7e81c3a/src/megatron/bridge/peft/adapter_wrapper.py

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from megatron.core.tensor_parallel import ColumnParallelLinear, RowParallelLinear
from megatron.core.tensor_parallel.mappings import (
    gather_from_tensor_model_parallel_region,
    scatter_to_tensor_model_parallel_region,
)

try:
    from megatron.core.extensions.transformer_engine import TELMHeadColumnParallelLinear

    _COLUMN_PARALLEL_TYPES = (ColumnParallelLinear, TELMHeadColumnParallelLinear)
except ImportError:
    _COLUMN_PARALLEL_TYPES = (ColumnParallelLinear,)



class AdapterWrapper(nn.Module):
    """Abstract base class for wrapping modules with PEFT adapters.

    This class wraps a module and its associated adapter, providing methods for
    managing the state dictionaries of both the main module and the adapter. It does not
    implement the forward method, which must be implemented by concrete subclasses.

    Attributes:
        to_wrap (nn.Module): The main module to be wrapped.
        adapter (nn.Module): The adapter module to be applied.

    Note:
        This class is abstract and cannot be instantiated directly. Subclasses must
        implement the forward method.

    Example:
        class LoRALinear(AdapterWrapper):
            def __init__(self, to_wrap, adapter):
                super().__init__(to_wrap, adapter)

            def forward(self, x):
                return self.to_wrap(x) + self.adapter(x)

        main_module = nn.Linear(100, 100)
        adapter = nn.Linear(100, 100)
        parallel_adapter = LoRALinear(main_module, adapter)
    """

    def __init__(self, to_wrap: nn.Module, adapter: nn.Module, *, pg_collection=None) -> None:
        """Initialize the AdapterWrapper with a main module and adapter.

        Args:
            to_wrap: The main module to be wrapped.
            adapter: The adapter module to be applied.
        """
        super(AdapterWrapper, self).__init__()
        self.to_wrap = to_wrap
        self.adapter = adapter
        self.pg_collection = pg_collection
        self._adapter_enabled = True
        self._base_returns_tuple = True

    def enable_adapter_layers(self) -> None:
        """Enable the adapter layers, allowing them to contribute to the forward pass output."""
        self._adapter_enabled = True

    def disable_adapter_layers(self) -> None:
        """Disable adapters so the forward pass returns only the base module output."""
        self._adapter_enabled = False

    @property
    def config(self):
        """Expose the base configuration to inference's output-head capability checks."""
        return self.to_wrap.config

    @property
    def sequence_parallel(self) -> bool:
        """Expose the output head's current sequence-parallel execution setting."""
        return self.to_wrap.sequence_parallel

    @sequence_parallel.setter
    def sequence_parallel(self, enabled: bool) -> None:
        # Dynamic inference gathers and slices the hidden states before the head.
        # Both branches must skip their gather until inference restores this flag.
        self.to_wrap.sequence_parallel = enabled
        if hasattr(self.adapter, "disable_sequence_parallel_comm"):
            self.adapter.disable_sequence_parallel_comm = not enabled

    @property
    def gather_output(self) -> bool:
        """Report whether the wrapped layer gathers its tensor-parallel output.

        ``GPTModel._postprocess`` and ``HybridModel`` read ``output_layer.gather_output``
        to describe the logits layout to the tensor observation hooks
        (NVIDIA/Megatron-LM#6648). Any wrapper placed in that slot must answer the way
        the wrapped module does. A wrapped layer without the attribute is not
        tensor-parallel, so its output is already replicated.
        """
        return getattr(self.to_wrap, "gather_output", True)

    def base_linear_forward(
        self, x: torch.Tensor, *args: Any, **kwargs: Any
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Run the forward method of the linear module `to_wrap`.

        This method handles the complex return patterns of Megatron's linear layers,
        which can return different combinations of outputs, biases, and layernorm outputs.

        The flow is: x -> [layernorm/identity] -> layernorm_output -> [linear]
        -> linear_output, bias

        Args:
            x: Input tensor.
            *args: Additional positional arguments for the wrapped module.
            **kwargs: Additional keyword arguments for the wrapped module.

        Returns:
            A tuple containing:
                - linear_output: The output from the linear layer
                - bias: The bias term (if present, otherwise None)
                - layernorm_output: The output from layernorm (differs from x only for
                  LayerNormColumnParallelLinear, otherwise equals x)

        Note:
            The wrapped module can return values in four different patterns:
            1. nothing: (out, None)
            2. return_bias: (out, bias)
            3. return_layernorm_output: ((out, ln_out), None)
            4. both: (out, bias, ln_out)
        """
        linear_output = self.to_wrap(x, *args, **kwargs)

        bias = None
        layernorm_output = x

        # Plain nn.Linear (and similar modules) return a bare tensor rather than the
        # Megatron-style tuple. Handle that case without asserting, so the wrapper stays
        # a drop-in for nn.Linear in simple (non-parallel) models. Record the return
        # shape so ``forward`` implementations can mirror it (tensor vs. tuple).
        if isinstance(linear_output, torch.Tensor):
            self._base_returns_tuple = False
            bias = getattr(self.to_wrap, "bias", None)
            return linear_output, bias, layernorm_output

        assert isinstance(linear_output, tuple), (
            f"{self.to_wrap} should return a tensor or a tuple "
            f"but instead returns {type(linear_output).__name__}"
        )
        self._base_returns_tuple = True

        if len(linear_output) == 2:
            linear_output, bias = linear_output
            if isinstance(linear_output, tuple) and len(linear_output) == 2:
                linear_output, layernorm_output = linear_output
        elif len(linear_output) == 3:
            linear_output, bias, layernorm_output = linear_output

        if isinstance(self.to_wrap, RowParallelLinear) and not self.to_wrap.input_is_parallel:
            # The base scatters internally; its adapter needs the same rank-local input.
            layernorm_output = scatter_to_tensor_model_parallel_region(
                layernorm_output, group=self.to_wrap.tp_group
            )
        return linear_output, bias, layernorm_output

    def adapter_forward(
        self, adapter: nn.Module, x: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        """Run an adapter with the wrapped module's forwarded arguments."""

        parameter = next(adapter.parameters())
        return adapter(x.to(dtype=parameter.dtype), *args, **kwargs).to(dtype=x.dtype)

    def gather_adapter_output(self, output: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """Match a column-parallel base's static or runtime output gathering."""
        if isinstance(self.to_wrap, _COLUMN_PARALLEL_TYPES):
            runtime_gather = kwargs.get("runtime_gather_output", args[1] if len(args) > 1 else None)
            gather = self.to_wrap.gather_output if runtime_gather is None else runtime_gather
            if gather:
                output = gather_from_tensor_model_parallel_region(
                    output, group=self.to_wrap.tp_group
                )
        return output

    def state_dict(
        self,
        destination: Optional[Dict[str, Any]] = None,
        prefix: str = "",
        keep_vars: bool = False,
    ) -> Dict[str, Any]:
        """Retrieve the state dictionary of the wrapped module and adapter.

        This method overrides the default state_dict behavior to include both
        the main module's state and the adapter's state under a special 'adapter' prefix.

        Args:
            destination: A dictionary to store the state. If None, a new
                        dictionary is created. Defaults to None.
            prefix: A prefix added to parameter and buffer names. Defaults to ''.
            keep_vars: If True, returns variables instead of tensor values.
                      Defaults to False.

        Returns:
            The state dictionary containing both the main module and adapter states.
        """
        if destination is None:
            destination = {}

        # Get state dict of the main module
        self.to_wrap.state_dict(destination=destination, prefix=prefix, keep_vars=keep_vars)

        # Store adapter state dict under the "adapter" prefix in the destination dict
        self.adapter.state_dict(
            destination=destination, prefix=f"{prefix}adapter.", keep_vars=keep_vars
        )
        return destination

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # state_dict() deliberately keeps the base checkpoint's original keys.
        # Route those entries to the registered child on load as well, including
        # mutable FP8 history in an otherwise frozen base layer.
        for key in list(state_dict):
            if key.startswith(prefix):
                name = key[len(prefix) :]
                if not name.startswith(("adapter.", "to_wrap.")):
                    state_dict[f"{prefix}to_wrap.{name}"] = state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
