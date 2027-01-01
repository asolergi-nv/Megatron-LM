# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Optimizer and gradient-buffer contracts for DSv4's grouped projection."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from megatron.core.extensions.te_batched_linear import TEBatchedLinear
from megatron.core.transformer.module import MegatronModule


def _initialize(weight):
    with torch.no_grad():
        weight.copy_(
            torch.linspace(-0.27, 0.23, weight.numel(), device=weight.device).view_as(weight)
        )


@pytest.mark.single_rank
@pytest.mark.parametrize(
    "mfsdp,mxfp8,missing_plane,requires_grad,rejected",
    [
        (True, True, "data", True, True),
        (True, True, "scale", True, True),
        (True, True, None, True, False),  # Replicated compute weights keep both planes.
        (False, True, None, True, False),  # Ordinary DDP.
        (True, False, None, True, False),  # BF16 primary weights.
        (True, True, "data", False, False),  # No backward needs columnwise weights.
    ],
)
def test_native_projection_phase_sharded_mxfp8_boundary(
    monkeypatch, mfsdp, mxfp8, missing_plane, requires_grad, rejected
):
    """Reject the unsupported storage phase before making a view or entering TE."""
    if TEBatchedLinear is None:
        pytest.skip("Transformer Engine BatchedLinear is unavailable")
    from megatron.core.extensions import te_batched_linear as adapter

    class QuantizedWeight:
        _columnwise_data = None if missing_plane == "data" else object()
        _columnwise_scale_inv = None if missing_plane == "scale" else object()

    monkeypatch.setattr(adapter, "MXFP8TensorStorage", QuantizedWeight)
    weight = QuantizedWeight() if mxfp8 else SimpleNamespace()
    if mfsdp:
        weight._mfsdp_parameter_group = object()
    calls = []
    operation = object()

    def grouped_operation():
        calls.append("view")
        return operation

    def te_forward(actual_operation, ctx, input_):
        assert actual_operation is operation
        calls.append("TE")
        return input_

    monkeypatch.setattr(adapter.BatchedLinear, "op_forward", te_forward)
    projection = SimpleNamespace(weight=weight, _grouped_operation=grouped_operation)
    ctx = SimpleNamespace(requires_grad=requires_grad)
    input_ = object()
    if rejected:
        with pytest.raises(NotImplementedError, match="MFSDPv2 phase-sharded MXFP8"):
            TEBatchedLinear.op_forward(projection, ctx, input_)
        assert not calls
    else:
        assert TEBatchedLinear.op_forward(projection, ctx, input_) is input_
        assert calls == ["view", "TE"]


class _Projection(MegatronModule):
    """Small real training model isolating the grouped projection's optimizer owner."""

    def __init__(self, config, backend) -> None:
        super().__init__(config)
        self.recipe = None
        if backend == "fallback":
            self.weight = torch.nn.Parameter(
                torch.empty(128, 64, device="cuda", dtype=torch.bfloat16)
            )
            _initialize(self.weight)
            self.projection = None
            return
        if TEBatchedLinear is None:
            pytest.skip(
                "Transformer Engine BatchedLinear is unavailable; fallback is tested separately"
            )
        import transformer_engine.common.recipe as recipes
        import transformer_engine.pytorch as te

        if backend == "primary_mxfp8":
            available, reason = te.is_mxfp8_available(return_reason=True)
            if not available:
                pytest.skip(reason)
            self.recipe = recipes.MXFP8BlockScaling(fp8_format=recipes.Format.E4M3)
        init_context = (
            te.quantized_model_init(
                enabled=True, recipe=self.recipe, preserve_high_precision_init_val=True
            )
            if self.recipe is not None
            else nullcontext()
        )
        with init_context:
            self.projection = TEBatchedLinear(
                2,
                64,
                64,
                input_batch_dim=-2,
                bias=False,
                dtype=torch.bfloat16,
                device="cuda",
                accumulate_into_main_grad=True,
                save_original_input=True,
                init_method=_initialize,
            )

    def projection_weight(self):
        return self.weight if self.projection is None else self.projection.weight

    def forward(self, inputs):
        if self.projection is None:
            return torch.einsum("...gd,grd->...gr", inputs, self.weight.view(2, 64, 64))
        if self.recipe is None:
            return self.projection(inputs)
        import transformer_engine.pytorch as te

        with te.autocast(enabled=True, recipe=self.recipe):
            return self.projection(inputs)
