# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer, Range
from megatron.core.optimizer.optimizer_config import OptimizerConfig


@pytest.mark.parametrize('dp_rank', [0, 1])
def test_adam_views_exclude_internal_and_final_bucket_padding(dp_rank):
    """The bucket is [weight A, gap, weight B, DP padding], split at element 8."""
    bucket = torch.full((16,), float("nan"))
    start, length = (0, 8) if dp_rank == 0 else (10, 3)
    parameter = torch.nn.Parameter(bucket.narrow(0, start, length))
    parameter.detach().copy_(torch.arange(length))
    dtype = (torch.float32, torch.float32)
    ranges = [
        {
            dtype: [
                {
                    'param_map': {
                        parameter: {
                            'param': Range(0, length),
                            'gbuf_local': Range(start % 8, start % 8 + length),
                        }
                    }
                }
            ]
        }
    ]
    optimizer = DistributedOptimizer.__new__(DistributedOptimizer)
    optimizer.config = OptimizerConfig()
    optimizer.gbuf_ranges = ranges
    optimizer.model_param_gbuf_map = optimizer._build_model_param_gbuf_map(ranges)
    groups = [{'params': [parameter]}]
    optimizer.model_param_group_index_map, _ = optimizer._build_optimizer_group_ranges(
        groups, ranges
    )
    # The FP32 parameter is already the optimizer's live slice of the bucket.
    optimizer.optimizer = torch.optim.Adam(groups)
    optimizer.optimizer.state[parameter] = {
        'exp_avg': torch.ones_like(parameter),
        'exp_avg_sq': torch.full_like(parameter, 2),
    }

    optimizer.is_stub_optimizer = False
    model = torch.nn.Module()
    model.register_parameter("weight", parameter)
    optimizer.model_chunks = [model]
    optimizer._bind_checkpoint_views([[parameter]])
    state = optimizer.state_dict()
    assert state["param_groups"][0]["params"] == ["weight"]
    fields = state["state"]["weight"]
    assert set(fields) == {"exp_avg", "exp_avg_sq"}
    assert parameter._checkpoint_view.data_ptr() == parameter.data_ptr()
    for name, shard in fields.items():
        assert shard.data_ptr() == optimizer.optimizer.state[parameter][name].data_ptr()
        assert shard.global_shape == (length,)
        assert shard.global_offsets == ((0,),)
        assert shard.local_offsets == ((0,),)
        assert shard.local_sizes == ((length,),)
        assert torch.isfinite(shard).all()
