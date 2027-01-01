# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import copy

import pytest
import torch

import megatron.core.optimizer.distrib_optimizer as distrib_optimizer


def _checkpoint_wrapper(optimizer):
    """Use the real checkpoint methods with already allocated CPU Adam state."""
    wrapper = object.__new__(distrib_optimizer.DistributedOptimizer)
    wrapper.optimizer = optimizer
    wrapper.is_stub_optimizer = False
    wrapper.config = distrib_optimizer.OptimizerConfig()
    params = optimizer.param_groups[0]["params"]
    wrapper._checkpoint_params = {p: f"weight{i}" for i, p in enumerate(params)}
    wrapper._checkpoint_groups = [list(wrapper._checkpoint_params.values())]
    for p in params:
        p._checkpoint_main = p
        p._checkpoint_view = distrib_optimizer.checkpoint_view(p, p, 0, 1)
    wrapper.grad_scaler = None
    return wrapper


def _set_gradients(params, iteration):
    for index, param in enumerate(params):
        param.grad = torch.tensor([0.1 * (index + 1) + 0.005 * iteration, -0.2 - 0.007 * iteration])


@pytest.mark.parametrize('param_count', [1, 2, 4])
@pytest.mark.parametrize('foreach', [False, True])
def test_torch_adam_checkpoint_next_update(monkeypatch, param_count, foreach):
    """Restored counters advance once per update and retain Adam bias correction."""
    # Exercise the native Adam fallback even when the CI image has TE/Apex installed.
    monkeypatch.setattr(distrib_optimizer, 'HAVE_APEX_OR_TE', False)
    params = [
        torch.nn.Parameter(torch.tensor([0.5 + index, -0.25 - index]))
        for index in range(param_count)
    ]
    optimizer = torch.optim.Adam(params, lr=0.03, foreach=foreach)
    for iteration in range(1, 13):
        _set_gradients(params, iteration)
        optimizer.step()
    full_state = copy.deepcopy(optimizer.state_dict())
    checkpoint = copy.deepcopy(_checkpoint_wrapper(optimizer).state_dict())

    reference_params = [torch.nn.Parameter(param.detach().clone()) for param in params]
    resumed_params = [torch.nn.Parameter(param.detach().clone()) for param in params]
    reference = torch.optim.Adam(reference_params, lr=0.03, foreach=foreach)
    resumed = torch.optim.Adam(resumed_params, lr=0.03, foreach=foreach)
    reference.load_state_dict(copy.deepcopy(full_state))
    # A fresh optimizer restores its moments and step directly from the named entries.
    _checkpoint_wrapper(resumed).load_state_dict(checkpoint)

    assert all(state['step'].item() == 12 for state in resumed.state.values())
    _set_gradients(reference_params, 13)
    _set_gradients(resumed_params, 13)
    reference.step()
    resumed.step()

    assert all(state['step'].item() == 13 for state in resumed.state.values())
    for actual, expected in zip(resumed_params, reference_params):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for key in ['step', 'exp_avg', 'exp_avg_sq']:
            torch.testing.assert_close(
                resumed.state[actual][key], reference.state[expected][key], rtol=0, atol=0
            )


def test_group_steps_follow_members_when_ownership_changes(monkeypatch):
    """Empty groups have no authoritative step. The new owner uses the previous owner's entry."""
    monkeypatch.setattr(distrib_optimizer, "HAVE_APEX_OR_TE", False)

    def owner(name, step, *, empty_first):
        param = torch.nn.Parameter(torch.ones(2))
        optimizer = torch.optim.Adam([param], lr=0.01)
        wrapper = _checkpoint_wrapper(optimizer)
        wrapper._checkpoint_params[param] = name
        wrapper._checkpoint_groups[0] = [name]
        other = "bias" if name == "weight" else "weight"
        index = 0 if empty_first else 1
        optimizer.param_groups.insert(index, {**optimizer.defaults, "params": []})
        wrapper._checkpoint_groups.insert(index, [other])
        for i in range(step):
            _set_gradients([param], i)
            optimizer.step()
        return wrapper

    first = owner("weight", 3, empty_first=True).state_dict()
    second = owner("bias", 6, empty_first=False).state_dict()
    assert len(first["param_groups"]) == len(second["param_groups"]) == 1
    saved = {
        "param_groups": second["param_groups"] + first["param_groups"],
        "state": {**first["state"], **second["state"]},
    }
    for name, step in (("weight", 3), ("bias", 6)):
        restored = owner(name, 0, empty_first=name == "bias")
        restored.load_state_dict(saved)
        assert restored.state_dict()["param_groups"][0]["step"] == step
        for field in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(
                restored.state_dict()["state"][name][field], saved["state"][name][field]
            )
