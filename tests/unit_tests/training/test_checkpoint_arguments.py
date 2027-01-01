# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The CLI exposes just one persistent checkpoint format."""

from argparse import ArgumentParser

import pytest

from megatron.training import arguments
from megatron.training.argument_utils import checkpoint_config_from_args


def _full_parser():
    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    return parser


def test_full_parser_has_no_duplicate_option_strings():
    seen = {}
    for action in _full_parser()._actions:
        for option in action.option_strings:
            assert option not in seen, option
            seen[option] = action.dest


def test_native_checkpoint_options():
    parser = arguments._add_checkpointing_args(ArgumentParser(allow_abbrev=False))
    policy = checkpoint_config_from_args(parser.parse_args([]))
    assert not hasattr(policy, "ckpt_format")
    assert policy.load_optim and policy.save_optim and policy.load_rng and policy.save_rng
    policy = checkpoint_config_from_args(
        parser.parse_args(
            ["--load", "input", "--save", "output", "--no-save-optim", "--no-load-rng"]
        )
    )
    assert policy.load == "input" and policy.save == "output"
    assert policy.load_optim and not policy.save_optim
    assert policy.save_rng and not policy.load_rng


@pytest.mark.parametrize(
    "args",
    [
        ["--ckpt-format", "torch"],
        ["--ckpt-format", "dcp"],
        ["--ckpt-format", "torch_dist"],
        ["--ckpt-format", "torch_dcp"],
        ["--ckpt-format", "fsdp_dtensor"],
        ["--use-checkpoint-args"],
        ["--custom-manager-class", "unused"],
        ["--ckpt-fully-parallel-load"],
        ["--dist-ckpt-optim-fully-reshardable"],
        ["--async-save"],
        ["--use-persistent-ckpt-worker"],
    ],
)
def test_retired_checkpoint_flags_are_rejected(args):
    parser = arguments._add_checkpointing_args(ArgumentParser(allow_abbrev=False))
    with pytest.raises(SystemExit):
        parser.parse_args(args)
