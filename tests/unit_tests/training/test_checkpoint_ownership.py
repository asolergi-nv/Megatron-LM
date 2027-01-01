# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Checkpoint settings are owned by CheckpointConfig; the CLI and the containers agree on them."""

from argparse import Namespace
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from megatron.training import global_vars, training
from megatron.training.argument_utils import (
    checkpoint_config_from_args,
    inference_cfg_container_from_args,
)
from megatron.training.arguments import parse_args, validate_args
from megatron.training.config import (
    CheckpointConfig,
    InferenceConfigContainer,
    InferenceSetupConfig,
)
from megatron.training.utils import common_utils

MODEL_ARGV = (
    "--num-layers 2 --hidden-size 128 --num-attention-heads 8 --micro-batch-size 1 "
    "--global-batch-size 8 --seq-length 32 --max-position-embeddings 32"
).split()

CLI_CASE = (
    "--save /ckpt/out --save-interval 10 --load /ckpt/in "
    "--no-save-optim --no-load-rng --use-distributed-optimizer"
).split()


def _parsed(*extra):
    with patch("sys.argv", ["test_checkpoint_ownership.py", *MODEL_ARGV, *extra]):
        return parse_args()


def _validated(*extra, defaults=None):
    return validate_args(_parsed(*extra), defaults or {})


def _inference_container(**checkpoint_kwargs):
    return InferenceConfigContainer(
        model=None,
        checkpoint=CheckpointConfig(**checkpoint_kwargs),
        inference=InferenceSetupConfig(),
    )


def test_cli_and_native_settings_match_without_aliasing():
    args = _validated(*CLI_CASE)
    config = checkpoint_config_from_args(args)
    native = CheckpointConfig(
        save="/ckpt/out",
        save_interval=10,
        load="/ckpt/in",
        save_optim=False,
        load_rng=False,
    )
    assert asdict(config) == asdict(native)
    # The section is a snapshot: later edits to args must not leak into it.
    args.save = "/elsewhere"
    args.no_save_optim = False
    assert config.save == "/ckpt/out" and config.save_optim is False


def test_a_sparse_namespace_keeps_the_field_defaults():
    config = checkpoint_config_from_args(Namespace(save="/s", save_interval=3))
    assert config == CheckpointConfig(save="/s", save_interval=3)
    aliased = checkpoint_config_from_args(
        Namespace(save_optim=True, no_save_optim=True)
    )
    assert aliased.save_optim is False


@pytest.mark.parametrize(
    "argv, match",
    [
        (["--save-interval", "-1"], "save_interval must be non-negative"),
        (
            ["--non-persistent-ckpt-type", "local", "--non-persistent-save-interval", "5"],
            "without specifying --local-ckpt-dir",
        ),
        (["--replication"], "requires the value of --replication-jump"),
        (["--replication", "--replication-jump", "2"], "non_persistent_ckpt_type == 'local'"),
        (["--replication-jump", "2"], "without --replication"),
    ],
)
def test_the_section_rejects_what_validate_args_rejected(argv, match):
    """The checkpoint rules validate_args used to assert belong to CheckpointConfig.validate():
    validate_args accepts these inputs, the section and the container a CLI run builds reject
    them with the legacy messages (every entry point validates its container before any service
    starts)."""
    args = _validated(*argv)
    with pytest.raises(AssertionError, match=match):
        checkpoint_config_from_args(args).validate()
    with pytest.raises(AssertionError, match=match):
        inference_cfg_container_from_args(args, build_model_config=False).validate()


def test_validation_accepts_what_validate_args_accepted():
    # A save directory without a periodic interval (unset or 0) is accepted: it saves at the end
    # of training and on the exit paths only, as Megatron-Bridge reads it.
    for argv in (
        [],
        CLI_CASE,
        ["--replication-jump", "0"],  # a zero jump is not a jump
        ["--save", "/s"],
        ["--save", "/s", "--save-interval", "0"],
    ):
        args = _validated(*argv)
        checkpoint_config_from_args(args).validate()
        inference_cfg_container_from_args(args, build_model_config=False).validate()


def test_inference_defaults_apply_before_the_checkpoint_checks():
    defaults = {"no_load_optim": True, "no_load_rng": True}
    args = _validated("--load", "/ckpt", defaults=defaults)
    cfg = inference_cfg_container_from_args(args, build_model_config=False)
    cfg.validate()
    assert not cfg.checkpoint.load_optim and not cfg.checkpoint.load_rng

def test_training_requires_distributed_adam(run_config):
    run_config.checkpoint.save = "/ckpt"
    run_config.optimizer.use_distributed_optimizer = False
    with pytest.raises(ValueError, match="distributed Adam"):
        run_config._validate_checkpoint()
    run_config.optimizer.use_distributed_optimizer = True
    run_config.optimizer.optimizer = "adam"
    run_config._validate_checkpoint()


@pytest.fixture
def warnings_log(monkeypatch):
    from megatron.training import utils

    log = []
    monkeypatch.setattr(utils, "warn_rank_0", lambda message, rank=None: log.append(message))
    return log


@pytest.mark.parametrize("skip", ["skip_train", "rl_skip_optimizer"])
def test_the_invalid_combinations_are_errors_not_flips(monkeypatch, run_config, warnings_log, skip):
    with pytest.raises(AssertionError, match="without --replication"):
        _inference_container(replication_jump=3).validate()
    # A zero jump is not "a jump".
    zero_jump = _inference_container(replication_jump=0)
    zero_jump.validate()
    zero_jump.finalize()
    assert zero_jump.checkpoint.replication_jump == 0
    # A run that builds no optimizer has no optimizer state to load: --skip-train (under an RL
    # step too) and --rl-skip-optimizer disable the load, once.
    run_config.validation.skip_train = skip == "skip_train"
    run_config.rl.perform_rl_step = True
    run_config.rl.rl_skip_optimizer = skip == "rl_skip_optimizer"
    run_config.train.micro_batch_size = 1
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", Namespace(batch_parallel_size=1))
    monkeypatch.setattr(type(run_config), "_validate_rl_config", lambda *a, **k: None)
    run_config.finalize()
    assert run_config.checkpoint.load_optim is False
    assert warnings_log == ['enabling --no-load-optim: the run builds no optimizer.']


@pytest.mark.parametrize("section_saves", [False, True])
def test_autoresume_saves_only_when_the_section_has_a_save_directory(
    monkeypatch, run_config, section_saves
):
    run_config.checkpoint.save = "/section/save" if section_saves else None
    args = _validated()
    args.save = None if section_saves else "/namespace/save"
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", args)
    autoresume = SimpleNamespace(termination_requested=lambda: True, request_resume=Mock())
    monkeypatch.setattr(common_utils, "get_adlr_autoresume", lambda: autoresume)
    monkeypatch.setattr(common_utils.torch.distributed, "barrier", Mock())
    monkeypatch.setattr(common_utils.torch.distributed, "get_rank", lambda: 0)
    save = Mock()
    with pytest.raises(SystemExit):
        common_utils.check_adlr_autoresume_termination(save)
    assert save.called is section_saves


def test_fault_tolerance_sees_the_finalized_checkpoint_policy(monkeypatch, run_config):
    """Fault tolerance observes the synchronous checkpoint policy for this run."""
    run_config.checkpoint = CheckpointConfig(save="/ckpt/out", exit_on_missing_checkpoint=True)
    run_config.optimizer.use_distributed_optimizer = True
    run_config.train.micro_batch_size = 1
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", Namespace(batch_parallel_size=1))
    monkeypatch.setattr(run_config, "_validate_rl_config", lambda *a, **k: None)
    seen = []

    class StopAtFaultTolerance(Exception):
        pass

    def setup(config, *, checkpoint_dir, async_save):
        assert config is run_config.fault_tolerance
        assert checkpoint_dir == run_config.checkpoint.save
        assert async_save is False
        seen.append(global_vars.get_run_config().checkpoint.exit_on_missing_checkpoint)
        raise StopAtFaultTolerance  # Before initialize_megatron.

    monkeypatch.setattr(training.ft_integration, "setup", setup)
    with patch("megatron.training.utils.warn_rank_0"), pytest.raises(StopAtFaultTolerance):
        training.pretrain(run_config, None, None, None)
    assert seen == [True] and run_config._finalized


@pytest.fixture
def msc_installed(monkeypatch):
    """A stand-in for the multistorageclient package; the flag starts and ends disabled."""
    from megatron.core import msc_utils

    monkeypatch.setattr(msc_utils, "msc", object())
    monkeypatch.setattr(msc_utils.MultiStorageClientFeature, "_enabled", False)
    return msc_utils.MultiStorageClientFeature


@pytest.mark.parametrize(
    "argv, enabled",
    [([], False), (["--enable-msc"], True), (["--enable-msc", "--disable-msc"], False)],
)
def test_the_cli_applies_the_msc_policy_it_parses(msc_installed, argv, enabled):
    """``--enable-msc`` turns the process-wide flag on at parse time; the deprecated
    ``--disable-msc`` still wins. The checkpoint section carries no MSC setting."""
    with patch("megatron.training.arguments.warn_rank_0"):
        args = _validated(*argv)
    assert args.enable_msc is enabled
    assert msc_installed.is_enabled() is enabled
    assert not hasattr(checkpoint_config_from_args(args), "enable_msc")


def test_a_script_keeps_msc_through_fault_tolerance_setup(monkeypatch, msc_installed, run_config):
    """A script that enables MSC itself (through the helper, before any path is read) keeps it on
    through pretrain()'s fault-tolerance setup, which uses explicit config inputs instead of
    re-parsing the command line (that used to re-apply the parser's default and switch MSC off);
    the helper turns it off again for a run without MSC, silently."""
    from megatron.training import ft_integration
    from megatron.training.utils import setup_multi_storage_client

    args = _validated()  # the entry point's arguments: no --enable-msc, no --enable-ft-package
    assert msc_installed.is_enabled() is False  # parse_args applied the CLI's value: off
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", args)
    with patch("megatron.training.utils.common_utils.warn_rank_0") as warn:
        setup_multi_storage_client(True)
        setup_multi_storage_client(True)
    warn.assert_called_once()
    assert msc_installed.is_enabled() is True
    ft_integration.setup(
        run_config.fault_tolerance,
        checkpoint_dir=run_config.checkpoint.save,
        async_save=False,
    )
    assert msc_installed.is_enabled() is True
    with patch("megatron.training.utils.common_utils.warn_rank_0") as warn:
        setup_multi_storage_client(False)
    warn.assert_not_called()
    assert msc_installed.is_enabled() is False


def test_msc_requested_without_the_package_fails_early(monkeypatch):
    from megatron.core import msc_utils
    from megatron.training.utils import setup_multi_storage_client

    monkeypatch.setattr(msc_utils, "msc", None)
    monkeypatch.setattr(msc_utils.MultiStorageClientFeature, "_enabled", False)
    with pytest.raises(RuntimeError, match="multistorageclient package is not installed"):
        setup_multi_storage_client(True)
    assert msc_utils.MultiStorageClientFeature._enabled is False  # left as it was found
    setup_multi_storage_client(False)
    assert msc_utils.MultiStorageClientFeature.is_enabled() is False
