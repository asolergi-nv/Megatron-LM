# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Behavioral coverage for RNG policy after legacy argument construction."""

from argparse import ArgumentParser, Namespace
from dataclasses import asdict, fields
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from megatron.core.transformer import TransformerConfig
from megatron.training import arguments, global_vars, initialize
from megatron.training.argument_utils import inference_cfg_container_from_args
from megatron.training.config.common_config import RNGConfig
from megatron.training.models import GPTModelConfig


def _args_without_rng():
    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args([])
    args.rank = 0
    args.world_size = 1
    for item in fields(RNGConfig):
        delattr(args, item.name)
    return args


@pytest.mark.parametrize("enabled", [False, True])
def test_tracker_cli_flags_populate_rng_config(enabled):
    from megatron.training.argument_utils import _default_config_from_args

    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args(["--te-rng-tracker", "--inference-rng-tracker"] if enabled else [])
    assert args.te_rng_tracker is enabled
    assert args.inference_rng_tracker is enabled
    config = _default_config_from_args(RNGConfig, args)
    assert asdict(config) == {
        "seed": 1234,
        "data_parallel_random_init": False,
        "te_rng_tracker": enabled,
        "inference_rng_tracker": enabled,
    }


@pytest.mark.parametrize("model_kind", ["gpt", "hybrid"])
@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize("te_tracker", [False, True])
@pytest.mark.parametrize("inference_tracker", [False, True])
def test_container_derives_tracker_fields_one_way(
    monkeypatch, run_config, model_kind, inference, te_tracker, inference_tracker
):
    from megatron.core.transformer import TransformerConfig
    from megatron.training.config import (
        CheckpointConfig,
        InferenceConfigContainer,
        InferenceSetupConfig,
    )
    from megatron.training.models import GPTModelConfig, HybridModelConfig

    transformer = TransformerConfig(
        num_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        use_te_rng_tracker=not te_tracker,
        inference_rng_tracker=not inference_tracker,
    )
    model_cls = GPTModelConfig if model_kind == "gpt" else HybridModelConfig
    model = model_cls(transformer=transformer, vocab_size=128, seq_length=16)
    cfg = (
        InferenceConfigContainer(
            model=model, checkpoint=CheckpointConfig(), inference=InferenceSetupConfig()
        )
        if inference
        else run_config
    )
    cfg.model = model
    cfg.rng = RNGConfig(te_rng_tracker=te_tracker, inference_rng_tracker=inference_tracker)
    if not inference:
        cfg.train.micro_batch_size = 1
    before = asdict(cfg.rng)
    for _ in range(2):
        cfg.validate()
        assert transformer.use_te_rng_tracker is not te_tracker
        assert transformer.inference_rng_tracker is not inference_tracker
        assert asdict(cfg.rng) == before
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", Namespace(world_size=1))
    cfg.finalize()
    assert transformer.use_te_rng_tracker is te_tracker
    assert transformer.inference_rng_tracker is inference_tracker
    assert asdict(cfg.rng) == before


def test_native_cuda_graph_requirement_is_resolved_before_seeding(monkeypatch, run_config):
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", Namespace(world_size=1))
    from megatron.core.transformer import TransformerConfig
    from megatron.training.models import GPTModelConfig

    transformer = TransformerConfig(num_layers=2, hidden_size=32, num_attention_heads=4)
    transformer.cuda_graph_impl = "transformer_engine"
    run_config.model = GPTModelConfig(transformer=transformer, vocab_size=128, seq_length=16)
    run_config.rng = RNGConfig()
    run_config.train.micro_batch_size = 1
    run_config.validate()
    assert run_config.rng.te_rng_tracker is False
    run_config.finalize()
    assert run_config.rng.te_rng_tracker is True
    assert transformer.use_te_rng_tracker is True
    run_config.validate()
    assert run_config.rng.te_rng_tracker is True


@pytest.mark.parametrize("yaml", [False, True])
@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_shared_config_factories_use_run_rng_after_bootstrap(
    monkeypatch, run_config, yaml, registered, enabled
):
    import torch

    from megatron.core.transformer import TransformerConfig
    from megatron.training.argument_utils import core_transformer_config_from_args
    from megatron.training.yaml_arguments import core_transformer_config_from_yaml

    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args([])
    args.params_dtype = torch.float32
    args.num_layers, args.hidden_size, args.num_attention_heads = 2, 32, 4
    args.te_rng_tracker = args.inference_rng_tracker = not enabled if registered else enabled
    if yaml:
        args.language_model = Namespace(
            **vars(TransformerConfig(num_layers=2, hidden_size=32, num_attention_heads=4))
        )
        args.language_model.activation_func = "gelu"
        args.language_model.embedding_init_method = "xavier_uniform"
        args.model_parallel = Namespace()
    run_config.rng = RNGConfig(te_rng_tracker=enabled, inference_rng_tracker=enabled)
    if not registered:
        monkeypatch.setattr(global_vars, "_GLOBAL_RUN_CONFIG", None)
    factory = core_transformer_config_from_yaml if yaml else core_transformer_config_from_args
    config = factory(args)
    assert config.use_te_rng_tracker is enabled
    assert config.inference_rng_tracker is enabled
    assert args.te_rng_tracker is (not enabled if registered else enabled)
    if registered:
        del args.te_rng_tracker, args.inference_rng_tracker
        config = factory(args)
        assert config.use_te_rng_tracker is enabled
        assert config.inference_rng_tracker is enabled


@pytest.mark.parametrize("te_tracker", [False, True])
@pytest.mark.parametrize("inference_tracker", [False, True])
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("skip", [False, True])
def test_initialization_uses_owner_and_preserves_deferred_seeding(
    monkeypatch, lazy, skip, te_tracker, inference_tracker, run_config
):
    args = _args_without_rng()
    cfg = inference_cfg_container_from_args(args, build_model_config=False)
    monkeypatch.setattr(global_vars, "_GLOBAL_RUN_CONFIG", cfg)
    cfg.dist.lazy_mpu_init = lazy
    monkeypatch.setattr(initialize, "get_args", lambda: args)
    for name in (
        "initialize_runtime_services",
        "setup_logging",
        "initialize_rerun_state_machine",
        "_initialize_distributed",
        "_init_autoresume",
        "set_default_log_ranks",
        "print_rank_0",
    ):
        monkeypatch.setattr(initialize, name, Mock())
    monkeypatch.setattr(initialize.mpu, "set_tensor_model_parallel_world_size", Mock())
    monkeypatch.setattr(initialize.mpu, "set_tensor_model_parallel_rank", Mock())
    seed = Mock()
    monkeypatch.setattr(initialize, "_set_random_seed", seed)
    rng = RNGConfig(
        seed=919,
        data_parallel_random_init=True,
        te_rng_tracker=te_tracker,
        inference_rng_tracker=inference_tracker,
    )
    cfg.rng = rng
    finish = initialize.initialize_megatron(
        allow_no_cuda=True, skip_random_seed=skip, skip_dependency_compilation=True
    )
    assert cfg._finalized
    if lazy:
        seed.assert_not_called()
        finish()
    if skip:
        seed.assert_not_called()
    else:
        assert seed.call_args.args == (919, True, te_tracker, inference_tracker)
    assert not hasattr(args, "seed")


@pytest.mark.parametrize("dp_random", [False, True])
def test_parallel_seed_offsets_are_unchanged(monkeypatch, dp_random):
    pp, dp = object(), object()
    monkeypatch.setattr(initialize, "get_pg_rank", lambda group: 2 if group is pp else 3)
    python_seed, numpy_seed, torch_seed = Mock(), Mock(), Mock()
    monkeypatch.setattr(initialize.random, "seed", python_seed)
    monkeypatch.setattr(initialize.np.random, "seed", numpy_seed)
    monkeypatch.setattr(initialize.torch, "manual_seed", torch_seed)
    monkeypatch.setattr(initialize.torch.cuda, "device_count", lambda: 0)
    initialize._set_random_seed(101, dp_random, pp_group=pp, dp_group=dp)
    for seeded in (python_seed, numpy_seed, torch_seed):
        seeded.assert_called_once_with(301 + (30 if dp_random else 0))


@pytest.mark.parametrize("seed", [None, 0, -1])
def test_invalid_seed_rejected_by_container_validation(seed, run_config):
    rng = RNGConfig(seed=seed)
    run_config.rng = rng
    with pytest.raises(ValueError, match="positive integer"):
        run_config.validate()
    with pytest.raises(ValueError, match="positive integer"):
        initialize._set_random_seed(rng.seed)


def test_cached_logits_identity_uses_dataset_seed_not_legacy_args(monkeypatch, run_config):
    from megatron.training.distillation import utils

    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", None)
    run_config.train.train_samples = 16
    run_config.data.dataset = SimpleNamespace(random_seed=123, blend=None, blend_per_split=None)
    run_config.rng.seed = 123
    first_hash, first_fields = utils.compute_dataset_hash()
    assert utils.compute_dataset_hash() == (first_hash, first_fields)
    assert first_fields["seed"] == 123
    run_config.rng.seed = 124
    assert utils.compute_dataset_hash() == (first_hash, first_fields)
    run_config.data.dataset.random_seed = 124
    second_hash, second_fields = utils.compute_dataset_hash()
    assert second_fields["seed"] == 124
    assert first_hash != second_hash
