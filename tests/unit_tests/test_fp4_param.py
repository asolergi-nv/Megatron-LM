# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import os
import sys
from datetime import timedelta

import pytest
import torch
from transformer_engine.pytorch.fp8 import check_nvfp4_support

import megatron.core.parallel_state as ps
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.enums import ModelType
from megatron.core.fp4_utils import is_grouped_nvfp4tensor, is_nvfp4tensor
from megatron.core.fp8_utils import is_mxfp8tensor
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.num_microbatches_calculator import destroy_num_microbatches_calculator
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.utils import is_te_min_version
from megatron.training.argument_utils import pretrain_cfg_container_from_args
from megatron.training.arguments import core_transformer_config_from_args, parse_args, validate_args
from megatron.training.global_vars import (
    destroy_global_vars,
    get_args,
    initialize_runtime_services,
    set_args,
    set_run_config,
)
from megatron.training.training import (
    get_model,
    setup_model_and_optimizer,
    should_disable_forward_pre_hook,
)
from megatron.training.utils import get_device_arch_version
from tests.unit_tests.test_utilities import Utils

cuda_graph_supported = False
reason_for_no_cuda_graph = ""
try:
    from transformer_engine.pytorch.tensor.utils import post_all_gather_processing

    if is_te_min_version("2.10.0"):
        cuda_graph_supported = True
    else:
        reason_for_no_cuda_graph = "Need newer TransformerEngine"
except ImportError:
    reason_for_no_cuda_graph = "Need newer TransformerEngine"


def enable_forward_pre_hook(model_chunks):
    for model_chunk in model_chunks:
        assert isinstance(model_chunk, DDP)
        model_chunk.enable_forward_pre_hook()


def disable_forward_pre_hook(model_chunks, param_sync=True):
    for model_chunk in model_chunks:
        assert isinstance(model_chunk, DDP)
        model_chunk.disable_forward_pre_hook(param_sync=param_sync)


_SEED = 1234

# examples/quantization/fp4_experts_mxfp8_other_linears.yaml: routed experts keep the FP4 recipe,
# the other linears run in MXFP8.
_EXPERTS_FP4_OTHERS_MXFP8_YAML = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "examples",
    "quantization",
    "fp4_experts_mxfp8_other_linears.yaml",
)


def _experts_fp4_others_mxfp8_recipe(path, mxfp8_params: bool) -> str:
    """Writes the example recipe to path; without mxfp8_params the MXFP8 linears keep BF16
    params. Returns path."""
    import yaml

    with open(_EXPERTS_FP4_OTHERS_MXFP8_YAML) as f:
        recipe = yaml.safe_load(f)
    if not mxfp8_params:
        training = recipe["configs"]["mxfp8"]["training_recipe"]
        del training["fp8_param"], training["param_storage_follows_model_init"]
    with open(path, "w") as f:
        yaml.safe_dump(recipe, f, sort_keys=False)
    return str(path)


def _recipe_has_mxfp8_params(args) -> bool:
    import yaml

    with open(args.te_precision_config_file) as f:
        training = yaml.safe_load(f)["configs"]["mxfp8"]["training_recipe"]
    return bool(training.get("fp8_param", False))


is_nvfp4_available, reason_for_no_nvfp4 = check_nvfp4_support()


class TestFP4Param:

    def setup_method(self, method):
        # FP4 GEMM requires dimensions to be multiples of 64
        self.seq_length = 512
        self.micro_batch_size = 2
        os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'

    def teardown_method(self, method):
        Utils.destroy_model_parallel()
        destroy_global_vars()
        destroy_num_microbatches_calculator()

    def model_provider(
        self,
        pre_process=True,
        post_process=True,
        layer_spec_fn=get_gpt_layer_with_transformer_engine_spec,
        **config_kwargs,
    ):
        model_parallel_cuda_manual_seed(_SEED)
        args = get_args()
        config = core_transformer_config_from_args(args)
        transformer_layer_spec = layer_spec_fn(
            num_experts=args.num_experts, moe_grouped_gemm=args.moe_grouped_gemm
        )
        return GPTModel(
            config=config,
            transformer_layer_spec=transformer_layer_spec,
            vocab_size=args.vocal_size,
            max_sequence_length=args.max_position_embeddings,
            pre_process=pre_process,
            post_process=post_process,
            fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
            parallel_output=True,
            share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
            position_embedding_type=args.position_embedding_type,
            rotary_percent=args.rotary_percent,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def create_test_args(
        self, tp, sequence_length, micro_batch_size, inference, fp4_param_gather, **kwargs
    ):
        destroy_global_vars()
        destroy_num_microbatches_calculator()

        sys.argv = ['test_fp4_param.py']
        args = parse_args()
        args.num_layers = 4
        args.vocal_size = 128800
        args.hidden_size = 256
        args.num_attention_heads = 8
        args.max_position_embeddings = 512
        args.micro_batch_size = micro_batch_size
        args.create_attention_mask_in_dataloader = True
        args.seq_length = sequence_length
        args.tensor_model_parallel_size = tp
        args.sequence_parallel = True if tp > 1 else False
        args.pipeline_model_parallel_size = 1
        args.context_parallel_size = 1
        args.train_iters = 10
        args.lr = 3e-5
        args.bf16 = True
        args.add_bias_linear = False
        args.swiglu = True
        args.use_distributed_optimizer = not inference
        args.attention_backend = "unfused"
        # FP4 settings
        args.fp4 = "e2m1"
        args.fp4_recipe = "nvfp4"
        args.fp4_param_gather = fp4_param_gather
        args.ddp_bucket_size = 40960

        # CUDA graph settings (must be set before kwargs to allow override)
        if kwargs.get("enable_cuda_graph", False):
            args.cuda_graph_impl = "transformer_engine"
            args.cuda_graph_warmup_steps = 0
            args.cuda_graph_modules = "full"

        for key, value in kwargs.items():
            if key == "enable_cuda_graph":
                continue  # Already handled above
            assert hasattr(args, key)
            setattr(args, key, value)

        validate_args(args)
        set_args(args)
        # Temporary args/config duplication during the training-loop refactor:
        # migrated settings use config; remaining settings still use legacy args.
        cfg = pretrain_cfg_container_from_args(args)
        set_run_config(cfg)
        # Finalization resolves the scheduler step fields that setup_model_and_optimizer reads.
        cfg.finalize()
        initialize_runtime_services(args, build_tokenizer=False, training=True)
        return args

    def get_batch(self, seq_length, micro_batch_size):
        data = list(range(seq_length))
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        labels = 1 + torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        position_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, seq_length, seq_length), dtype=bool
        ).cuda()
        loss_mask = torch.ones(seq_length).repeat((micro_batch_size, 1)).cuda()
        return input_ids, labels, position_ids, attention_mask, loss_mask

    def run_eval_transition(self, args, model_chunks, optimizer, batch):
        input_ids, labels, position_ids, attention_mask, loss_mask = batch

        if should_disable_forward_pre_hook(args, optimizer):
            disable_forward_pre_hook(model_chunks, param_sync=True)

        model_chunks[0].eval()
        model_chunks[0].set_is_first_microbatch()
        with torch.no_grad():
            eval_output = model_chunks[0].forward(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                labels=labels,
                loss_mask=loss_mask,
            )
        eval_loss = eval_output.mean()
        model_chunks[0].train()

        if should_disable_forward_pre_hook(args, optimizer):
            enable_forward_pre_hook(model_chunks)

        return eval_loss.item()

    def _run_test_helper(
        self,
        tp_size,
        inference: bool = False,
        fp4_param_gather: bool = True,
        eval_transition: bool = False,
        **kwargs,
    ):
        """Test fp4_param with gpt_model."""
        args = self.create_test_args(
            tp_size, self.seq_length, self.micro_batch_size, inference, fp4_param_gather, **kwargs
        )

        set_args(args)
        torch.manual_seed(_SEED)
        ep_size = kwargs.get("expert_model_parallel_size", 1)
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size, expert_model_parallel_size=ep_size
        )
        input_ids, labels, position_ids, attention_mask, loss_mask = self.get_batch(
            self.seq_length, self.micro_batch_size
        )
        if inference:
            gpt_model = get_model(
                self.model_provider, ModelType.encoder_or_decoder, wrap_with_ddp=False
            )
            gpt_model[0].eval()
            optimizer = None
        else:
            gpt_model, optimizer, _ = setup_model_and_optimizer(
                ModelType.encoder_or_decoder, self.model_provider
            )
        assert len(gpt_model) == 1  # Assume only one model in the model provider.
        assert ps.get_expert_model_parallel_world_size() == ep_size

        dense_mxfp8 = args.te_precision_config_file is not None
        num_fp4_params = 0
        num_mxfp8_params = 0
        for name, param in gpt_model[0].named_parameters():
            if not inference:
                assert param.requires_grad
                assert param.main_grad is not None
            if is_nvfp4tensor(param) or is_grouped_nvfp4tensor(param):
                num_fp4_params += 1
                assert not dense_mxfp8 or ".experts." in name, name
            if is_mxfp8tensor(param):
                num_mxfp8_params += 1
                assert ".experts." not in name, name

        # Verify the number of fp4 params.
        fp4_layers = args.num_layers
        if kwargs.get("first_last_layers_bf16", False):
            fp4_layers -= kwargs["num_layers_at_start_in_bf16"]
            fp4_layers -= kwargs["num_layers_at_end_in_bf16"]
        if dense_mxfp8:
            # Non-expert linears are MXFP8 (qkv and proj per layer); routed experts keep NVFP4.
            if fp4_param_gather:
                assert num_fp4_params > 0
            if fp4_param_gather and _recipe_has_mxfp8_params(args):
                # Layers kept in BF16 by first_last_layers_bf16 keep BF16 weights.
                assert num_mxfp8_params == 2 * fp4_layers
            else:
                assert num_mxfp8_params == 0
        elif fp4_param_gather:
            # Each layer has 4 GEMM weights: qkv, proj, fc1, fc2.
            assert num_fp4_params == 4 * fp4_layers

        loss_list = []
        eval_loss_list = []

        # CUDA graph setup (transformer_engine implementation)
        cuda_graph_helper = None
        use_cuda_graph = kwargs.get("enable_cuda_graph", False)
        if use_cuda_graph and args.cuda_graph_impl == "transformer_engine":
            from megatron.core.transformer.cuda_graphs import TECudaGraphHelper

            cuda_graph_helper = TECudaGraphHelper(
                model=gpt_model,
                config=gpt_model[0].config,
                seq_length=self.seq_length,
                micro_batch_size=self.micro_batch_size,
                optimizers=[optimizer],
            )

        for i in range(200):
            if not inference:
                gpt_model[0].zero_grad_buffer()
                optimizer.zero_grad()

            # CUDA graph: capture after warmup steps (warmup_steps=0 means capture on first iter)
            cuda_graph_warmup_steps = 0
            if cuda_graph_helper is not None and i == cuda_graph_warmup_steps:
                if should_disable_forward_pre_hook(args, optimizer):
                    disable_forward_pre_hook(gpt_model, param_sync=False)
                cuda_graph_helper.create_cudagraphs()
                if should_disable_forward_pre_hook(args, optimizer):
                    enable_forward_pre_hook(gpt_model)
                    cuda_graph_helper.cuda_graph_set_manual_hooks()

            # With reuse_grad_buf_for_mxfp8_param_ag and overlapped param gather, the MXFP8 params
            # all-gather through the zeroed grad buffer, so stage the main params into it, as
            # the training loop does.
            if (
                not inference
                and args.reuse_grad_buf_for_mxfp8_param_ag
                and args.overlap_param_gather
            ):
                for optim_instance in getattr(optimizer, "chained_optimizers", [optimizer]):
                    if isinstance(optim_instance, DistributedOptimizer):
                        optim_instance._copy_main_params_to_param_buffer()

            gpt_model[0].set_is_first_microbatch()
            output = gpt_model[0].forward(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                labels=labels,
                loss_mask=loss_mask,
            )

            # Check output shapes
            assert output.shape[0] == self.micro_batch_size
            assert output.shape[1] == self.seq_length

            if inference:
                continue

            # Verify gradients
            loss = output.mean()
            loss.backward()

            if args.overlap_grad_reduce:
                gpt_model[0].finish_grad_sync()

            for name, param in gpt_model[0].named_parameters():
                assert param.main_grad is not None

            update_successful, _, _ = optimizer.step()
            assert update_successful

            loss_list.append(loss.item())

            if eval_transition:
                eval_loss_list.append(
                    self.run_eval_transition(
                        args,
                        gpt_model,
                        optimizer,
                        (input_ids, labels, position_ids, attention_mask, loss_mask),
                    )
                )

        if eval_transition:
            return torch.tensor(loss_list), torch.tensor(eval_loss_list)
        return torch.tensor(loss_list)

    def run_test(self, tp_size, inference: bool = False, **kwargs):
        """Test fp4_param with gpt_model."""
        if inference:
            with torch.inference_mode():
                self._run_test_helper(tp_size, inference=True, **kwargs)
        else:
            print("\n=== Running with fp4_param_gather=True (NVFP4) ===")
            loss_list = self._run_test_helper(tp_size, fp4_param_gather=True, **kwargs)
            print("\n=== Running with fp4_param_gather=False (BF16) ===")
            loss_list_ref = self._run_test_helper(tp_size, fp4_param_gather=False, **kwargs)

            torch.testing.assert_close(loss_list, loss_list_ref, atol=1e-2, rtol=1e-2)

    def run_test_with_eval_transition(self, tp_size, **kwargs):
        """Test fp4_param eval transition with gpt_model."""
        loss_list, eval_loss_list = self._run_test_helper(
            tp_size, fp4_param_gather=True, eval_transition=True, **kwargs
        )
        loss_list_ref, eval_loss_list_ref = self._run_test_helper(
            tp_size, fp4_param_gather=False, eval_transition=True, **kwargs
        )

        torch.testing.assert_close(loss_list, loss_list_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(eval_loss_list, eval_loss_list_ref, atol=1e-2, rtol=1e-2)

    @pytest.mark.skipif(not is_nvfp4_available, reason=reason_for_no_nvfp4)
    @pytest.mark.skipif(not is_te_min_version("2.7.0.dev0"), reason="TE 2.7.0.dev0 is required")
    @pytest.mark.parametrize("tp_size", [2])
    @pytest.mark.parametrize("dp_overlap", [(False, False), (True, True)])
    def test_nvfp4(self, tp_size, dp_overlap):
        """
        Test NVFP4 primary weights with distributed optimizer.
        dp_overlap: (overlap_param_gather, overlap_grad_reduce)
        """
        kwargs = {"overlap_param_gather": dp_overlap[0], "overlap_grad_reduce": dp_overlap[1]}
        self.run_test(tp_size=tp_size, inference=False, **kwargs)

    @pytest.mark.skipif(not is_nvfp4_available, reason=reason_for_no_nvfp4)
    @pytest.mark.skipif(not is_te_min_version("2.7.0.dev0"), reason="TE 2.7.0.dev0 is required")
    @pytest.mark.parametrize("tp_size", [2])
    def test_nvfp4_eval_transition(self, tp_size):
        kwargs = {"overlap_param_gather": True, "overlap_grad_reduce": True}
        self.run_test_with_eval_transition(tp_size=tp_size, **kwargs)

    @pytest.mark.skipif(not is_nvfp4_available, reason=reason_for_no_nvfp4)
    @pytest.mark.skipif(not is_te_min_version("2.7.0.dev0"), reason="TE 2.7.0.dev0 is required")
    @pytest.mark.parametrize("tp_size", [2])
    def test_nvfp4_inference(self, tp_size):
        """Test NVFP4 primary weights in inference mode."""
        self.run_test(tp_size=tp_size, inference=True)

    @pytest.mark.skipif(
        get_device_arch_version() < 10, reason="NVFP4 is supported since Blackwell architecture"
    )
    @pytest.mark.skipif(not is_nvfp4_available, reason=reason_for_no_nvfp4)
    @pytest.mark.skipif(not is_te_min_version("2.7.0.dev0"), reason="TE 2.7.0.dev0 is required")
    @pytest.mark.parametrize("tp_size", [2])
    def test_nvfp4_with_first_last_layers_bf16(self, tp_size):
        """Test NVFP4 primary weights with first/last layers in BF16."""
        kwargs = {
            "first_last_layers_bf16": True,
            "num_layers_at_start_in_bf16": 1,
            "num_layers_at_end_in_bf16": 1,
        }
        self.run_test(tp_size=tp_size, **kwargs)

    @pytest.mark.launch_on_gb200
    @pytest.mark.skipif(
        get_device_arch_version() < 10, reason="NVFP4 is supported since Blackwell architecture"
    )
    @pytest.mark.skipif(not is_nvfp4_available, reason=reason_for_no_nvfp4)
    @pytest.mark.skipif(not is_te_min_version("2.7.0.dev0"), reason="TE 2.7.0.dev0 is required")
    @pytest.mark.parametrize("dense_param", [False, True])
    @pytest.mark.parametrize("dp_overlap", [(False, False), (True, True)])
    @pytest.mark.parametrize("ep_size", [1, 2])
    def test_nvfp4_moe_dense_mxfp8(self, tmp_path, dense_param, dp_overlap, ep_size):
        """MXFP8 non-expert linears with NVFP4 routed experts, through quant_recipe
        (examples/quantization/fp4_experts_mxfp8_other_linears.yaml).

        With dense_param, the non-expert linears keep MXFP8 params, all-gathered through the
        grad buffer, next to the NVFP4 expert params on their own param buffer. Losses must match
        BF16 params with the same compute recipes.
        dp_overlap: (overlap_param_gather, overlap_grad_reduce)
        ep_size: with 1, the expert params share the dense data-parallel group, so the NVFP4 and
        MXFP8 params (both uint8) need separate dense buffers.
        """
        kwargs = {
            "overlap_param_gather": dp_overlap[0],
            "overlap_grad_reduce": dp_overlap[1],
            "expert_model_parallel_size": ep_size,
            "num_experts": 4,
            "moe_grouped_gemm": True,
            "moe_token_dispatcher_type": "alltoall",
            "moe_router_topk": 2,
            "moe_router_load_balancing_type": "none",
            "moe_aux_loss_coeff": 0.0,
            "moe_ffn_hidden_size": 256,
        }
        loss_list = self._run_test_helper(
            1,
            fp4_param_gather=True,
            te_precision_config_file=_experts_fp4_others_mxfp8_recipe(
                tmp_path / "recipe.yaml", mxfp8_params=dense_param
            ),
            reuse_grad_buf_for_mxfp8_param_ag=dense_param,
            **kwargs,
        )
        loss_list_ref = self._run_test_helper(
            1,
            fp4_param_gather=False,
            te_precision_config_file=_experts_fp4_others_mxfp8_recipe(
                tmp_path / "recipe_ref.yaml", mxfp8_params=False
            ),
            **kwargs,
        )
        torch.testing.assert_close(loss_list, loss_list_ref, atol=1e-2, rtol=1e-2)

    def run_determinism_test(self, tp_size, fp4_param_gather: bool, **kwargs):
        """
        Run the same model type twice to check for determinism. This is for debugging purposes.
        If fp4_param_gather=True, runs NVFP4 twice.
        If fp4_param_gather=False, runs BF16 twice.
        """
        mode = "NVFP4" if fp4_param_gather else "BF16"

        print(f"\n=== {mode} Run 1 ===")
        loss_list_1 = self._run_test_helper(tp_size, fp4_param_gather=fp4_param_gather, **kwargs)

        print(f"\n=== {mode} Run 2 ===")
        loss_list_2 = self._run_test_helper(tp_size, fp4_param_gather=fp4_param_gather, **kwargs)

        torch.testing.assert_close(loss_list_1, loss_list_2, atol=0, rtol=0)


if __name__ == "__main__":
    # Run tests directly without pytest
    test = TestFP4Param()
    test.setup_method(None)
    kwargs = {
        "enable_cuda_graph": True,
        "first_last_layers_bf16": True,
        "num_layers_at_start_in_bf16": 1,
        "num_layers_at_end_in_bf16": 1,
        "overlap_param_gather": True,
        "overlap_grad_reduce": True,
    }
    test.run_test(tp_size=2, **kwargs)
    test.teardown_method(None)
