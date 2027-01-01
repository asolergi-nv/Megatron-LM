# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Training sidecars and diagnostic dumps. Persistent state lives in core.checkpointing."""

import os
import shutil
from datetime import datetime
from logging import getLogger
from pathlib import Path

import torch

from megatron.core import mpu
from megatron.core._rank_utils import safe_get_rank as get_rank_safe
from megatron.core.checkpointing import Checkpointer, find_checkpoint
from megatron.core.msc_utils import MultiStorageClientFeature, maybe_msc
from megatron.core.tokenizers import MegatronTokenizer
from megatron.core.utils import get_pg_rank
from megatron.training.config import TokenizerConfig

from .utils import print_rank_0

_LOADED_ITERATION = None
logger = getLogger(__name__)


def set_loaded_iteration(value):
    """Set the iteration that was loaded from checkpoint.

    This is stored separately from args to avoid polluting the checkpoint
    with runtime state.
    """
    global _LOADED_ITERATION
    _LOADED_ITERATION = value


def get_loaded_iteration():
    """Get the iteration that was loaded from checkpoint, or None if no checkpoint was loaded."""
    global _LOADED_ITERATION
    return _LOADED_ITERATION


def ensure_directory_exists(filename, check_parent=True):
    """Build filename's path if it does not already exists."""
    dirname = os.path.dirname(filename) if check_parent else filename
    maybe_msc.os.makedirs(dirname, exist_ok=True)


def save_grads(save_dir, state_dict, iteration, grad_label):
    """Persist state_dict of grads onto disk. In case of wgrads, this collection should
    be performed before the grads are cleared but after they are reduced.

    NOTE: wgrads for non-expert layers will be duplicated if using expert parallelism, but
    this can be handled in postprocessing."""

    print_rank_0(
        f'  [{datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")}] saving {grad_label} from iteration {iteration:7d}'
    )

    if mpu.get_expert_data_parallel_rank() == 0:
        # Create saving directory.
        ep_rank = mpu.get_expert_model_parallel_rank()
        pp_rank = mpu.get_pipeline_model_parallel_rank()
        tp_rank = mpu.get_tensor_model_parallel_rank()
        assert save_dir is not None
        assert iteration is not None
        save_dir = os.path.join(save_dir, grad_label, f'iter_{iteration:07d}')
        os.makedirs(save_dir, exist_ok=True)

        # Save state_dict.
        checkpoint_name = f'mp_rank_{tp_rank:02d}'
        if mpu.get_pipeline_model_parallel_world_size() > 1:
            checkpoint_name += f'_{pp_rank:03d}'
        if mpu.get_expert_model_parallel_world_size() > 1:
            checkpoint_name += f'_{ep_rank:03d}'
        full_save_path = os.path.join(save_dir, f'{checkpoint_name}.pth')
        # Convert back to dict (e.g., from collections.defaultdict) for easy loading later.
        torch.save(dict(state_dict), full_save_path)

    print_rank_0(
        f'  [{datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")}] saved {grad_label} from iteration {iteration:7d}'
    )


def save_tokenizer_assets(
    tokenizer: MegatronTokenizer,
    config: TokenizerConfig,
    checkpoint_path: str,
    *,
    raise_on_error: bool = False,
) -> None:
    """Save tokenizer files to the checkpoint directory.

    Always saves tokenizer files to ensure checkpoints are self-contained
    and portable. Handles both HuggingFace tokenizers and file-based tokenizers.
    Compatible with MultiStorageClient for cloud storage support.

    Args:
        tokenizer: The tokenizer instance to save.
        config: Tokenizers config.
        checkpoint_path: The checkpoint directory path.
        raise_on_error: Propagate tokenizer persistence errors to the caller.
    """
    if tokenizer is None:
        return

    # Only rank 0 saves tokenizer files
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    if rank != 0:
        return

    def resolve_path(path_str: str) -> str:
        """Resolve relative paths to absolute paths."""
        if not path_str:
            return path_str
        path_obj = Path(path_str)
        if path_obj.is_absolute():
            return path_str
        # Resolve relative to current working directory
        return str(path_obj.resolve())

    try:
        # Check if MultiStorageClient is enabled
        if MultiStorageClientFeature.is_enabled():
            msc = MultiStorageClientFeature.import_package()
            checkpoint_path_obj = msc.Path(checkpoint_path)
            tokenizer_dir = checkpoint_path_obj / "tokenizer"
            tokenizer_dir.mkdir(parents=True, exist_ok=True)
            use_msc = True
        else:
            tokenizer_dir = os.path.join(checkpoint_path, "tokenizer")
            os.makedirs(tokenizer_dir, exist_ok=True)
            use_msc = False

        tokenizer_type = config.tokenizer_type

        # Handle HuggingFace and Multimodal tokenizers
        if tokenizer_type in ("HuggingFaceTokenizer", "MultimodalTokenizer"):
            if use_msc:
                import tempfile

                with tempfile.TemporaryDirectory() as tmp_dir:
                    if hasattr(tokenizer, "save_pretrained"):
                        tokenizer.save_pretrained(tmp_dir)
                    elif hasattr(tokenizer, "_tokenizer") and hasattr(
                        tokenizer._tokenizer, "save_pretrained"
                    ):
                        tokenizer._tokenizer.save_pretrained(tmp_dir)
                    else:
                        logger.debug(
                            f"{tokenizer_type} does not support save_pretrained(), skipping tokenizer save"
                        )
                        return

                    logger.debug(f"Saving {tokenizer_type} files to {tokenizer_dir}")
                    for filename in os.listdir(tmp_dir):
                        src_path = os.path.join(tmp_dir, filename)
                        if os.path.isfile(src_path):
                            dest_path = tokenizer_dir / filename
                            with open(src_path, "rb") as src_f:
                                with msc.open(str(dest_path), "wb") as dest_f:
                                    dest_f.write(src_f.read())
            else:
                logger.debug(f"Saving {tokenizer_type} files to {tokenizer_dir}")
                if hasattr(tokenizer, "save_pretrained"):
                    tokenizer.save_pretrained(tokenizer_dir)
                elif hasattr(tokenizer, "_tokenizer") and hasattr(
                    tokenizer._tokenizer, "save_pretrained"
                ):
                    tokenizer._tokenizer.save_pretrained(tokenizer_dir)
            return

        # Handle file-based tokenizers - resolve all paths
        files_to_copy = []

        if tokenizer_type in ("BertWordPieceLowerCase", "BertWordPieceCase"):
            if config.vocab_file:
                resolved_path = resolve_path(config.vocab_file)
                files_to_copy.append(("vocab_file", resolved_path, "vocab.txt"))

        elif tokenizer_type == "GPT2BPETokenizer":
            if config.vocab_file:
                resolved_path = resolve_path(config.vocab_file)
                files_to_copy.append(("vocab_file", resolved_path, "vocab.json"))
            if config.merge_file:
                resolved_path = resolve_path(config.merge_file)
                files_to_copy.append(("merge_file", resolved_path, "merges.txt"))

        elif tokenizer_type in (
            "SentencePieceTokenizer",
            "GPTSentencePieceTokenizer",
            "Llama2Tokenizer",
        ):
            if config.tokenizer_model:
                resolved_path = resolve_path(config.tokenizer_model)
                files_to_copy.append(("tokenizer_model", resolved_path, "tokenizer.model"))

        elif tokenizer_type == "TikTokenizer":
            if config.tokenizer_model:
                resolved_path = resolve_path(config.tokenizer_model)
                files_to_copy.append(("tokenizer_model", resolved_path, "tokenizer.json"))

        elif tokenizer_type == "NullTokenizer":
            logger.debug(f"{tokenizer_type} requires no file artifacts")
            return

        # Copy the files
        if files_to_copy:
            logger.debug(f"Saving {tokenizer_type} files to {tokenizer_dir}")
            for config_attr, source_path, dest_filename in files_to_copy:
                if source_path and os.path.exists(source_path):
                    if use_msc:
                        dest_path = tokenizer_dir / dest_filename
                        with open(source_path, "rb") as src_f:
                            with msc.open(str(dest_path), "wb") as dest_f:
                                dest_f.write(src_f.read())
                        logger.debug(f"Copied {config_attr}: {source_path} -> {dest_path}")
                    else:
                        dest_path = os.path.join(tokenizer_dir, dest_filename)
                        shutil.copy2(source_path, dest_path)
                        logger.debug(f"Copied {config_attr}: {source_path} -> {dest_path}")
                else:
                    logger.debug(f"{config_attr} not found at resolved path: {source_path}")

    except Exception as e:
        if get_rank_safe() == 0:
            logger.error(f"Failed to save tokenizer files: {e}")
            import traceback

            logger.error(traceback.format_exc())
        if raise_on_error:
            raise


def maybe_save_dataloader_state(
    train_iterator,
    iteration,
    dataloader_save_path,
    *,
    tp_group=None,
    pp_group=None,
    dp_group=None,
    cp_group=None,
):
    """Saves dataloader state if the dataloader supports it.

    External dataloaders use this to store state at a specific iteration. The Megatron built-in
    dataloader creates index files upfront to track its state.

    If the provided dataloader has `save_state` method, then it is called to save the state.
    Otherwise, no state is saved.

    State is written once per data-parallel rank, as `train_dataloader_dprank{rank}.pt`. A
    dataloader whose `save_state` returns the same state on every data-parallel rank can set
    `is_save_state_rank_independent = True` on the iterable; then only data rank 0 writes,
    to `train_dataloader_dprank000.pt`, and every rank restores from that file. `save_state`
    is then called on data rank 0 only, so it must not be collective.

    Args:
        train_iterator (iterable): Train dataloader.
        iteration (int): Current iteration.
        dataloader_save_path (str): Path where the dataloader state is saved.
        tp_group (ProcessGroup): Tensor-parallel group, or MPU fallback when unset.
        pp_group (ProcessGroup): Pipeline-parallel group, or MPU fallback when unset.
        dp_group (ProcessGroup): Full data-distribution group (dp x gtp_remat), matching the
            axis the dataloader shards on, or MPU fallback when unset. Passing the replicate
            data-parallel group instead makes gtp_remat peers write the same file.
        cp_group (ProcessGroup): Context-parallel group, or the MPU group when available.
            No group preserves the TP0/PP0 writer behavior without requiring MPU initialization.
    """
    # If no dataloader or saving path is provided, exit early, otherwise, raise an error.
    if train_iterator is None or dataloader_save_path is None or dataloader_save_path == '':
        return

    # If dataloader doesn't support saving state, raise an error.
    if not hasattr(train_iterator.iterable, 'save_state'):
        raise RuntimeError(
            f'Could not find a save_state for the train_iterator of type {type(train_iterator)}'
        )

    # Compatibility fallback for callers that still use the global MPU groups.
    # Explicit-group callers need not initialize MPU, including when CP is unused.
    if cp_group is None:
        cp_group = mpu.get_context_parallel_group(check_initialized=False)
    is_first_cp_rank = cp_group is None or get_pg_rank(cp_group) == 0

    # Save dataloader state for each data parallel rank only once.
    first_rank = (
        (
            get_pg_rank(pp_group) == 0
            if pp_group is not None
            else mpu.is_pipeline_first_stage(ignore_virtual=True)
        )
        and (
            get_pg_rank(tp_group) == 0
            if tp_group is not None
            else mpu.get_tensor_model_parallel_rank() == 0
        )
        and is_first_cp_rank
    )
    if not first_rank:
        return

    dp_rank = get_pg_rank(dp_group) if dp_group is not None else mpu.get_data_parallel_rank()
    # A loader that advances a global cursor and slices it by rank returns the same state on
    # every data-parallel rank. It can say so to collapse the per-rank files into a single
    # dprank000 file that every rank restores from.
    is_save_state_rank_independent = getattr(
        train_iterator.iterable, 'is_save_state_rank_independent', False
    )
    # Ranks that will not write anything skip building the state at all.
    writes_state_file = dp_rank == 0 or not is_save_state_rank_independent
    train_dataloader_state_dict = (
        train_iterator.iterable.save_state() if writes_state_file else None
    )
    state_file_rank = 0 if is_save_state_rank_independent else dp_rank
    if dp_rank == 0:
        print(f'saving dataloader checkpoint at iteration {iteration} to {dataloader_save_path}')
    data_state_save_path = _dataloader_state_file_name(
        dataloader_save_path, iteration, pp_group, state_file_rank
    )

    data_parallel_group = dp_group if dp_group is not None else mpu.get_data_parallel_group()
    torch.distributed.barrier(group=data_parallel_group)

    if dp_rank == 0:
        ensure_directory_exists(data_state_save_path)

    torch.distributed.barrier(group=data_parallel_group)

    if train_dataloader_state_dict is None:
        return

    dataloader_save_dict = {}
    dataloader_save_dict['dataloader_state_dict'] = train_dataloader_state_dict
    torch.save(dataloader_save_dict, data_state_save_path)


def _dataloader_state_file_name(dataloader_path, iteration, pp_group, state_file_rank):
    """Dataloader state is shared by the TP and PP ranks of a data replica."""
    return os.path.join(
        dataloader_path, f"iter_{iteration:07d}", f"train_dataloader_dprank{state_file_rank:03d}.pt"
    )


def maybe_load_dataloader_state(
    train_iterator, iteration, dataloader_load_path, *, pp_group=None, dp_group=None, strict=False
):
    """Restores dataloader state written by `maybe_save_dataloader_state`, if there is any.

    Mirrors the save side: reads `train_dataloader_dprank{rank}.pt` from the canonical TP0/PP0
    directory of `iteration`, or `train_dataloader_dprank000.pt` if the dataloader declares
    `is_save_state_rank_independent`. Must be called before the iterator is consumed.

    Does nothing if there is no iterator, no path, or the iterable has no `restore_state`.
    Missing or unreadable state is reported and training continues from the start of the
    dataloader, unless `strict` is set, in which case it raises.

    Args:
        train_iterator (iterable): Train dataloader iterator.
        iteration (int): Iteration the model checkpoint was loaded at.
        dataloader_load_path (str): Root directory holding the dataloader state.
        pp_group (ProcessGroup): Pipeline-parallel group, or MPU fallback when unset.
        dp_group (ProcessGroup): Full data-distribution group (dp x gtp_remat), matching the
            one used on save, or MPU fallback when unset.
        strict (bool): Raise instead of continuing when state is missing or cannot be restored.
    """
    if train_iterator is None or not dataloader_load_path:
        return
    iterable = getattr(train_iterator, 'iterable', train_iterator)
    if not hasattr(iterable, 'restore_state'):
        if strict:
            raise RuntimeError(
                f'Could not find a restore_state for the train_iterator of type '
                f'{type(train_iterator)}'
            )
        return

    dp_rank = get_pg_rank(dp_group) if dp_group is not None else mpu.get_data_parallel_rank()
    state_file_rank = 0 if getattr(iterable, 'is_save_state_rank_independent', False) else dp_rank
    state_path = _dataloader_state_file_name(
        dataloader_load_path, iteration, pp_group, state_file_rank
    )

    if not os.path.exists(state_path):
        message = f'Dataloader state {state_path} does not exist'
        if strict:
            raise FileNotFoundError(f'{message}; refusing to resume without dataloader state.')
        if dp_rank == 0:
            print_rank_0(f'{message}; continuing without restoring dataloader state.')
        return

    try:
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        iterable.restore_state(state['dataloader_state_dict'])
    except Exception as e:
        if strict:
            raise RuntimeError(f'Failed to restore dataloader state from {state_path}') from e
        if dp_rank == 0:
            print_rank_0(
                f'Failed to restore dataloader state from {state_path}: {e}. '
                'Continuing without restoring dataloader state.'
            )
        return
    print_rank_0(f'restored dataloader state from {state_path}')


def load_weights(model, path, *, step=None, process_group=None):
    """Read only the model entries of a native checkpoint into an initialized model."""
    from megatron.training.config import CheckpointConfig

    directory = find_checkpoint(path, step)
    if directory is None:
        raise FileNotFoundError(f"No completed DCP checkpoint in {path}")
    reader = Checkpointer(
        model=model,
        optimizer=None,
        opt_param_scheduler=None,
        train_state=None,
        config=CheckpointConfig(),
        process_group=process_group,
    )
    reader.load(directory, weights_only=True)
