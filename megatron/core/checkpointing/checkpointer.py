# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""One checkpoint per completed training step, with no rank-zero model assembly."""

import io
import random
import re
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from megatron.core import tensor_parallel
from megatron.core.utils import unwrap_model

from .layout import checkpoint_view, model_layout

_VERSION = 2
_GROUP = "optimizer.param_groups."
_HEADER = "megatron.version"


def find_checkpoint(root, step=None):
    """Resolve a concrete checkpoint or the latest committed step. Ignore partial writes."""
    root = Path(root)
    if step is not None:
        if step < 0:
            raise ValueError("Checkpoint step must be non-negative")
        if re.fullmatch(r"iter_\d+", root.name):
            if int(root.name[5:]) != step:
                raise ValueError(f"Step {step} conflicts with checkpoint directory {root}")
        else:
            root = root / f"iter_{step:07d}"
    if (root / ".metadata").is_file():
        return root
    if not root.is_dir():
        return None
    steps = {}
    for path in root.glob("iter_*"):
        match = re.fullmatch(r"iter_(\d+)", path.name)
        if match and (path / ".metadata").is_file():
            steps[int(match[1])] = path
    if steps:
        return steps[max(steps)]
    if any(
        (root / marker).exists()
        for marker in (
            "latest_checkpointed_iteration.txt",
            "latest_train_state.pt",
            "metadata.json",
            "common.pt",
        )
    ):
        raise ValueError(f"Unsupported legacy Megatron checkpoint at {root}")
    return None


def _pack(state):
    """Encode a small, variable-length record as a single DCP tensor."""
    stream = io.BytesIO()
    torch.save(state, stream)
    return torch.frombuffer(stream.getbuffer(), dtype=torch.uint8)


def _unpack(tensor):
    return torch.load(io.BytesIO(tensor.numpy().tobytes()), map_location="cpu", weights_only=True)


def _rng_state():
    # NumPy's ndarray pickle requires arbitrary globals. Store only primitives and tensors.
    algorithm, keys, *rest = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), *rest),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
        state["tracker"] = {
            k: tensor_parallel.convert_cuda_rng_state(v, to_graphable=False)
            for k, v in tensor_parallel.get_cuda_rng_tracker().get_states().items()
        }
    return state


def _restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])
        tracker = tensor_parallel.get_cuda_rng_tracker()
        graph_safe = tensor_parallel.is_graph_safe_cuda_rng_tracker(tracker)
        tracker.set_states(
            {
                k: tensor_parallel.convert_cuda_rng_state(v, to_graphable=graph_safe)
                for k, v in state["tracker"].items()
            }
        )


def _check_entry(index, name, shape, dtype):
    entry = index.get(name)
    if not isinstance(entry, dcp.TensorStorageMetadata):
        raise ValueError(f"Missing tensor {name} in checkpoint")
    if tuple(entry.size) != shape or entry.properties.dtype != dtype:
        raise ValueError(f"Incompatible checkpoint tensor {name}, expected {shape} {dtype}")


def _tensor_entries(state, prefix=""):
    """Flat names for DCP metadata checks and the tensor-only local snapshot."""
    for key, value in state.items():
        if isinstance(value, dict):
            yield from _tensor_entries(value, prefix + key + ".")
        else:
            yield prefix + key, value


def _local_entries(state):
    """Local recovery cannot reshard. Reject even equal-size slices at a new offset."""
    for name, tensor in _tensor_entries(state):
        if hasattr(tensor, "global_offsets"):
            name = f"local.{tensor.global_offsets}.{tensor.local_sizes}.{name}"
        yield name, tensor


class Checkpointer:
    """Bind live trainer objects once. All operations are collective on process_group."""

    def __init__(
        self, *, model, optimizer, opt_param_scheduler, train_state, config, process_group=None
    ) -> None:
        try:
            from torch.distributed.checkpoint.protocol import CheckpointableTensor  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "This checkpoint requires PyTorch DCP with CheckpointableTensor"
            ) from exc

        self.group = process_group
        self.rank = dist.get_rank(process_group)
        self.optimizer = optimizer
        self.scheduler = opt_param_scheduler
        self.progress = train_state
        self.config = config
        chunks = model if isinstance(model, list) else [model]
        root = unwrap_model(chunks[0])
        cfg = root.config
        if getattr(config, "async_save", False):
            raise ValueError("Native DCP supports synchronous checkpoints only")
        if (
            getattr(cfg, "num_moe_experts", None)
            or getattr(cfg, "fp8", None)
            or getattr(cfg, "fp4", None)
            or getattr(cfg, "fp16", False)
            or getattr(cfg, "gtp_weight_remat_size", 1) > 1
            or getattr(cfg, "mtp_num_layers", None)
        ):
            raise ValueError("Native checkpoints currently support dense FP32/BF16 GPT only")
        self.model_spec = {
            key: getattr(cfg, key, None)
            for key in (
                "num_layers",
                "hidden_size",
                "num_attention_heads",
                "num_query_groups",
                "kv_channels",
                "ffn_hidden_size",
                "gated_linear_unit",
                "normalization",
                "add_bias_linear",
                "add_qkv_bias",
            )
        }
        self.model_spec["tied"] = getattr(root, "share_embeddings_and_output_weights", False)
        self.model_spec["params_dtype"] = str(getattr(cfg, "params_dtype", torch.float32))
        self.topology = (
            dist.get_world_size(process_group),
            root.pg_collection.tp.size(),
            getattr(cfg, "pipeline_model_parallel_size", 1),
            getattr(cfg, "context_parallel_size", 1),
        )
        with self._validate():
            self.chunks = chunks
            weights, _ = model_layout(chunks)
            if optimizer is not None and any(
                not hasattr(chunk, "_checkpoint_weights") for chunk in chunks
            ):
                raise ValueError("Native training checkpoints require dense distributed Adam")
            # Save a single complete DP partition for TP replicas and tied parameters.
            self.replicas = {w.name for w in weights.values() if not w.primary}
            self.replicas.difference_update(w.name for w in weights.values() if w.primary)

    @contextmanager
    def _validate(self):
        """Prevent a rank-local error from stranding peers in the following DCP call."""
        error = None
        try:
            yield
        except Exception as exc:
            error = exc
        if self.topology[0] > 1:
            device = "cuda" if dist.get_backend(self.group) == "nccl" else "cpu"
            failed = torch.tensor(int(error is not None), device=device)
            dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=self.group)
            if failed.item() and error is None:
                raise ValueError("Checkpoint validation failed on another rank")
        if error is not None:
            raise error

    def _progress(self):
        return {f"train_state.{k}": v for k, v in self.progress.state_dict().items()}

    def _model_state(self):
        if self.optimizer is None:
            # A standalone weights reader has no DDP master bindings. Leave the
            # module's normal PyTorch state_dict contract untouched.
            weights, result = model_layout(self.chunks)
            for param, weight in weights.items():
                result[weight.name] = checkpoint_view(param, param, weight.tp_rank, weight.tp_size)
            return result

        result = {}
        for chunk in self.chunks:
            for name, view in chunk.state_dict().items():
                if name in result:
                    # Tied embeddings can appear on two virtual pipeline chunks.
                    first = result[name]
                    if name != "embedding.word_embeddings.weight" or (
                        first.global_offsets != view.global_offsets
                        or first.local_sizes != view.local_sizes
                    ):
                        raise ValueError(f"Conflicting local entries for {name}")
                else:
                    result[name] = view
        return result

    @torch.no_grad()
    def state_dict(self, *, local=False):
        """Collect model and optimizer exports. Only small restart records need encoding."""
        model = self._model_state()
        for name, tensor in model.items():
            if hasattr(tensor, "global_shape") and tensor.dtype != torch.float32:
                raise ValueError(f"No FP32 source for model.{name}")
        state = {
            _HEADER: torch.tensor(_VERSION),
            "megatron.model": _pack(self.model_spec),
            "megatron.topology": torch.tensor(self.topology),
            "train_state": self.progress.state_dict(),
        }
        if self.config.save_optim and self.optimizer is not None:
            optim = self.optimizer.state_dict()
            # A group can span DP owners. Its canonical membership is collected
            # before DP partitioning and may be split across pipeline stages.
            for group in optim["param_groups"]:
                anchor = min(
                    group["params"], key=lambda n: (n == "embedding.word_embeddings.weight", n)
                )
                if _GROUP + anchor in state:
                    raise ValueError(f"Duplicate optimizer group for {anchor}")
                state[_GROUP + anchor] = _pack(group)
            moments = optim["state"]
            if not local:
                for name in self.replicas:
                    moments.pop(name, None)
            if moments:
                state["optimizer"] = {"state": moments}
            if self.scheduler is not None:
                state["scheduler"] = _pack(self.scheduler.state_dict())
        if not local:
            for name in self.replicas:
                model.pop(name, None)
        if model:
            state["model"] = model
        if self.config.save_rng:
            state[f"rng.rank_{self.rank}"] = _pack(_rng_state())
        return dict(_local_entries(state)) if local else state

    def save(self, path, *, write_assets=None):
        """Write a new step. DCP publishes .metadata last, after all other files."""
        path = Path(path)
        with self._validate():
            if (path / ".metadata").exists():
                raise FileExistsError(f"Refusing to overwrite completed checkpoint at {path}")
            state = self.state_dict()
            if self.rank == 0 and write_assets is not None:
                path.mkdir(parents=True, exist_ok=True)
                write_assets(path)
        return dcp.save(state, checkpoint_id=path, process_group=self.group)

    def _targets(self, resume_optim):
        state = {"model": self._model_state()}
        if resume_optim:
            state["optimizer"] = {"state": self.optimizer.state_dict()["state"]}
        return state

    def _restore(self, targets, decoded):
        if self.optimizer is None:
            return
        # A bad Adam group on one rank must stop its peers before the bucket gathers.
        with self._validate():
            for chunk in self.chunks:
                chunk.load_state_dict(targets["model"], strict=False)
            if "optimizer" in targets:
                groups = [v for k, v in decoded.items() if k.startswith(_GROUP)]
                self.optimizer.load_state_dict({**targets["optimizer"], "param_groups": groups})
        self.optimizer.quantize_and_sync_model_params_from_main_params()

    def save_local(self, manager):
        """Hand NVRx a per-rank snapshot without checkpoint mapping or TP deduplication."""
        from nvidia_resiliency_ext.checkpointing.local.basic_state_dict import (
            BasicTensorAwareStateDict,
        )

        # BasicTensorAwareStateDict requires CUDA tensors. The synchronous manager
        # stages them to CPU itself, so leave live CUDA storage in place.
        snapshot = {
            key: value.detach().to(device="cuda")
            for key, value in self.state_dict(local=True).items()
        }
        manager.save(BasicTensorAwareStateDict(snapshot), self.progress.iteration)

    @torch.no_grad()
    def load_local(self, manager):
        """Restore the same rank's physical slices from the local fault-recovery manager."""
        snapshot, _ = manager.load()
        source = snapshot.state_dict
        resume_optim = self.optimizer is not None and self.config.load_optim
        with self._validate():
            if (
                source[_HEADER].item() != _VERSION
                or tuple(source["megatron.topology"].tolist()) != self.topology
                or _unpack(source["megatron.model"].cpu()) != self.model_spec
            ):
                raise ValueError("Local recovery requires the original model and topology")
            decoded = {
                k: _unpack(v.cpu())
                for k, v in source.items()
                if k.startswith(_GROUP) or k in ("scheduler", f"rng.rank_{self.rank}")
            }
            state = self._targets(resume_optim)
            targets = dict(_local_entries(state))
            for name, value in targets.items():
                saved = source.get(name)
                if saved is None or saved.shape != value.shape or saved.dtype != value.dtype:
                    raise ValueError(f"Local checkpoint ownership changed for {name}")
            if self.config.load_rng and f"rng.rank_{self.rank}" not in decoded:
                raise ValueError("Missing local RNG stream")
            if resume_optim and self.scheduler is not None and "scheduler" not in decoded:
                raise ValueError("Missing local scheduler state")
        for name, value in targets.items():
            value.copy_(source[name])
        self._restore(state, decoded)
        self._finish_load(source, decoded, resume_optim, self.config.load_rng, False)

    def _read(self, reader, state):
        dcp.load(
            state,
            storage_reader=reader,
            process_group=self.group,
            planner=dcp.DefaultLoadPlanner(flatten_state_dict=False),
        )

    @torch.no_grad()
    def load(self, path, *, weights_only=False):
        """Read into destination-owned slices, then refresh the training weights once."""
        resume_optim = not weights_only and self.config.load_optim and self.optimizer is not None
        resume_rng = not weights_only and self.config.load_rng
        with self._validate():
            reader = dcp.FileSystemReader(path)
            index = reader.read_metadata().state_dict_metadata
            if _HEADER not in index:
                raise ValueError(
                    f"Unsupported checkpoint format at {path}, expected native Megatron DCP"
                )
            small = {_HEADER: torch.empty((), dtype=torch.long)}
            if not weights_only:
                small.update(self._progress())
            records = {"megatron.model"}
            if resume_rng:
                if f"rng.rank_{self.rank}" not in index:
                    raise ValueError("Missing RNG stream for this rank. Restart with --no-load-rng")
                small["megatron.topology"] = torch.empty(len(self.topology), dtype=torch.long)
                records.add(f"rng.rank_{self.rank}")
            if resume_optim:
                if self.scheduler is not None:
                    records.add("scheduler")
                records.update(k for k in index if k.startswith(_GROUP))
            for key in records:
                entry = index.get(key)
                if not isinstance(entry, dcp.TensorStorageMetadata) or len(entry.size) != 1:
                    raise ValueError(f"Missing checkpoint record {key}")
                small[key] = torch.empty(entry.size, dtype=torch.uint8)
            for name, tensor in small.items():
                _check_entry(index, name, tuple(tensor.shape), tensor.dtype)

        # Validate the training metadata before writing to live parameter storage.
        self._read(reader, small)
        with self._validate():
            if small[_HEADER].item() != _VERSION:
                raise ValueError(f"Unsupported Megatron checkpoint version {small[_HEADER].item()}")
            if resume_rng and tuple(small["megatron.topology"].tolist()) != self.topology:
                raise ValueError("RNG streams changed with topology. Restart with --no-load-rng")
            decoded = {k: _unpack(small[k]) for k in records}
            for key, expected in self.model_spec.items():
                if key == "params_dtype" and weights_only:
                    continue
                if decoded["megatron.model"].get(key) != expected:
                    raise ValueError(
                        f"Incompatible checkpoint model setting {key}, expected {expected}"
                    )
            state = self._targets(resume_optim)
            tensors = dict(_tensor_entries(state))
            for name, value in tensors.items():
                shape = getattr(value, "global_shape", tuple(value.shape))
                dtype = (
                    torch.float32
                    if self.optimizer is None and hasattr(value, "global_shape")
                    else value.dtype
                )
                _check_entry(index, name, shape, dtype)

        # Ranks with no owned tensors also participate.
        tensors[_HEADER] = small[_HEADER]
        self._read(reader, tensors)
        self._restore(state, decoded)
        self._finish_load(small, decoded, resume_optim, resume_rng, weights_only)

    def _finish_load(self, small, decoded, resume_optim, resume_rng, weights_only):
        if not weights_only:
            self.progress.load_state_dict(
                {key: small[f"train_state.{key}"] for key in self.progress.state_dict()}
            )
        if resume_optim and self.scheduler is not None:
            self.scheduler.load_state_dict(decoded["scheduler"])
        if resume_rng:
            _restore_rng(decoded[f"rng.rank_{self.rank}"])

    def close(self):
        """Synchronous writes own no background workers."""
