# Restarting dense GPT with PyTorch Distributed Checkpoint

Use a PyTorch build that includes `torch.distributed.checkpoint.protocol.CheckpointableTensor`.
The trainer writes version 1 checkpoints synchronously on a shared filesystem.
This format supports dense BF16 or FP32 GPT with distributed Adam. Use a fresh
directory. Legacy checkpoints cannot be resumed. FSDP, MoE, GTP, Muon, FP8,
FP4, FP16 and asynchronous writes are outside this implementation.

Run [the four-GPU example](restart_dense_dcp.sh) from the repository root.

```bash
bash examples/gpt3/restart_dense_dcp.sh /path/to/new/checkpoint-directory
```

Each launch trains for one more step. The example changes from TP 2 and PP 2
to TP 4 and PP 1, changes back, then restarts with the same layout. With a
changed topology, pass `--no-load-rng` to start new rank-local random streams.
Only the last restart restores the original streams. The batch schedule and
sampler resume from the saved sample counts.

## What a checkpoint contains

* `model.<name>` contains FP32 masters, once per weight. A tied output uses
  `model.embedding.word_embeddings.weight`. Decoder layer numbers are global.
  QKV stays packed. FC1 has all gate rows followed by all up rows. Persistent
  buffers retain their declared dtype.
* `optimizer.state.<name>.exp_avg` and `optimizer.state.<name>.exp_avg_sq`
  have the same global shape and partition rules as the weight. Group settings,
  update steps and the scheduler are saved separately. Use `--no-save-optim`
  to omit those records and moments while keeping FP32 masters.
* `train_state.*` records progress. `rng.rank_<rank>` records Python, NumPy,
  PyTorch and CUDA random streams. The `megatron.*` entries describe the
  version, topology and model. The trainer writes `run_config.yaml` for
  inspection. Always supply the model recipe when restarting.

`--load` accepts a step directory or a parent directory. The highest numbered
`iter_*` with a DCP `.metadata` file is the latest complete step. Use
`--ckpt-step` to select a specific iteration, `--exit-on-missing-checkpoint` to
require a restart or `--finetune` to initialize weights with fresh training state.

## How ownership works

Adam's flat range is relative to the TP-local parameter. Each rank describes
only that range with DCP offsets and sizes. An empty owner omits the entry.
Complete rows and gate/up blocks use views. Unequal partial rows use temporary
storage for that owner's slice, with only the valid rectangles exposed to DCP.
Padding and bucket identities stay out of the checkpoint.

DCP still coordinates metadata. Saving does not gather Adam buckets. After a
load, the optimizer refreshes the compute weights and runs its normal parameter
all-gather. FP32 masters and moments stay sharded.

## Comparing the next update

The following test writes a known sequence of updates, changes both the
partitioning and bucket sizes, and compares the restored weights and moments
before and after another update. It also checks a weights-only restart.

```bash
test_module=tests.functional_tests.python_test_utils.verify_dense_checkpoint
path=$(mktemp -d)/adam
torchrun --standalone --nproc-per-node=4 -m "$test_module" save "$path" --tp 2
torchrun --standalone --nproc-per-node=4 -m "$test_module" load "$path" --tp 4
torchrun --standalone --nproc-per-node=2 -m "$test_module" load "$path" --tp 2
```
