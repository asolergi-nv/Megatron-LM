#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# Run from the repository root on four GPUs with a fresh checkpoint directory.
set -euo pipefail
root=${1:?Usage: bash examples/gpt3/restart_dense_dcp.sh CHECKPOINT_DIR}
if [[ -e "$root" ]]; then
    echo "Use a new directory for this example" >&2
    exit 1
fi

run_step() {
    local tp=$1 pp=$2
    shift 2
    torchrun --standalone --nproc-per-node=4 -m pretrain_gpt \
        --num-layers 2 --hidden-size 256 --num-attention-heads 8 --ffn-hidden-size 512 \
        --seq-length 128 --max-position-embeddings 128 --position-embedding-type rope \
        --bf16 --swiglu --normalization RMSNorm --disable-bias-linear \
        --use-distributed-optimizer --sequence-parallel --lr 1e-4 \
        --tensor-model-parallel-size "$tp" --pipeline-model-parallel-size "$pp" \
        --train-iters 4 --global-batch-size 4 --micro-batch-size 1 \
        --ckpt-format dcp --save "$root" --load "$root" --save-interval 1 --exit-interval 1 \
        --mock-data --tokenizer-type NullTokenizer --vocab-size 1024 --padded-vocab-size 1024 \
        --split 100,0,0 --eval-iters 0 --log-interval 1 --num-workers 1 \
        --no-create-attention-mask-in-dataloader --no-save-tokenizer-assets --rerun-mode disabled \
        "$@"
}

run_step 2 2
run_step 4 1 --no-load-rng --exit-on-missing-checkpoint
run_step 2 2 --no-load-rng --exit-on-missing-checkpoint
run_step 2 2 --exit-on-missing-checkpoint
test -s "$root/iter_0000004/.metadata"
