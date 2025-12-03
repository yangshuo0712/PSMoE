#!/usr/bin/env bash
#
# run_ddp.sh — launch Swin2‑MoSE training on 2 GPUs (device 1 & 2) with PyTorch DDP
#
# Usage: bash run_ddp.sh
# Make sure you are inside the project root or edit PROJECT_DIR below.

set -euo pipefail

# Absolute path to this script
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# Select visible GPUs (physical IDs 1 and 2)
export CUDA_VISIBLE_DEVICES=3
export TORCH_DISTRIBUTED_DEBUG=DETAIL
# export NCCL_DEBUG=INFO
# export NCCL_DEBUG_SUBSYS=ALL

# Launch training with torchrun
torchrun \
  --nnodes 1 \
  --nproc-per-node 1 \
  --master_addr 127.0.0.1 \
  --master_port 29500 \
  src/main.py \
    --config cfg_n/sen2venus_exp6_4x_v1.yml \
    --phase train \
    --epochs 70 \
    --batch_size 64 \
    --num_workers 8 \
    --distributed true \
    --AMP true \
    --use_accum true \
    --output ./output/4x_DDP_v1

    # --debug_iters 10 \
    # --config cfg_n/sen2venus_exp4_2x_v5.yml \
