#!/usr/bin/env bash
# Multi-GPU / multi-node launch for train_moe_scratch.py (expert parallelism across every process).
# Run the SAME command on every node:   bash launch_moe.sh config_moe_proof.yaml [--max-steps 20]
# STATUS: never run on real GPUs. Verify the variable names against your cluster's docs.
set -euo pipefail
CONFIG="${1:?usage: launch_moe.sh <config.yaml> [extra train_moe_scratch.py args]}"; shift || true
NODES="${NUM_NODES:-${PRIMARY_NODES:-1}}"
RANK="${NODE_RANK:-${RUNPOD_NODE_RANK:-0}}"
MASTER="${MASTER_ADDR:-${PRIMARY_ADDR:-127.0.0.1}}"
PORT="${MASTER_PORT:-29500}"
GPUS="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"
echo "nodes=$NODES rank=$RANK master=$MASTER:$PORT gpus_per_node=$GPUS (expert parallel across $((NODES * GPUS)) processes)"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
exec torchrun --nnodes "$NODES" --node_rank "$RANK" --nproc_per_node "$GPUS" \
  --master_addr "$MASTER" --master_port "$PORT" \
  train_moe_scratch.py --config "$CONFIG" "$@"
