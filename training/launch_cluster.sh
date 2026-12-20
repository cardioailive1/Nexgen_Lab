#!/usr/bin/env bash
# Multi-node FSDP launch for RunPod Instant Clusters (or any cluster that exports the standard variables).
# Run the SAME command on every node:   bash launch_cluster.sh config_xl.yaml [--max-steps 5]
# STATUS: never run on real GPUs. Verify the variable names against your cluster's docs.
set -euo pipefail
CONFIG="${1:?usage: launch_cluster.sh <config.yaml> [extra train_lora.py args]}"; shift || true
NODES="${NUM_NODES:-${PRIMARY_NODES:-1}}"
RANK="${NODE_RANK:-${RUNPOD_NODE_RANK:-0}}"
MASTER="${MASTER_ADDR:-${PRIMARY_ADDR:-127.0.0.1}}"
PORT="${MASTER_PORT:-29500}"
GPUS="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"
echo "nodes=$NODES rank=$RANK master=$MASTER:$PORT gpus_per_node=$GPUS"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
exec accelerate launch \
  --config_file accelerate_fsdp.yaml \
  --num_machines "$NODES" --machine_rank "$RANK" \
  --main_process_ip "$MASTER" --main_process_port "$PORT" \
  --num_processes "$((NODES * GPUS))" \
  train_lora.py --config "$CONFIG" "$@"
