#!/usr/bin/env bash
# Run nccl_check.py with the same node variables as launch_moe.sh. Run the SAME command on every node:
#   bash launch_nccl_check.sh ladder_results/nccl_32gpu.json
# STATUS: never run on real GPUs.
set -euo pipefail
OUT="${1:?usage: launch_nccl_check.sh <result.json>}"; shift || true
NODES="${NUM_NODES:-${PRIMARY_NODES:-1}}"
RANK="${NODE_RANK:-${RUNPOD_NODE_RANK:-0}}"
MASTER="${MASTER_ADDR:-${PRIMARY_ADDR:-127.0.0.1}}"
PORT="${MASTER_PORT:-29500}"
GPUS="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
exec torchrun --nnodes "$NODES" --node_rank "$RANK" --nproc_per_node "$GPUS" --master_addr "$MASTER" --master_port "$PORT" nccl_check.py --out "$OUT" "$@"
