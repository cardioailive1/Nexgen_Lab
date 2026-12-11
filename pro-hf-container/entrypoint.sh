#!/usr/bin/env bash
# Starts vLLM (private, 127.0.0.1:8001) and the NexGen gateway (public, $PORT).
# If either process exits the container exits, so the platform restarts it instead of serving a dead model.
set -euo pipefail

PORT="${PORT:-8000}"
MODEL_NAME="${MODEL_NAME:-nexgen-pro-v1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
IMAGES_PER_PROMPT="${IMAGES_PER_PROMPT:-4}"

# Hugging Face mounts the endpoint's model repository at /repository. For other hosts set MODEL_ID
# (and HF_TOKEN if the repo is private) and vLLM downloads it at start-up.
if [ -n "${MODEL_PATH:-}" ]; then
  MODEL="$MODEL_PATH"
elif [ -f /repository/config.json ]; then
  MODEL="/repository"
elif [ -n "${MODEL_ID:-}" ]; then
  MODEL="$MODEL_ID"
else
  echo "No model found: /repository is empty and neither MODEL_PATH nor MODEL_ID is set." >&2
  exit 1
fi

# vLLM only ever sees the gateway, so it gets a throw-away key nobody outside the container knows.
VLLM_INTERNAL_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
export VLLM_INTERNAL_KEY MODEL_NAME

ARGS=(
  serve "$MODEL"
  --served-model-name "$MODEL_NAME"
  --host 127.0.0.1 --port 8001
  --api-key "$VLLM_INTERNAL_KEY"
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --default-chat-template-kwargs '{"enable_thinking": false}'
)
# IMAGES_PER_PROMPT=0 turns image input off (for a text-only model).
ARGS+=(--limit-mm-per-prompt "{\"image\": ${IMAGES_PER_PROMPT}}")
[ -n "${QUANTIZATION:-}" ] && ARGS+=(--quantization "$QUANTIZATION")
[ -n "${TENSOR_PARALLEL_SIZE:-}" ] && ARGS+=(--tensor-parallel-size "$TENSOR_PARALLEL_SIZE")
# shellcheck disable=SC2086
[ -n "${VLLM_EXTRA_ARGS:-}" ] && ARGS+=($VLLM_EXTRA_ARGS)

echo "Starting vLLM for $MODEL as '$MODEL_NAME'" >&2
vllm "${ARGS[@]}" &
VLLM_PID=$!

python3 -m uvicorn nexgen_gateway:app --app-dir /app --host 0.0.0.0 --port "$PORT" --no-access-log &
GW_PID=$!

trap 'kill $VLLM_PID $GW_PID 2>/dev/null || true' TERM INT
code=0
wait -n "$VLLM_PID" "$GW_PID" || code=$?
echo "A process exited (code $code); stopping." >&2
kill "$VLLM_PID" "$GW_PID" 2>/dev/null || true
exit "$code"
