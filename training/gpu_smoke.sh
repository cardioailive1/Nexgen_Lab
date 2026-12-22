#!/usr/bin/env bash
# First-GPU checks (see GPU_RUNBOOK.md). Stops at the first failure. Needs no data of yours.
set -euo pipefail
cd "$(dirname "$0")"
python - <<'PY'
import torch
print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')
assert torch.cuda.is_available(), 'No GPU visible: this script is for a GPU machine.'
PY
echo "== unit tests (CPU tests; the GPU is hidden from them on purpose)"
for t in test_moe_model test_moe_scale test_moe_multimodal; do CUDA_VISIBLE_DEVICES= python $t.py 2>&1 | grep -v 'socket.cpp\|Warning\|warn' | tail -n 3; done
echo "== proof config dry run"
python train_moe_scratch.py --config config_moe_proof.yaml --dry-run
TMP=$(mktemp -d)
python - "$TMP" <<'PY'
import sys, random
random.seed(1)
words = 'the quick brown fox jumps over the lazy dog and sleeps near a river bank under old trees'.split()
open(sys.argv[1] + '/docs.jsonl', 'w').write('\n'.join('{"text": "%s"}' % ' '.join(random.choice(words) for _ in range(400)) for _ in range(400)))
PY
python prepare_tokens.py --input "$TMP/docs.jsonl" --out "$TMP/data" --tokenizer byte
for impl in loop batched; do for ckpt in false true; do
  cat > "$TMP/c.yaml" <<YAML
status: runnable
data_dir: $TMP/data
output_dir: $TMP/out_${impl}_${ckpt}
model: {vocab_size: auto, d_model: 768, n_layers: 16, n_heads: 12, n_kv_heads: 4, n_experts: 64, top_k: 8, expert_dim: 384, max_seq_len: 1024, expert_impl: $impl, activation_checkpointing: $ckpt}
seq_len: 1024
micro_batch_size: 8
grad_accum: 1
max_steps: 30
lr: 0.0003
warmup_steps: 5
log_every: 10
bf16: true
YAML
  echo "== text-only proof model, expert_impl=$impl activation_checkpointing=$ckpt"
  python train_moe_scratch.py --config "$TMP/c.yaml" | tail -n 2
done; done
echo "smoke test finished: compare tokens_per_s above and tell me the numbers."
