#!/usr/bin/env bash
# Keep a training run going through crashes and preemptions: run launch_moe.sh, and if it stops before the run finished, run it again with --resume
# (the training script resumes from the newest COMPLETE checkpoint). Stops when the final checkpoint exists, after MAX_RESTARTS restarts,
# or when the run itself reports a non-finite-gradient stop (exit 1 with that message: restarting would repeat it, lower the lr first).
#   MAX_RESTARTS=20 bash run_with_restart.sh config_moe_100b.yaml --allow-spec-only
# Run the SAME command on every node. STATUS: never run on real GPUs.
set -uo pipefail
CONFIG="${1:?usage: run_with_restart.sh <config.yaml> [extra args]}"; shift || true
MAX="${MAX_RESTARTS:-10}"
OUT="$(python3 - "$CONFIG" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])); print(c['output_dir'])
PY
)"
STEPS="$(python3 - "$CONFIG" "$@" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])); args = sys.argv[2:]
print(int(args[args.index('--max-steps') + 1]) if '--max-steps' in args else int(c['max_steps']))
PY
)"
finished() { [ -f "$OUT/latest" ] && [ "$(cat "$OUT/latest")" -ge "$STEPS" ] && [ -f "$OUT/step_$STEPS/COMPLETE" ]; }
n=0; RESUME=""
while true; do
  [ -f "$OUT/latest" ] && RESUME="--resume"
  bash launch_moe.sh "$CONFIG" "$@" $RESUME 2>&1 | tee -a "$OUT.restart.log"
  rc=${PIPESTATUS[0]}
  if finished; then echo "finished: $OUT/step_$STEPS is complete"; exit 0; fi
  if grep -q "non-finite gradient (max_bad_steps" "$OUT.restart.log" 2>/dev/null; then echo "stopped for non-finite gradients: lower lr, then run again"; exit 1; fi
  n=$((n + 1)); echo "run stopped with exit code $rc before step $STEPS (restart $n of $MAX)"
  [ "$n" -ge "$MAX" ] && { echo "giving up after $MAX restarts"; exit 1; }
  sleep 20
done
