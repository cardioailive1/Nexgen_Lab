#!/usr/bin/env bash
# Prepares a GPU pod for continued pre-training + vLLM evaluation.
# vLLM pins its own torch build, so it goes in a separate venv; training keeps the system python.
set -e
cd "$(dirname "$0")"
pip install -q -r requirements.txt
if [ ! -x /workspace/venv-vllm/bin/python ]; then
  python -m venv /workspace/venv-vllm
  /workspace/venv-vllm/bin/pip install -q --upgrade pip
  /workspace/venv-vllm/bin/pip install -q vllm pyyaml
fi
echo "ready. Run: python run_cpt.py --config config_pro_cpt.yaml --data corpus.jsonl"
