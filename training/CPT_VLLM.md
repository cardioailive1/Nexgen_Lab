# Continued pre-training + vLLM evaluation

**What this is:** a stage that runs *before* instruction fine-tuning. It continues next-token training of the
Flash/Pro base on raw domain text so the model absorbs the vocabulary and facts of your field, then proves it
worked by comparing base vs trained model in **vLLM**.

**What it is not:** pre-training from scratch (trillions of tokens, a GPU cluster). vLLM itself is an inference
engine and does no training; here it does the evaluation and serving.

## Pipeline
`train_cpt.py` (QLoRA, packed 4096-token blocks, all-token loss) → `merge_adapter.py` (bf16 merge) →
`vllm_eval.py` (domain + general perplexity, sample completions) → `train_lora.py` on the merged model (SFT as usual).
`run_cpt.py` chains the first three.

## From the Console
1. Model Training → New Training Job → **Training Stage: Continued pre-training**, base Flash or Pro, dataset = raw text
   (`text` field/column, or a .txt file; chat records are flattened).
2. Auto-Provision GPU (Pro: 80 GB; Flash: 24-48 GB). The pod clones this repo and builds a vLLM venv in the background
   (`/workspace/cpt_setup.log`).
3. In JupyterLab: `cd /workspace/Nexgen_Lab/training && python run_cpt.py --lab-config /workspace/config.yaml`.
4. Metrics (loss, perplexity, vLLM comparison) are reported back to the job.

## By hand
```bash
bash setup_cpt.sh
python train_cpt.py --config config_pro_cpt.yaml --data corpus.jsonl --preview      # token count, no GPU
python run_cpt.py   --config config_pro_cpt.yaml --data corpus.jsonl --max-steps 5  # smoke test
python run_cpt.py   --config config_pro_cpt.yaml --data corpus.jsonl
```

## Reading the result
| Check | Good | Bad |
|---|---|---|
| domain perplexity (held-out) | falls vs base | flat/up: corpus too small or lr too low |
| general perplexity | within ~15% of base | rises more: forgetting. Lower `learning_rate`, mix 20-30% general text into the corpus |

## Notes
- Under ~5M tokens CPT mostly memorises; use SFT instead. A useful run is 50M+ tokens.
- Verified here: corpus reading/packing and config loading. Not verified here (needs a GPU): training, merge, vLLM runs;
  start with `--max-steps 5` on the pod.
- Flash config uses `Qwen/Qwen3.5-9B`; confirm the exact repo id and prefer a *base* (non-instruct) checkpoint for CPT.
