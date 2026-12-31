# Axiom training stages

The order, and what each script does. Stages 2-4 and the stage guard were tested on CPU with a tiny model only. The stage 1 script has run 30 steps of the 1B proof on one A100 (see MOE_FROM_SCRATCH.md) and nothing else on a GPU. No Axiom model has completed these stages.

| # | Stage | Script | Starts from | Data |
|---|-------|--------|-------------|------|
| 1 | Pretraining | `train_moe_scratch.py` (`stage: pretrain`) | scratch | tokens from `prepare_tokens.py --reserve-chat-tokens` |
| 2 | Mid-training (long context, domains) | `train_moe_scratch.py` (`stage: midtrain`, `init_from`) | finished pretraining | long documents and domain text |
| 3 | Supervised fine-tuning | `prepare_sft.py` then `sft_moe.py` | finished pretraining or mid-training | Behavior Lab dataset, target Axiom |
| 4 | Preference and safety tuning | `prepare_dpo.py` then `dpo_moe.py` | finished SFT | approved pairs from the Behavior Lab Preference tab |

## Do this before pretraining starts: reserve the chat tokens
Axiom's chat format uses four tokens: `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>` (see `axiom_chat.py`). They must be in the vocabulary, and so in the embedding table, from the first pretraining step. Tokenise every Axiom corpus with `--reserve-chat-tokens` (in `prepare_tokens.py` and `prepare_tokens_sharded.py`). A corpus tokenised without them can still be pretrained on, but SFT will refuse it, and adding the tokens later means new untrained embeddings. The Seed 1B proof corpus must be re-tokenised this way to be usable for SFT.

## The guard (`stages.py`)
Every checkpoint's `meta.json` records `stage`, `completed`, `tokens` (summed over the lineage), `parent` and `stage_history`.
- Mid-training and SFT refuse a base that did not finish its planned steps, and a base that saw fewer than `--min-base-tokens` (default 1,000,000,000). `--allow-weak-base` skips the token check for pipeline tests; it never skips the "finished" check.
- DPO accepts only a finished `sft` checkpoint. SFT will not start from an SFT or preference checkpoint.
- `python stages.py lineage checkpoints/moe-proof-dpo` prints the chain.
- Old checkpoints without stage fields count as unfinished pretraining and are refused.
The 1B-token default is a placeholder floor, not evidence that 1B tokens is enough; change it for your base.

## What is not covered
- Multi-GPU runs of stages 2-4 (the code uses the same distributed path as pretraining, and checkpoints must be resumed with the same number of processes).
- SFT and DPO do not support the multimodal data path; they are text-only.
- DPO holds no second model: reference log-probabilities are computed once, before training. The router load-balancing loss is not applied in DPO.
- Whether a tuned model is safer or better is judged by the PROOF tab (golden set, safety suite), not by loss or pair accuracy.
