# Longer context (128K to 1M tokens) on the existing models

Status: **written, never run on real GPUs.** The settings are covered by a CPU-only test only.

## What limits context
1. **The model.** A checkpoint is trained for a context length. YaRN rope scaling stretches it (typically about 4x) with some quality loss on short text.
2. **GPU memory.** The KV cache grows with every token. Use Behavior Lab > Scale planner to see it: set the model, the context, and "Parallel chats".
3. **Training length.** Fine-tuning at 32K needs far more memory than at 4K, because activations grow with sequence length.

## Fine-tune for a longer context
`config_pro_long.yaml` sets `rope_scaling` (YaRN, factor 4.0 over a 32,768 native length) and `max_seq_len: 32768`.
Read the native length on the model card and set `factor` to target / native. Run `--preview`, then `--max-steps 5`, and only then raise `max_seq_len`.
Train on genuinely long documents (books, codebases, long transcripts); short examples teach nothing about long range.

## Serve it
- Hosted endpoints (Console > Endpoints) can now be created with 65,536 or 131,072 max context. vLLM refuses to start if the model plus its cache do not fit on the chosen GPU, so choose a GPU with room (H200 or B200 first).
- If the base model needs YaRN at serve time too, start vLLM with the same scaling, for example
  `--max-model-len 131072 --rope-scaling '{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}'`
  (flag spelling changes between vLLM versions; check `vllm serve --help`). Console endpoints add it for you: set "Stretch from (YaRN)" to the length the model was trained for (vLLM `--hf-overrides`, factor up to 8x). The flag format has not been run on a real pod yet.
- Chat in the Lab is capped by `NEXGEN_CONTEXT_TOKENS` (8,192 by default). Raise it only for an endpoint that really serves that length.

## What this does not give you
A 10M-token context. At the planned architecture's size the cache alone is about 3.9 TB for one conversation; see the Scale planner.
Always measure long-context quality (needle-in-a-haystack and your own tasks) before claiming a length.

## Axiom (from scratch): hybrid local + global attention
Status: **implemented in `moe_model.py` and covered by CPU tests; Axiom Core and Apex are not trained, and nothing has been trained or measured at long context.**

Full attention on every layer is what makes the cache huge. The option below changes only which tokens a layer may look at, with no new weights:
- `attn_window: 4096` makes most layers look only at the last 4,096 tokens. Their cache stops growing once the text is longer than the window.
- `global_every: 6` keeps every 6th layer global, so information can still travel across the whole text through those layers.
- `kv_cache_bytes: 1` plans for an fp8 cache (2 = bf16). `kv_cache_gb(cfg, tokens, conversations)` in `moe_model.py` computes the cache from the config.
- Default is `attn_window: 0` (all layers global, as before). The proof configs are unchanged. A model should be trained with the setting it will be used with; do not switch it on a finished model and expect the same quality.

Estimated KV cache for ONE conversation (from `kv_cache_gb`, not measured):

| Config | 128K tokens | 1M tokens | 10M tokens |
|---|---|---|---|
| Axiom Apex, all layers global | 52 GB | 393 GB | 3,932 GB |
| Axiom Apex, hybrid (bf16) | 10 GB | 67 GB | 657 GB |
| Axiom Apex, hybrid + fp8 cache | 5 GB | 33 GB | 328 GB |
| Axiom Core, hybrid (bf16) | 2 GB | 13 GB | 123 GB |

So the hybrid design makes about 1M tokens plausible on one multi-GPU node. 10M tokens is still hundreds of GB per conversation, so it is a research target, not something this change delivers.

Not done (larger follow-ups): the mask is a plain SDPA boolean mask, so training at very long sequences needs a sliding-window kernel (for example FlashAttention's window option) and context parallelism; compressed-KV attention (MLA) and linear-attention layers could cut the cache further but change the model more; rope_theta and sequence length must be raised in a later training stage.

## Training data for long context
- Behavior Lab has a "Long-context reasoning" behavior (Data Collection domain `long_context`): answer from the text, say where, and say "not in the text".
- `python make_long_context_data.py --n 200 --words 3000` makes synthetic needle-in-a-haystack examples (one fact, two facts to combine, and a fact that is absent). These train retrieval habits only; mix them with real long documents, and measure with held-out needles at the lengths you claim.
