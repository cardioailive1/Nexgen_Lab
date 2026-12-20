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
