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

## Sliding-window kernel, compressed-KV attention (MLA) and context parallelism
Status: **implemented in `moe_model.py`, covered by `test_long_context_attention.py` on CPU. Never run on a GPU. Quality unmeasured.**

- **`attn_impl`** chooses how windowed layers are computed. `blocked` (what `auto` uses on text longer than 2 windows) is plain PyTorch with O(T x window) memory instead of O(T^2) and gives the same numbers and gradients as the full mask (tested). `flash` uses FlashAttention's window option; it needs the `flash_attn` package and a GPU, and has not been run here. Speed on real GPUs is unmeasured; a fused kernel will be faster than `blocked`.
- **`attn_type: mla`** caches one latent of `kv_lora_rank` numbers (default 4 x head_dim) plus one shared rope key of `mla_rope_dim` numbers (default head_dim / 2) per token and layer, instead of 2 x n_kv_heads x head_dim. Every head gets its own keys and values from the latent. It has different weights from `gqa` (Apex 702.6B instead of 702.0B; Core 103.0B instead of 102.8B), so it has to be chosen before training and is NOT switched on in the configs. It works with the window too.
- **Context parallelism** splits one long sequence across GPUs. `model.set_context_parallel(group)`; each rank then passes only its own piece of the text (rank r holds tokens r x T to (r+1) x T - 1). Attention all-gathers the keys and values (for MLA, the small latent, which is cheaper) and positions are offset per rank. Tested on 2 CPU processes: outputs and summed gradients match one process on the whole sequence, for GQA, hybrid GQA and hybrid MLA. **It is wired into `train_moe_scratch.py`** with `cp_size: N` in the config (text-only; `cp_size` must divide the number of processes and `seq_len`): ranks of one group read the same sequence and each takes its slice, and the existing averaging over all ranks gives the right gradient (each rank's loss is the mean over its slice). Tested on 2 CPU processes (the loss falls; the attention maths is checked against one process in `test_long_context_attention.py`). It has not been combined with FSDP-sharded dense weights, and nothing was run on a GPU. Gathering all keys and values on every rank limits how far this goes; ring attention would be the next step.
- **Training data and the real claim.** None of this proves a model works at 1M tokens. That needs a trained model and held-out needle tests at the lengths you claim.

Estimated KV cache for ONE conversation (from `kv_cache_gb`):

| Config | 128K | 1M | 10M |
|---|---|---|---|
| Apex hybrid GQA (in the config), bf16 | 10 GB | 67 GB | 657 GB |
| Apex hybrid MLA, bf16 | 3 GB | 19 GB | 185 GB |
| Apex hybrid MLA, fp8 cache | 1 GB | 9 GB | 92 GB |
| Core hybrid GQA (in the config), bf16 | 2 GB | 13 GB | 123 GB |
| Core hybrid MLA, bf16 | 1 GB | 7 GB | 69 GB |

## Training data for long context
- Behavior Lab has a "Long-context reasoning" behavior (Data Collection domain `long_context`): answer from the text, say where, and say "not in the text".
- `python make_long_context_data.py --n 200 --words 3000` makes synthetic needle-in-a-haystack examples (one fact, two facts to combine, and a fact that is absent). These train retrieval habits only; mix them with real long documents, and measure with held-out needles at the lengths you claim.

## Measure a served model: `needle_test.py`
Run it against a Console endpoint (or any OpenAI-compatible URL) BEFORE claiming a context length:

    export NEEDLE_API_KEY=...        # the endpoint's key; never on the command line
    python needle_test.py --url https://YOUR-ENDPOINT/v1 --model YOUR-SERVED-NAME --lengths 8192,32768,65536,131072

It hides one fact at 10%, 50% and 90% depth (with two decoy facts) in a long made-up document, asks for it, and prints recall per length and depth plus the longest length that reaches 90% at every depth. Lengths are about that many prompt tokens (sized from the server's own token count, so any tokenizer works; real prompts come out a few percent shorter). A length the endpoint cannot hold shows as an error, not a model failure. Passing this is the minimum, not proof of good long-document reasoning. Tested only against a fake local server; not yet run on a real endpoint.
