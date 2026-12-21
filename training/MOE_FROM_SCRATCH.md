# Sparse MoE pretraining from scratch

Pretraining means the weights start random and learn only from your text. It is not fine-tuning (`train_lora.py`).
Size any job first: **Behavior Lab > Pretrain MoE**.

## The design

A decoder-only transformer. Every layer has grouped-query attention with rotary positions and a **sparse Mixture-of-Experts** feed-forward: a router scores `n_experts` experts per token and only the best `top_k` run. The router weights are the softmax scores of those experts, renormalised. Two small extra losses keep it healthy: a load-balance loss (experts used evenly) and a router z-loss (router scores stay small).

| | Proof (`config_moe_proof.yaml`) | Target (`config_moe_target.yaml`) |
|---|---|---|
| Layers | 16 | 96 |
| Experts per layer / used per token | 64 / 8 | 512 / 8 |
| Hidden size / expert width | 768 / 384 | 4096 / 1152 |
| Total parameters | 0.98 B | 701 B |
| Active per token | 0.19 B | 16.1 B |
| Status | runnable, CPU-tested | **spec only**, refuses to start |

The proof is the same design shrunk to fit one 40-80 GB GPU. Its only purpose is to show, cheaply, that the code trains.

## What was tested (CPU only)

`python3 test_moe_model.py` and `python3 test_train_moe_scratch.py`:
- the parameter formula matches the real tensors, and the Lab's Scale planner gives the same counts;
- every token goes to exactly `top_k` experts; a token never sees later tokens;
- a short run learns a repeating pattern (loss 4.15 to 0.02);
- **expert parallelism on 2 processes gives the same loss and the same gradients as the single-process model** (largest difference about 4e-9);
- end to end: tokenise text, train on 1 process and on 2, write per-rank checkpoints, resume;
- the target config refuses to start.

**Never run on a GPU or a cluster.** Expect small fixes on the first real run (NCCL, bf16, memory).

## Run the proof (one RunPod GPU)

```bash
cd training
pip install torch pyyaml numpy
python prepare_tokens.py --input your_text.jsonl --out data/moe_proof --tokenizer byte   # or a licensed Hugging Face tokenizer
python train_moe_scratch.py --config config_moe_proof.yaml --dry-run     # parameters and memory; no GPU or data needed
python train_moe_scratch.py --config config_moe_proof.yaml --max-steps 20
bash launch_moe.sh config_moe_proof.yaml --max-steps 20                  # several GPUs: experts are split across all of them
```

Look at the log lines (`train_log.jsonl`):
- `ce` should fall from about `ln(vocabulary)` (5.6 for the byte tokenizer) toward a lower number;
- `busiest_expert_x` is the busiest expert's load divided by an even share: 1.0 is perfect, over about 3 means the router is collapsing onto a few experts (raise `aux_loss_coef`);
- `grad_norm` should not blow up; `val_ce` / `val_ppl` come from `val.bin`.

Train only on text you have the right to use. The byte tokenizer needs no download but is a smoke test; for a model you intend to keep, pick a tokenizer whose licence you have checked.

## Multi-GPU: how it is split

Run with N processes (`launch_moe.sh`, same command on every node). The 512 (or 64) experts are divided evenly across the N GPUs and tokens travel to the GPU that owns their expert and back (all-to-all). Everything else (attention, embeddings, routers) is copied on every GPU and their gradients are averaged. `ep_size` must equal the number of processes and divide `n_experts`.

## What is NOT built (and what the planner says because of it)

- **Sharding of the dense weights (FSDP).** At 700B these copies are about 84 GB of training state per GPU, which is why the planner says the target design "does not fit" with this code on H200s. Perfect sharding would need about 100 H200s.
- **Activation checkpointing** and **grouped expert kernels** (experts run in a Python loop: fine for 64, slow for 512).
- **Long context.** Train short first, then continue with a larger `rope_theta` and longer `seq_len` as a later stage. Context parallelism (splitting one sequence across GPUs) is not built.
- **FP8, pipeline parallelism, fault-tolerant checkpoints, a data pipeline for trillions of tokens.**
- **A real run.** Nothing here has used a GPU.

## Honest size of the target design (planner estimates)

About 11 TB of weights, gradients and optimizer state; about 10T training tokens; roughly 256 H200 GPUs for about 4 months; around $3M+ at $4.40 per GPU-hour and 35% of peak speed. A self-serve RunPod cluster tops out near 64 GPUs, so this needs a reserved cluster contract. Do not put benchmark or capability claims for a model like this into the product until a trained model has measured results.
