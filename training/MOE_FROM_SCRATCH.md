# Sparse MoE pretraining from scratch

Pretraining means the weights start random and learn only from your text. It is not fine-tuning (`train_lora.py`).
Size any job first: **Behavior Lab > Pretrain MoE**.

## The design: one model that thinks, sees, hears and speaks

Everything is tokens in one sequence read by one decoder.

- **Brain.** A decoder-only transformer. Every layer has grouped-query attention with rotary positions and a **sparse Mixture-of-Experts** feed-forward: a router scores `n_experts` experts per token and only the best `top_k` run. Router weights are the softmax scores of those experts, renormalised. Two small extra losses keep it healthy: a load-balance loss (experts used evenly) and a router z-loss (router scores stay small).
- **Eyes.** A vision encoder (patchify, then a transformer, trained from scratch) turns each image into `(image_size / patch_size)^2` tokens that replace `<image>` placeholders in the text.
- **Ears.** An audio encoder (16 kHz speech as a log-mel spectrogram, two strided convolutions, a transformer) turns speech into one token per 40 ms that replace `<audio_in>` placeholders.
- **Voice.** The model writes speech as discrete **audio-codec codes**, `audio_codebooks` codes per frame. A speech frame is one position: its input is the sum of its code embeddings, and one output head per codebook predicts the next frame. An audio codec decoder (not in this repository) turns the codes back into sound.

The last 4 ids of the vocabulary are reserved for the picture, speech-in, speech-out and end-of-speech markers.

| | Proof (`config_moe_proof.yaml`) | Target (`config_moe_target.yaml`) |
|---|---|---|
| Brain: layers | 16 | 96 |
| Experts per layer / used per token | 64 / 8 | 512 / 8 |
| Hidden size / expert width | 768 / 384 | 4096 / 1152 |
| Eyes | 64x64 images, 64 tokens, 4 layers | 448x448 images, 1,024 tokens, 24 layers |
| Ears | 80 mel bands, 4 layers | 128 mel bands, 24 layers |
| Voice | 4 codes per frame | 8 codes per frame |
| Total parameters | 0.99 B | 702 B |
| Active per token | 0.20 B | 17.1 B |
| Status | runnable, CPU-tested | **spec only**, refuses to start |

`config_moe_proof_text.yaml` is the same brain without eyes, ears and voice (0.98 B total): the quickest check that the core model trains.
The proof is the design shrunk to fit one 40-80 GB GPU. Its only purpose is to show, cheaply, that the code trains.

## What was tested (CPU only)

`python3 test_moe_model.py`, `python3 test_moe_multimodal.py` and `python3 test_train_moe_scratch.py`:
- the parameter formula matches the real tensors (text-only and multimodal), and the Lab's Scale planner gives the same counts;
- every token goes to exactly `top_k` experts; a token never sees later tokens;
- **each modality is actually used.** On a toy task the model, after 260 steps, names the picture it is shown (a bright quadrant), names the tone it hears, gives a different answer when the picture is swapped, and, asked for a pattern, writes exactly the requested speech frames;
- **expert parallelism on 2 processes gives the same loss and the same gradients as the single-process model**, also with images, speech in and speech out in the batch (largest difference about 3e-8);
- end to end: tokenise text, prepare a Behavior-Lab-style export with pictures and tones plus speech pairs, train on 1 and on 2 processes (text loss and speech loss both fall), write per-rank checkpoints, resume;
- the target config refuses to start; text-only data into a multimodal model is refused with a clear message.

**Never run on a GPU or a cluster.** Expect small fixes on the first real run (NCCL, bf16, memory).

## Run the proof (one RunPod GPU)

```bash
cd training
pip install torch pyyaml numpy pillow
# unzip Behavior Lab > Collaborative > "Multimodal export" into collab-export/
python prepare_multimodal.py --export collab-export --text your_text.jsonl --out data/mm_proof --tokenizer byte
python train_moe_scratch.py --config config_moe_proof.yaml --dry-run     # parameters and memory; no GPU or data needed
python train_moe_scratch.py --config config_moe_proof.yaml --max-steps 20
bash launch_moe.sh config_moe_proof.yaml --max-steps 20                  # several GPUs: experts are split across all of them
```

`prepare_multimodal.py` reads the export (`train.jsonl`, `images/`, `audio/` as 16 kHz mono PCM16 wav), plus optional plain text (`--text`) and speech pairs (`--speech-pairs`). The loss is on the assistant's words only.

**Teaching it to speak needs an audio codec you supply.** A speech pair is `{"prompt": "...", "codes": "codes/x.npy"}` where the `.npy` holds the reply as codec codes `[frames, codebooks]`. This repository contains no codec, neither to encode reply audio into codes for training nor to decode the model's codes into sound. Pick an open codec, check its licence, set `audio_codebooks` and `audio_codebook_size` to match, and add the encode and decode steps. Without speech pairs the model sees and hears but is not taught to speak.

Look at the log lines (`train_log.jsonl`):
- `ce` (text) should fall from about `ln(vocabulary)` (5.6 for the byte tokenizer); `audio_ce` (speech) falls once you supply speech pairs;
- `busiest_expert_x` is the busiest expert's load divided by an even share: 1.0 is perfect, over about 3 means the router is collapsing onto a few experts (raise `aux_loss_coef`);
- `grad_norm` should not blow up; `val_ce` / `val_ppl` come from the held-out split.

Train only on data you have the right to use. The byte tokenizer needs no download but is a smoke test; for a model you intend to keep, pick a tokenizer whose licence you have checked. Image and audio loading is simple (square resize, linear resampling); the data held in memory means this path is for proof-size corpora.

## Multi-GPU: how it is split

Run with N processes (`launch_moe.sh`, same command on every node). The 512 (or 64) experts are divided evenly across the N GPUs and tokens travel to the GPU that owns their expert and back (all-to-all). Everything else (attention, embeddings, routers, and the eyes, ears and voice parts) is copied on every GPU and their gradients are averaged. `ep_size` must equal the number of processes and divide `n_experts`.

## What is NOT built (and what the planner says because of it)

- **Sharding of the dense weights (FSDP).** At 700B these copies (including the eyes, ears and voice) are about 99 GB of training state per GPU, which is why the planner says the target design "does not fit" with this code on H200s. Perfect sharding would need about 100 H200s.
- **An audio codec** (see above), **video**, and a **tokenizer for images at native resolution** (images are squashed to a square).
- **Pretrained encoders.** The eyes and ears here start random like everything else. Swapping in pretrained open encoders would give better results sooner, but is a different design, and the licences must be checked.
- **Activation checkpointing** and **grouped expert kernels** (experts run in a Python loop: fine for 64, slow for 512).
- **Long context.** Train short first, then continue with a larger `rope_theta` and longer `seq_len` as a later stage. Context parallelism (splitting one sequence across GPUs) is not built.
- **FP8, pipeline parallelism, fault-tolerant checkpoints, a data pipeline for trillions of tokens.**
- **A real run.** Nothing here has used a GPU.

## Honest size of the target design (planner estimates)

About 11 TB of weights, gradients and optimizer state; about 10T training tokens; roughly 256 H200 GPUs for about 4 months; around $3M+ at $4.40 per GPU-hour and 35% of peak speed. A self-serve RunPod cluster tops out near 64 GPUs, so this needs a reserved cluster contract. Do not put benchmark or capability claims for a model like this into the product until a trained model has measured results.
