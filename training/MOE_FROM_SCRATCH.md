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
| Voice | 8 codes per frame (Mimi) | 8 codes per frame |
| Total parameters | 1.01 B | 702 B |
| Active per token | 0.22 B | 17.1 B |
| Status | runnable, CPU-tested | **spec only**, refuses to start |

`config_moe_proof_text.yaml` is the same brain without eyes, ears and voice (0.98 B total): the quickest check that the core model trains.
The proof is the design shrunk to fit one 40-80 GB GPU. Its only purpose is to show, cheaply, that the code trains.

## What was tested (CPU only)

`test_moe_model.py`, `test_moe_multimodal.py`, `test_moe_scale.py`, `test_moe_pretrained.py`, `test_speech_pipeline.py`, `test_video.py`, `test_prepare_sharded.py` and `test_train_moe_scratch.py`:
- the parameter formula matches the real tensors (text-only and multimodal), and the Lab's Scale planner gives the same counts;
- every token goes to exactly `top_k` experts; a token never sees later tokens;
- **each modality is actually used.** On a toy task the model, after 260 steps, names the picture it is shown (a bright quadrant), names the tone it hears, gives a different answer when the picture is swapped, and, asked for a pattern, writes exactly the requested speech frames;
- **expert parallelism on 2 processes gives the same loss and the same gradients as the single-process model**, also with images, speech in and speech out in the batch (largest difference about 3e-8);
- end to end: tokenise text, prepare a Behavior-Lab-style export with pictures and tones plus speech pairs, train on 1 and on 2 processes (text loss and speech loss both fall), write per-rank checkpoints, resume;
- FSDP-sharded dense weights, activation checkpointing and batched experts each give the same loss and gradients as the plain model on 2 processes (about 1.5e-8), the global gradient norm is the same on every rank, and a sharded checkpoint resumes;
- the speech chain (wav replies, codes, training, merged checkpoint, `speak.py`, wav, codes again) reproduces the exact requested speech and stops by itself (with the stand-in tone codec), and the Mimi wrapper runs against the real `transformers` code with a tiny random model;
- pretrained SigLIP-style eyes and Whisper-style ears (tiny random towers) load without being overwritten, stay frozen, and the brain learns to use them; a video clip becomes ordered frames; the sharded tokeniser matches the single-file one, resumes, and the trainer reads its output;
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

**Teaching it to speak.** Record (or license) spoken replies, list them in `pairs.jsonl` as `{"prompt": "what the user says", "audio": "reply.wav"}`, and run `python encode_speech_pairs.py --pairs pairs.jsonl --out data/speech --codec mimi`. That turns each reply into codec codes with the open **Mimi** codec (Kyutai, on Hugging Face as `kyutai/mimi`; its model card lists CC-BY 4.0, which requires attribution, so check it suits your product; wording to use is in `ATTRIBUTIONS.md`). Before training, run `python check_codec.py --codec mimi --wav <a recording>` on a machine that can download from Hugging Face to hear the codec's round trip. Mimi makes 12.5 frames a second with 2048 codes per codebook; we use 8 codebooks, which is what the proof and target configs expect. Pass `--speech-pairs data/speech/speech.jsonl` to `prepare_multimodal.py`. Without speech pairs the model sees and hears but is not taught to speak.

To hear a model: `python export_full.py --run checkpoints/moe-proof-mm` joins the per-GPU checkpoint files into one file, then `python speak.py --model <that file> --prompt "Hello" --codec mimi --out reply.wav`. Generation recomputes the whole sequence for every frame (no cache): fine for tests and short replies. The model learns when to stop talking (an end marker), and the text head is trained on a "more speech follows" target for that.

**Video.** A message block `{"type": "video", "video": "videos/x.mp4"}` in the export's `train.jsonl` is sampled at `--video-fps` (default 1) up to `--max-video-frames` (default 8) frames; each frame is read like an image, one after another (needs `ffmpeg`). Tokens per clip = frames x tokens per image, so mind `max_seq_len`. The audio track of a video is not used; there are no learned time embeddings (the order in the sequence is the only clock).

**Pretrained eyes and ears (optional).** Instead of training them from scratch, set in the model section `vision_encoder: google/siglip-base-patch16-224` (with `image_size: 224, patch_size: 16, vision_dim: 768`) and/or `audio_encoder: openai/whisper-small` (with `n_mels: 80, audio_dim: 768`, clips of exactly 30 s: `prepare_multimodal.py --audio-frames 3000`, pooled by `audio_pool: 4` into 375 tokens per clip). Requires `pip install transformers`. The tower is frozen by default (`vision_freeze` / `audio_freeze`) and only a projection into the brain is trained; the parameter counts then include only that projection. Tested with tiny random towers only. As far as I know both families are published under permissive licences (Apache-2.0 and MIT on their model cards) but check the card of the exact checkpoint you use.

Look at the log lines (`train_log.jsonl`):
- `ce` (text) should fall from about `ln(vocabulary)` (5.6 for the byte tokenizer); `audio_ce` (speech) falls once you supply speech pairs;
- `busiest_expert_x` is the busiest expert's load divided by an even share: 1.0 is perfect, over about 3 means the router is collapsing onto a few experts (raise `aux_loss_coef`);
- `grad_norm` should not blow up; `val_ce` / `val_ppl` come from the held-out split.

Train only on data you have the right to use. The byte tokenizer needs no download but is a smoke test; for a model you intend to keep, pick a tokenizer whose licence you have checked. Image and audio loading is simple (square resize, linear resampling); the data held in memory means this path is for proof-size corpora.

## Multi-GPU: how it is split, and the memory switches

Run with N processes (`launch_moe.sh`, same command on every node). The 512 (or 64) experts are divided evenly across the N GPUs and tokens travel to the GPU that owns their expert and back (all-to-all). `ep_size` must equal the number of processes and divide `n_experts`. Three switches in the config change memory and speed but never the maths (each is tested to give the same loss and gradients as the plain model):

- `shard_dense: true` (top level of the config). PyTorch FSDP2 (`fully_shard`) splits everything that is NOT an expert (attention, embeddings, routers, eyes, ears, voice) across the GPUs: weights, gradients and Adam state are 1/N per GPU, and each layer's weights are gathered just before it runs. Checkpoints then hold each rank's piece, so a run must be resumed with the same number of GPUs; `export_full.py` joins them. Frozen pretrained towers work with it but that combination is untested. With it off, those weights are copied on every GPU.
- `model.activation_checkpointing: true` recomputes each layer in the backward pass: activation memory drops from every layer to one layer plus one input per layer, for roughly 30% more compute.
- `model.expert_impl: batched` runs all of a GPU's experts in three batched matrix multiplies instead of a Python loop; rows are padded to the busiest expert, so it wastes work if routing is very uneven. Whether it is faster on a real GPU is unmeasured. `model.expert_impl: grouped` uses `torch._grouped_mm` (no padding; bf16/fp16 and sizes that are multiples of 8, otherwise it falls back to the loop): it matches the loop on CPU, speed on a GPU is unmeasured. A hand-written fused kernel is not built.

Gradient clipping uses the norm of the whole model on every rank (an earlier version clipped each rank by a different number when experts were split; fixed).

Big text corpora: `python prepare_tokens_sharded.py --input 'corpus/*.jsonl' 'more/*.jsonl.gz' --out data/big --tokenizer <name> --workers 8` tokenises in parallel into shard files, can be re-run after an interruption (finished pieces are skipped), and `train_moe_scratch.py` reads the folder directly. It tokenises; it does not supply the corpus.

## First GPU measurements (22 Dec 2026, one RunPod A100-SXM4-80GB, PyTorch 2.8.0, bf16)

`gpu_smoke.sh`: the text-only proof model (1.0B total, 0.14B active at the smoke test's tiny vocabulary), micro-batch 8 x 1,024 tokens, 30 steps. These are speed checks on synthetic text, not quality results.

| expert_impl | activation checkpointing | tokens per second | share of the A100's bf16 peak* |
|---|---|---|---|
| loop | off | 7,543 | about 2.0% |
| loop | on | 5,965 | about 1.6% |
| batched | off | 14,058 | about 3.8% |
| batched | on | 11,147 | about 3.0% |

*6 x active parameters x tokens per second / 312 TFLOPs; attention maths ignored, so this is a rough lower bound.
What this says: `batched` is about 1.9x faster than `loop`; checkpointing costs about 21% speed (for the memory it saves); the CPU unit tests also pass on the pod. The speed is far below the 35% the planner assumes for a large run. A model this small has small matrices and a GPU is poorly used at this size, so this does NOT predict the big model's speed, but it means the planner's cost and time numbers are an unmeasured assumption and could easily be several times worse. Also seen: `busiest_expert_x` was 5.8 to 6.6 after 30 steps (the router starts uneven; healthy runs should come down toward 1 to 2, so watch it in a longer run, and raise `aux_loss_coef` if it stays above 3). Peak GPU memory was not recorded.
Not measured yet: multi-GPU runs (expert parallelism and FSDP over NCCL), the multimodal config on a GPU, real speech data.

## What is NOT built

- **Most of a real run.** One A100 has run the text-only proof model for 30 steps with every speed switch (table above). Still untried on GPUs: several GPUs at once (NCCL, expert parallelism, FSDP), the multimodal config, real data and long runs. `GPU_RUNBOOK.md` is the order to try things in.
- **Pretrained encoder weights.** Real Mimi weights HAVE been checked (22 Dec 2026, RunPod pod, `check_codec.py`): a 20 s speech clip gave 250 frames x 8 codes, decoded to 20 s of clear audio, loudness correlation 0.99. The SigLIP/Whisper wrappers have only run with tiny random towers. How well the MODEL speaks is still unknown: it has not been trained on a GPU.
- **The corpus.** About 10T tokens of cleaned, licensed text, images and speech for the target. The download (`fetch_corpus.py`) and cleaning (`clean_corpus.py`) tools exist; the data itself has not been collected.
- **Context parallelism on a GPU cluster.** It is wired into the loop (`cp_size`) and CPU-tested; never run on GPUs. Train short first, then continue with a larger `rope_theta` and longer `seq_len` (mid-training, see AXIOM_STAGES.md).
- **Fault tolerance is written, not proven on a cluster:** atomic checkpoints with a COMPLETE marker, resume from the newest complete one, `keep_checkpoints`, clean stop on SIGTERM, skipping non-finite steps, `run_with_restart.sh` (CPU-tested). It cannot resume on a different number of GPUs.
- **Image generation (drawing), CPU-tested on a toy task only** (`image_gen: true`, off by default). Axiom draws the way it speaks: a picture becomes `image_grid x image_grid` discrete codes (`image_codebook_size` values each) from an image codec, the model writes the codes one at a time after an `<image_out>` marker, and the codec turns them back into pixels. Pieces: `image_codec.py` (a small VQ-VAE trainer/codec, with the interface any bigger tokenizer would need), `encode_image_pairs.py` (pictures to codes), `prepare_multimodal.py --image-pairs` (training data; `--image-prompt-drop` leaves the prompt out of some examples for classifier-free guidance), the `image_ce` loss in `train_moe_scratch.py`, `MoETransformer.draw()` (sampling, top-k, guidance) and `draw.py` (prompt to .png). Two more ids are reserved (`<image_out>` = vocab-6, `</image_out>` = vocab-5), so a model with `image_gen` needs a vocabulary two ids larger (prepare_multimodal does this). Parameter cost: `2 x image_codebook_size x d_model`, for example 268M at 16384 codes and d_model 8192. **Tested:** a toy run (8 prompts, 16x16 pictures, 4x4 grid) trains the codec, the data prep, the trainer and `draw.py`, and the drawn picture has the right colour on the right side 8/8 times. **Not shown, and not to be claimed:** any real picture quality. The codec is small and blurs everything but flat shapes; photographs and text in pictures need a much larger, properly trained tokenizer plus millions of captioned pictures, neither of which exists here. Drawing is slow (no KV cache for it), the 1D position encoding ignores the 2D layout of the grid, and it is not wired into SFT/DPO scripts, pipeline parallelism or context parallelism. The Seed proof model has not been trained to draw.
- **Written but only CPU-tested:** pipeline parallelism (`train_moe_pipeline.py`, GPipe schedule, text-only), the grouped expert matmul, an FP8 EMULATION (`expert_fp8`, rounding only, not faster), real FP8 matmuls in the experts and attention (`expert_fp8_real`, `attn_fp8_real`, torch._scaled_mm), delayed scaling, an FP8 all-to-all and an experimental FP8 optimizer state (`optimizer: adamw_fp8`); GPU kernels and speed untested, run `fp8_check.py` on an H100, and `clean_corpus.py` (cleaning, dedup, personal-data scrubbing, test-set removal). Details and limits: SCALE_LADDER.md.
- **FP8 switches** for the head, towers and router, a frozen FP8 weight format (`fp8_store.py`), `adamw_fp8` in SFT/DPO, EXPERIMENTAL FP8 trainable master weights (`fp8_master_weights`), FP8 for pretrained towers (`tower_fp8_pretrained`), a KV cache with an FP8 option (`generate_cached`, `kv_cache_fp8`) and fused Triton FP8 kernels (`fused_fp8_kernels`; checked only in the Triton CPU interpreter, never compiled on a GPU) exist too (CPU-tested, off by default). **Still missing:** 1F1B pipeline scheduling, a ring buffer for sliding-window KV caches, a KV cache under expert/context parallelism, images at native resolution (images are squashed to a square), audio from video files.
- **The order to climb in, with pass/fail gates at every rung:** SCALE_LADDER.md.

## Honest size of the target design (planner estimates)

About 11 TB of weights, gradients and optimizer state; about 10T training tokens; roughly 256 H200 GPUs for about 4 months; around $3M+ at $4.40 per GPU-hour and 35% of peak speed. With `shard_dense` and activation checkpointing on, the planner says the shipped code fits from 128 H200 (about 44 GB of state plus about 8 GB of activations per GPU at 256). A self-serve RunPod cluster tops out near 64 GPUs, so this needs a reserved cluster contract. Do not put benchmark or capability claims for a model like this into the product until a trained model has measured results.

## Do the eyes and ears work? (22 Dec 2026, same A100, multimodal proof model 0.965B total / 0.172B active)

Trained on the synthetic demo set from `make_demo_export.py` (570 train examples: which quarter of a picture is bright, how high a tone is, one text reply), then asked about FRESH pictures and tones with `eval_demo.py` (chance is 25%; the blank-picture and silence controls stay at 25%).

| steps | train / val loss | pictures | tones |
|---|---|---|---|
| 200 (lr 3e-4) | 0.04 / 0.08 | 40/40 | 11/40 (chance) |
| 1,000 (resumed) | 0.0 / 0.0 | 40/40 | 40/40 |

What this says: the picture path, the audio path and the text brain train together and the model answers from what it is shown, not from guessing. The tone path needed more steps than the picture path. A low loss alone hid that at step 200, so check with `eval_demo.py`. What it does NOT say: this is a toy task with four classes on synthetic data. It is not a quality result, and nothing here measures reasoning, real photos, real speech or the speech-out voice. Router balance (`busiest_expert_x`) came down from about 6 to about 2.3-3 over the longer run.

## Axiom Core (AX-100B), the chosen size (22 Dec 2026): about 103B total, 5.3B active, 110B tokens

`config_moe_100b.yaml` (status spec_only). 40 layers, d_model 2560, 256 experts with 8 used per token (5.2% of the weights active), expert width 1280, 128k vocabulary, eyes/ears/voice at the target's sizes, 4,096-token sequences. Counts: 102,843,571,968 total, 5,326,003,968 active, 2,180,275,968 dense (pinned in the planner test and checked against `count_params`). Tokens: 110B, about 20 per active parameter, 1,048,576 tokens per step on 32 H200 (105,000 steps).

Planner estimate on H200 at $4.40: memory needs at least 16 GPUs (shard_dense + checkpointing); 32 planned. 6.6K GPU-hours (about $29K, 9 days on 32 GPUs) at an assumed 15% of peak speed; about 25K GPU-hours (about $109K, 32 days) at the 4% measured on the small proof model. Plan for that range. These are estimates, not measurements at this size.

Gates before spending on it: (1) speech output trained with real Mimi codes, (2) a 2-8 GPU run over NCCL for expert parallelism and FSDP, (3) busiest expert under 3x its fair share, (4) a measured tokens-per-second on at least 8 GPUs, (5) a licensed text, picture and audio corpus of about 110B tokens, which does not exist in this repo yet. A short-token run of a 100B model is not worth it: with only 5B tokens it would see under 1 token per active parameter and learn little.

## The training pipeline (`pipeline.py`)

One resumable command from data to a trained, exported, checked model:

```bash
python pipeline.py --name axiom-proof --config config_moe_proof.yaml --export demo/export --tokenizer byte --demo      # the 1B proof on demo data
python pipeline.py --name axiom --config config_moe_100b.yaml --text 'corpus/*.jsonl' --export export --tokenizer <name> --gpus 32 --allow-spec-only
```

Stages: check, speech (if you pass `--speech-pairs-raw`), data, plan (dry run), train, export, eval, report. Each finished stage is remembered in `runs/<name>/pipeline_state.json`, so running the same command again after a crash continues from the newest checkpoint. `--from STAGE`, `--only STAGE`, `--force`, `--print` (show commands without running) and `--max-steps N` are available. The held-out check is the validation loss from the training log; with `--demo` it also runs `eval_demo.py` on fresh pictures and tones. The result is `runs/<name>/report.json`.

Tested on CPU end to end with demo data (`test_pipeline.py`): it finishes, a second run skips every finished stage, a spec-only config is refused without `--allow-spec-only`, `--print` runs nothing, and a GPU count that does not divide the experts is refused. NOT tested: more than one GPU, a real corpus, the speech stage with real Mimi, a crash in the middle of a long run. It tokenises and trains; it does not supply a corpus and it does not start or stop rented GPUs, so start the pod yourself and stop it when the summary prints.

## Names (23 Dec 2026)

The series is **Axiom**. Its tiers, written short: **Axiom Seed** (1B, the proof model, `config_moe_proof*.yaml`), **Axiom Core** (103B total / 5.3B active, the size chosen to train, `config_moe_100b.yaml`) and **Axiom Apex** (702B total, the long-term design, `config_moe_target.yaml`, spec only) and **Axiom Zenith** (1.8T total / 47.5B active, the top tier, in development, `config_moe_1p8t.yaml`, spec only: not trained, no compute committed). For file and folder names use the size codes **AX-1B**, **AX-100B** and **AX-700B** (checkpoint folders `checkpoints/ax-100b` and `checkpoints/ax-700b`). The proof configs keep their old checkpoint folders so existing commands keep working. Trademark and name availability have not been checked.

## Does the voice work? (23 Dec 2026, A100, real Mimi codes, Axiom Seed 1B proof)

`pipeline.py --speech-pairs-raw demo/pairs.jsonl --codec mimi --max-steps 1000` on the demo data with four spoken replies (a two-note pattern per prompt, `make_demo_export.py --with-speech`). Training took 1,312 s; `audio_ce` fell from a real number to about 0.0001. Then `check_speech_demo.py` made the model say each reply, decoded it with Mimi (25 frames, 2.0 s each) and measured the pitch of four half-second windows: **16 of 16 right**. Pictures 40/40 and tones 39/40 on fresh inputs in the same run.

What it says: the whole speech-out chain (reply wavs to Mimi codes, training the voice head, generating codes frame by frame, stopping, decoding to sound) works on a GPU with the real codec. What it does NOT say: there are only four fixed replies, so the model may mostly have memorised them. It is not a test of new sentences, natural speech or a real voice. Next for the voice: many different sentences and a real recorded or licensed voice.

## Data plan for Axiom Core: 110 B tokens (23 Dec 2026)

Status: **plan only. No data has been downloaded or processed.** The plan is in `training/data_plan_ax100b.yaml` and shown in the Lab (Behavior Lab, Pretrain MoE, "DATA PLAN" card).

- Mix: 28 B openly licensed general text, 24 B web text, 14 B multilingual, 14 B code, 10 B maths and science, 5 B instructions, 12 B image tokens (about 11.7 M pictures at 1,024 tokens, assumed), 3 B speech positions (about 67,000 hours at 12.5 a second, assumed). Confirm the two assumptions against the model code before building.
- Sources: public-domain and openly licensed only: Common Pile, Common Corpus, PD12M, Libri-Light, Common Voice, VoxPopuli, LibriSpeech, YouTube-Commons transcripts. Also planned after the company's lawyer cleared them (keep the written clearance and its conditions with the corpus records): FineWeb, FineWeb-Edu, Dolma, GigaSpeech, Emilia. The audit tool counts records from these sources as 'cleared'.
- Licence rules: allowed / needs a decision (share-alike, copyleft) / blocked (non-commercial, no-derivatives, unknown).
- Tools: `python data_plan.py check` (plan adds up) and `python data_plan.py audit records/*.jsonl` (tokens per slice against target, and any record whose licence is not allowed). Records are one JSON line per document or batch: `{"slice", "source", "licence", "tokens"}`; they also feed the EU training-content summary.
- Fetching: `python fetch_corpus.py plan|run|status` downloads the text sources on a pod (quota per source, licence gate, record per file, resumable). **Untested against the real servers**: repo ids and file patterns come from memory and the tool stops with a message if a pattern matches nothing. It does not clean or deduplicate, and images, speech, code, maths and Dolma are fetched by hand.
- Tests: `python -m unittest test_data_plan test_fetch_corpus` (CPU, uses a local mirror). The Lab card numbers are checked against the YAML by that test.
- Open: share-alike licences (lawyer), own data (owner consent), the voice, a 128k-vocab tokenizer trained on the mix, and a small trial build before the full corpus.

## After pretraining
The later stages (mid-training, supervised fine-tuning, preference tuning), the chat tokens that must be reserved before pretraining, and the stage guard are in AXIOM_STAGES.md.
