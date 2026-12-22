# First GPU run: the order to try things in

Nothing in `training/` has ever touched a GPU. This is a checklist for the first RunPod session, cheapest step first. Stop the pod when you are not using it. Type any keys yourself; never paste them into chat.

## 0. One GPU (A100 / H100 80 GB), about an hour (done 22 Dec 2026 on an A100: see the table in MOE_FROM_SCRATCH.md)

```bash
git clone https://github.com/cardioailive1/Nexgen_Lab.git && cd Nexgen_Lab/training
pip install torch pyyaml numpy pillow          # RunPod PyTorch templates already have torch
bash gpu_smoke.sh                               # runs every check below that does not need your data; stops at the first failure
```

`gpu_smoke.sh` runs, in order: the CPU unit tests on the GPU machine (they must still pass), the proof config `--dry-run`, then a 30-step text-only run with each switch on its own (`loop`, `batched`, checkpointing) and prints tokens per second for each so you can see which is faster on that GPU. If a step fails, send me the last 40 lines of the output.

## 1. Real data, one GPU

1. `python prepare_multimodal.py --export collab-export --out data/mm_proof --tokenizer byte` (your approved Behavior Lab export).
2. `python train_moe_scratch.py --config config_moe_proof.yaml --max-steps 200`. Healthy: `ce` falls, `busiest_expert_x` stays under 3, `grad_norm` does not explode, `tokens_per_s` is steady.
3. `python export_full.py --run checkpoints/moe-proof-mm` and look at `val_ce`.

## 2. Speech (codec check done 22 Dec 2026: clear round trip on real audio; needs the real Mimi download; the pod can reach Hugging Face, the Lab sandbox cannot)

1. `pip install transformers`, then `python encode_speech_pairs.py --pairs pairs.jsonl --out data/speech --codec mimi`.
2. Check the codec itself first: `python check_codec.py --codec mimi --wav my_recording.wav --codebooks 8` encodes a recording, decodes it, writes `roundtrip.wav` and prints the code shape and a similarity number. Listen to it next to the original. If that sounds bad, nothing the model does can fix it.
3. Re-run `prepare_multimodal.py --speech-pairs data/speech/speech.jsonl`, train, then `speak.py ... --codec mimi`. A 1B model trained on a small set will not speak well; you are checking that the chain works and the loss `audio_ce` falls.

## 3. Several GPUs on one machine (2 to 8), about two hours

```bash
bash launch_moe.sh config_moe_proof.yaml --max-steps 50          # experts split across all GPUs
```
Then set `shard_dense: true` in a copy of the config and run again; the loss at the same step must match the run without it (small differences are normal in bf16). Then `activation_checkpointing: true` with a longer `seq_len` to see the memory drop.

## 4. Optional: pretrained eyes and ears

Set `vision_encoder` / `audio_encoder` as shown in `config_moe_proof.yaml`, run 20 steps. If the constructor complains about sizes, it tells you which numbers to change.

## 5. Only after all of that: the cluster question

Use the Pretrain MoE tab's planner with measured `tokens_per_s` before asking for a reserved cluster. The 700B design needs about 128 or more H200 even with every switch on.
