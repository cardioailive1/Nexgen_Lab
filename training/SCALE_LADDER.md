# The scale ladder: from the 1B proof to the 1.8T design

Axiom has never been trained above 1B parameters, and the only GPU run so far is 30 steps of the 1B proof on one A100. The 1.8T design (`config_moe_1p8t.yaml`, if present in your checkout) is a spec. This page is the order in which it may be attempted. Each rung has a gate that `ladder.py` checks from what the run left behind; you cannot pass rung N before rung N-1, and a run on CPU can never pass a GPU rung.

```
python ladder.py list          # rungs, hardware, commands, gates
python ladder.py status        # what has passed, and the next command
python ladder.py check <rung> --out <output_dir> [--gpus N --peak-tflops 989 --gpu-mem-gb 141]
```

| # | Rung | Hardware | Proves |
|---|------|----------|--------|
| 0 | `cpu` | any | every CPU test passes |
| 1 | `proof_1gpu` | 1 GPU | the 1B proof trains: loss falls, experts balanced, memory fits, checkpoint complete |
| 2 | `nccl_8gpu` | 8 GPUs | all_reduce and the expert exchange (all_to_all) are correct; ranks agree on the loss; bandwidth reported |
| 3 | `proof_8gpu` | 8 GPUs | the proof trains across 8 GPUs, stops cleanly on SIGTERM and resumes with the loss continuing |
| 4 | `nccl_32gpu` | 4 nodes | the same communication checks across nodes |
| 5 | `core_32gpu` | 32 GPUs | Axiom Core (103B), 200 steps, with a restart; measured MFU |
| 6 | `nccl_512gpu` | 512 GPUs | the communication checks at the size the 1.8T design needs (one expert group per GPU) |
| 7 | `design_512gpu` | 512 GPUs | the 1.8T design, 100 steps, with a restart |

## Tools
- `nccl_check.py` / `launch_nccl_check.sh`: correctness and bandwidth of the communication. The bandwidth is reported, not judged: compare it with your hardware's spec.
- `train_moe_scratch.py` now: atomic per-rank checkpoint files, a `COMPLETE` marker written only after every rank finished, `keep_checkpoints: N`, resume from the newest complete checkpoint (refuses a different process count), clean stop on SIGTERM/SIGUSR1 (saves, exit 143), non-finite gradient steps skipped (stops after `max_bad_steps`, default 5, without saving a broken model), a `resumed` event in `train_log.jsonl`, `skipped_steps` and `max_mem_gb` in the log, data seeded by resume step so a resumed run does not replay data, shards opened on demand (`max_open_shards`), `data_mix: {name-substring: weight}` to reweight sources, and `cp_size` for context parallelism.
- `run_with_restart.sh <config>`: relaunch with `--resume` after a crash or preemption until the final checkpoint is complete.

## Newer pieces, CPU-tested only (not in any rung)
- `train_moe_pipeline.py` + `pipeline_moe.py`: pipeline parallelism. `pp_size: P` splits the layers into P stages (`pp_layers: [..]` for uneven splits); each stage's processes share its experts (expert parallelism inside a stage). Schedule is plain GPipe (all forwards, then all backwards), so the idle "bubble" is (P-1)/(P-1+microbatches): use `grad_accum` of at least 4x P. Activations travel as float32 and every layer is recomputed in the backward pass. Text-only, untied embeddings; it refuses `cp_size`, `shard_dense`, multimodal and `init_from`. It has the same checkpoint safety as the main script (a checkpoint written with one layout is refused by another). Tested on gloo with 2 and 3 stages against the unsplit model (same loss, gradients equal to 1e-8), and 2 and 4 process training runs with resume and SIGTERM. No GPU, no NCCL, no 1F1B, no measured speed.
- `model.expert_impl: grouped`: `torch._grouped_mm`, no padding. bf16/fp16 only, sizes multiple of 8, otherwise it quietly falls back to the loop. Matches the loop on CPU forward and backward. Speed on a GPU is unmeasured.
- `model.expert_fp8: true`: EMULATED FP8 (E4M3 rounding with per-matrix scaling, straight-through gradient) inside the expert matmuls, to study what rounding does to training. It is slower, not faster. Real FP8 needs FP8 matmul kernels on H100-class GPUs (for example TorchAO or Transformer Engine); none are wired in and none were tested.
- **Real FP8, four switches** (all in `fp8_linear.py` / `fp8_optim.py`; CPU-tested, GPU kernels and speed NOT tested; run `python fp8_check.py` once on an H100 pod, and `torchrun --nproc_per_node 2 fp8_check.py` to include the all-to-all):
  - `model.expert_fp8_real: true` and `model.attn_fp8_real: true`: the expert matmuls and the attention projections q/k/v/o (the only dense layers in this model) multiply in FP8 through `torch._scaled_mm` (forward E4M3, gradients E5M2). The router, embeddings, norms and output head stay in normal precision. Needs a GPU with compute capability 8.9 or higher (H100/H200/L40S; an A100 cannot) and the sizes involved (`d_model`, `expert_dim`, `n_heads*head_dim`, `n_kv_heads*head_dim`, and for MLA the latent sizes) multiples of 16; the training scripts refuse to start otherwise and nothing falls back silently.
  - `model.fp8_scaling: delayed` (`fp8_history: 16`): the scale comes from the largest value of the last N calls instead of the current tensor, so no max-reduction on every matmul. The cost: a sudden jump in magnitude is clipped once (tested: about a 100% error on that call, recovered after the history length). Histories are checkpointed. Refused together with `shard_dense`.
  - `model.fp8_a2a: true`: the expert-parallel all-to-all payloads travel as FP8 bytes (E4M3 forward, E5M2 backward, one scale per row): `d + 4` bytes per row against `2d` for bf16. Tested for correctness on gloo (about 2% payload error, gradients within 0.2% in a tiny model). Whether it saves time depends on the interconnect and is unmeasured; inside one NVLink node it may not help.
  - `optimizer: adamw_fp8` (EXPERIMENTAL; `train_moe_scratch.py` and `train_moe_pipeline.py`; not the SFT/DPO scripts): Adam's two moments stored as FP8 with a scale per block of 128 and stochastic rounding, 3.9x less optimizer state than float32 (about 2 bytes per parameter instead of 8). Tested against torch AdamW on a tiny model and for exact checkpoint round trips; NOT tested at scale, and 8-bit optimizer state can hurt convergence on some models: compare a short run against `adamw` first. Refused with `shard_dense`.
  - Not built: FP8 for the output head, embeddings, vision/audio towers or the router; FP8 weight storage (weights stay bf16/fp32, only the multiply is FP8); FP8 for the SFT/DPO optimizers; fused FP8 kernels beyond `_scaled_mm`.
- `clean_corpus.py`: cleaning, near-duplicate removal, personal-data scrubbing and test-set removal for the text that `fetch_corpus.py` downloads. See its docstring for limits (in-memory dedup tables, crude English check, regex-only personal data, no safety filter). The corpus itself, about a trillion licensed and cleaned tokens, does not exist.
- A bug fixed on the way: a rank that received no rows at all in an expert-parallel layer skipped its backward all-to-all while the other ranks ran theirs, which makes the group fail or hang (it showed up when pipeline stages saw very skewed routing; it could also hit `train_moe_scratch.py`). Covered by a test in `test_moe_model.py`.

## What the gates are and are not
They check that a run is healthy (finite, learning, balanced, fits in memory, checkpoints complete, resume smooth). They do not check model quality, and the thresholds (loss ratio per rung, 4x expert imbalance, 92% memory) are my starting choices, not established numbers. Measured MFU is reported (the planner assumes 35%); under 20% is flagged.

## Not covered, on purpose
- **Resuming on a different number of GPUs.** Not supported: a checkpoint holds one file per rank.
- **Ring attention and 1F1B pipeline scheduling.** Not built. The ladder's rungs use `train_moe_scratch.py` (experts spread over all GPUs, dense weights FSDP-sharded); whether that is fast enough at 512 GPUs is exactly what rungs 5 and 7 measure. Pipeline parallelism (`train_moe_pipeline.py`), the grouped expert matmul (`expert_impl: grouped`) and an FP8 emulation (`expert_fp8`) now exist, are CPU-tested only, and are NOT part of any rung yet. See the section below.
- **A trillion-token corpus.** `fetch_corpus.py` downloads, `clean_corpus.py` cleans, `prepare_tokens_sharded.py` and the sampler scale to many shards, but the licensed, cleaned text itself has not been collected.
- **GPU time.** Rungs 1+ need rented GPUs (RunPod, per the project rule). Stop pods when idle.
