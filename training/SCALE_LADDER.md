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

## What the gates are and are not
They check that a run is healthy (finite, learning, balanced, fits in memory, checkpoints complete, resume smooth). They do not check model quality, and the thresholds (loss ratio per rung, 4x expert imbalance, 92% memory) are my starting choices, not established numbers. Measured MFU is reported (the planner assumes 35%); under 20% is flagged.

## Not covered, on purpose
- **Resuming on a different number of GPUs.** Not supported: a checkpoint holds one file per rank.
- **Pipeline parallelism, FP8, fused expert kernels, ring attention.** Not built. At 512 GPUs the dense weights are FSDP-sharded and experts are one group per GPU; whether that is fast enough is exactly what rungs 5 and 7 measure.
- **A trillion-token corpus.** `prepare_tokens_sharded.py` and the sampler scale to many shards, but the licensed, cleaned text itself does not exist yet.
- **GPU time.** Rungs 1+ need rented GPUs (RunPod, per the project rule). Stop pods when idle.
