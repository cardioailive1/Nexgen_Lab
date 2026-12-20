# Training a larger open MoE across many GPUs

Status: **written, never run on real GPUs.** The code path is covered by a CPU-only test
(`python test_distributed_config.py`); nothing here has loaded a real model. Expect to fix details on the first run.

## What this is, and is not
- It is LoRA fine-tuning of an **existing open model** that is too big for one machine (for example a ~235B-class MoE), with the weights sharded over many GPUs using FSDP.
- It is **not** pretraining and it does not make a 1.8T model. See Behavior Lab > Scale planner for why.

## Size the job first
Behavior Lab > Scale planner > "Large open MoE", job = LoRA. The tool shows weights, memory, minimum GPUs and a rough cost. Weights in bf16 are 2 bytes per parameter, so a 235B model needs about 470 GB for weights alone; spread over 16 x 80 GB GPUs that is ~30 GB per GPU before activations.

## Steps
1. Rent a RunPod **Instant Cluster** (several 8-GPU nodes in one network). Self-serve clusters are advertised up to about 64 GPUs; check the current limit on RunPod. Start with the smallest cluster that holds the weights.
2. On every node: clone the repo, `pip install -r requirements.txt accelerate`, and set `HF_TOKEN` if the model is gated.
3. Fill in `config_xl.yaml`: `base_model` (exact repo id) and `fsdp_layer_cls` (run `python inspect_modules.py` to find the decoder block class). The trainer refuses to start while either still says REPLACE.
4. Preview the data without a GPU: `python train_lora.py --config config_xl.yaml --preview` (needs only the tokenizer).
5. Smoke run, same command on every node: `bash launch_cluster.sh config_xl.yaml --max-steps 5`. Watch `nvidia-smi` on each node. The launcher reads `NUM_NODES`/`NODE_RANK`/`MASTER_ADDR` (or RunPod's `PRIMARY_*` equivalents); check the names your cluster exports.
6. If memory is tight: lower `max_seq_len`, keep `per_device_train_batch_size: 1`, add GPUs.
7. Full run, then merge the adapter (`merge_adapter.py`) and serve with vLLM on a multi-GPU pod (tensor parallel).

## Known risks to check on the first run
- Loading: only rank 0 should read the checkpoint (`cpu_ram_efficient_loading`). If every node runs out of CPU RAM, that setting did not take effect.
- LoRA on a MoE: the starting regex trains attention only. Expert MLPs are separate modules and multiply the adapter size.
- Saving: checkpoints are sharded (`SHARDED_STATE_DICT`); merging may need a consolidation step before `merge_adapter.py`.
- Cost: a cluster bills per GPU-hour while idle, including while the model downloads. Stop it when done.
