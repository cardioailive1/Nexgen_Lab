# NexGen Ultra: Qwen3-Omni-30B-A3B (text + vision + voice)

Status: scripts written and unit-tested with stub models. **Not yet run on the real model.**

## Order of work
1. Collect and approve data in the Lab (Ultra Data tab). Quality checks run automatically.
2. Create an Ultra training job in the Lab; it snapshots approved items (train.jsonl, images/, audio/, manifest.json).
3. Rent one 141 GB GPU (H200) or 2x80 GB. A single 80 GB GPU cannot hold the model in BF16.
4. Serve the BASE model with vLLM (thinker only) and run `eval_omni_baseline.py` to get a baseline report.
5. `python train_omni_lora.py --config config_ultra_omni.yaml --preview` (no GPU), then `--max-steps 5`, then a full run.
6. Serve the tuned model and run the same eval with `--out report_tuned.json`. Compare per modality and language.
7. Custom voice is a separate step: collect spoken replies in Ultra Data, export the speech-output set, and fine-tune an open TTS model with `prepare_speech_output.py` (one speaker; Qwen3-TTS recipe). Not run on a GPU yet. Fine-tuning the Omni talker itself is not supported.

## Things to verify on the first GPU run
- `Qwen3OmniMoeForConditionalGeneration` loads and `model.thinker` exists (transformers from source).
- Trainable parameter count is small and only thinker attention layers are LoRA-wrapped.
- `--preview` shows the assistant reply as the only trained text, for audio, image and text examples.
- Loss goes down on a 5-step smoke run without out-of-memory.
