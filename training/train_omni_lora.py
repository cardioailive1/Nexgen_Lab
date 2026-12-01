#!/usr/bin/env python3
"""
NexGen Ultra - Qwen3-Omni LoRA fine-tuning (text + image + audio in, text out)
==============================================================================
Trains the THINKER of Qwen3-Omni-30B-A3B on the dataset the Lab's Ultra training
jobs export (train.jsonl + images/ + audio/). Each line:

  {"system": "...", "language": "en", "messages": [
     {"role": "user", "content": [{"type": "audio", "audio": "audio/<id>.wav"}]},
     {"role": "assistant", "content": "..."}]}

content may be a plain string (text), or a list with image / audio / text blocks.

Not trained: the talker (speech output), the audio encoder and the vision encoder.
A custom voice is a separate step after this fine-tune.

NOT YET RUN against the real model. The Omni class and processor names below follow the
Hugging Face model card; use --preview (no GPU) and --max-steps 5 first, and check the
printed trainable-parameter count (LoRA should touch only thinker attention layers).

Requires: torch, transformers (Omni support, install from source per the model card),
peft, accelerate, datasets, soundfile, pillow, pyyaml
"""
import argparse
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import yaml
from PIL import Image


@dataclass
class OmniTrainConfig:
    base_model: str = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    train_file: str = "train.jsonl"
    eval_file: str = "eval.jsonl"
    audio_root: str = "."
    output_dir: str = "checkpoints/nexgen-ultra-v1"
    max_seq_len: int = 4096
    use_4bit: bool = False
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_target_regex: str = r"model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    assistant_only_loss: bool = True
    chat_template_kwargs: Dict[str, Any] = field(default_factory=dict)
    learning_rate: float = 1e-4
    num_train_epochs: int = 2
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    warmup_ratio: float = 0.03
    logging_steps: int = 5
    eval_steps: int = 50
    save_steps: int = 50
    save_total_limit: int = 2
    seed: int = 42
    report_to: str = "none"


def load_config(path: Optional[str]) -> OmniTrainConfig:
    cfg = OmniTrainConfig()
    if path and os.path.exists(path):
        with open(path) as f:
            for k, v in (yaml.safe_load(f) or {}).items():
                if not hasattr(cfg, k):
                    raise ValueError(f"Unknown config key: {k}")
                setattr(cfg, k, v)
    return cfg


def load_media(example: dict, root: str):
    """Returns (images, audios) for one example, in message order.
    Audio is read as 16 kHz mono float32 (the Lab already stores clips that way)."""
    import soundfile as sf
    images, audios = [], []
    for msg in example["messages"]:
        content = msg["content"]
        if not isinstance(content, list):
            continue
        for block in content:
            kind = block.get("type")
            if kind not in ("image", "audio"):
                continue
            p = os.path.join(root, block[kind])
            if not os.path.exists(p):
                raise FileNotFoundError(f"Referenced {kind} file not found: {p}. Extract the dataset ZIP and set audio_root.")
            if kind == "image":
                images.append(Image.open(p).convert("RGB"))
            else:
                data, sr = sf.read(p, dtype="float32", always_2d=False)
                if data.ndim > 1:
                    data = data.mean(axis=1)
                if sr != 16000:
                    raise ValueError(f"{p} is {sr} Hz; expected 16000 (re-export from the Lab).")
                audios.append(data)
    return images, audios


def find_last(seq, sub):
    n = len(sub)
    if n == 0:
        return -1
    for i in range(len(seq) - n, -1, -1):
        if seq[i:i + n] == sub:
            return i + n
    return -1


def mask_to_assistant(ids, header, pad_id):
    start = find_last(ids, header)
    if start < 0:
        return None
    return [t if (i >= start and t != pad_id) else -100 for i, t in enumerate(ids)]


class OmniCollator:
    """Renders each example with the chat template, loads its media, and runs the processor once per
    batch so text tokens line up with audio/image tokens. Loss is on the assistant reply only."""

    def __init__(self, processor, cfg: OmniTrainConfig):
        self.p = processor
        self.root = cfg.audio_root
        self.kw = dict(cfg.chat_template_kwargs or {})
        self.assistant_only = cfg.assistant_only_loss
        self.max_len = cfg.max_seq_len
        self.warned = False

    def _render(self, messages, gen=False):
        return self.p.apply_chat_template(messages, tokenize=False, add_generation_prompt=gen, **self.kw)

    def _header_ids(self, messages):
        base = self._render(messages[:-1])
        with_gen = self._render(messages[:-1], gen=True)
        suffix = with_gen[len(base):] if with_gen.startswith(base) else ""
        return self.p.tokenizer(suffix, add_special_tokens=False)["input_ids"] if suffix else []

    def __call__(self, examples: List[dict]):
        texts, headers, images, audios = [], [], [], []
        for ex in examples:
            msgs = ([{"role": "system", "content": ex["system"]}] if ex.get("system") else []) + ex["messages"]
            texts.append(self._render(msgs))
            headers.append(self._header_ids(msgs))
            im, au = load_media(ex, self.root)
            images += im
            audios += au
        batch = self.p(text=texts, images=images or None, audio=audios or None,
                       return_tensors="pt", padding=True)   # no truncation: cutting would break media placeholders
        if batch["input_ids"].shape[1] > self.max_len and not self.warned:
            print(f"WARNING: batch length {batch['input_ids'].shape[1]} > max_seq_len {self.max_len}")
            self.warned = True
        pad = self.p.tokenizer.pad_token_id
        labels = []
        for ids, header in zip(batch["input_ids"].tolist(), headers):
            row = mask_to_assistant(ids, header, pad) if self.assistant_only else None
            if row is None:
                if self.assistant_only and not self.warned:
                    print("WARNING: assistant header not found; training on all tokens for this batch")
                    self.warned = True
                row = [-100 if t == pad else t for t in ids]
            labels.append(row)
        batch["labels"] = torch.tensor(labels)
        return batch


def build_thinker(cfg: OmniTrainConfig):
    import transformers
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    kwargs = dict(device_map="auto", torch_dtype=torch.bfloat16)
    if cfg.use_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    cls = getattr(transformers, "Qwen3OmniMoeForConditionalGeneration", None)
    if cls is None:
        raise RuntimeError("This transformers build has no Qwen3OmniMoeForConditionalGeneration. "
                           "Install transformers from source as the model card says.")
    full = cls.from_pretrained(cfg.base_model, **kwargs)
    if hasattr(full, "disable_talker"):
        full.disable_talker()          # frees ~10 GB; speech output is not trained here
    thinker = full.thinker
    if cfg.use_4bit:
        thinker = prepare_model_for_kbit_training(thinker)
    lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules=cfg.lora_target_regex, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(thinker, lcfg)
    model.print_trainable_parameters()
    return model


def preview(cfg, processor, n=3):
    from datasets import load_dataset
    ds = load_dataset("json", data_files=cfg.train_file)["train"]
    col = OmniCollator(processor, cfg)
    total = trained = 0
    for i in range(min(n, len(ds))):
        b = col([ds[i]])
        ids, lab = b["input_ids"][0].tolist(), b["labels"][0].tolist()
        total += len(ids)
        trained += sum(1 for x in lab if x != -100)
        print(f"--- example {i} ({ds[i].get('language')}) ---")
        print(processor.tokenizer.decode(ids)[:500])
        print(">>> TRAINED ON:")
        print(processor.tokenizer.decode([x for x in lab if x != -100])[:500])
    print(f"previewed {min(n, len(ds))} of {len(ds)}; trained tokens {trained}/{total}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--data")
    ap.add_argument("--eval-data")
    ap.add_argument("--audio-root")
    ap.add_argument("--output-dir")
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke test: stop after N optimizer steps")
    ap.add_argument("--preview", action="store_true", help="show rendered examples and the loss mask, then exit")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for src, dst in ((a.data, "train_file"), (a.eval_data, "eval_file"), (a.audio_root, "audio_root"), (a.output_dir, "output_dir")):
        if src:
            setattr(cfg, dst, src)
    torch.manual_seed(cfg.seed)

    from transformers import AutoProcessor, Trainer, TrainingArguments
    from datasets import load_dataset
    processor = AutoProcessor.from_pretrained(cfg.base_model)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    if a.preview:
        preview(cfg, processor)
        return

    model = build_thinker(cfg)
    train_ds = load_dataset("json", data_files=cfg.train_file)["train"]
    eval_ds = load_dataset("json", data_files=cfg.eval_file)["train"] if os.path.exists(cfg.eval_file) else None
    print(f"Loaded {len(train_ds)} training examples" + (f", {len(eval_ds)} eval" if eval_ds else ""))

    args = TrainingArguments(
        output_dir=cfg.output_dir, per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps, num_train_epochs=cfg.num_train_epochs,
        learning_rate=cfg.learning_rate, warmup_ratio=cfg.warmup_ratio, logging_steps=cfg.logging_steps,
        eval_strategy="steps" if eval_ds is not None else "no", eval_steps=cfg.eval_steps if eval_ds is not None else None,
        save_steps=cfg.save_steps, save_total_limit=cfg.save_total_limit, bf16=torch.cuda.is_available(),
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        max_steps=a.max_steps, report_to=cfg.report_to, seed=cfg.seed, remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds, data_collator=OmniCollator(processor, cfg))
    trainer.train()
    model.save_pretrained(cfg.output_dir + "/final")
    processor.save_pretrained(cfg.output_dir + "/final")
    if eval_ds is not None:
        print("Final eval:", trainer.evaluate())
    print("Saved thinker LoRA adapter to", cfg.output_dir + "/final")


if __name__ == "__main__":
    main()
