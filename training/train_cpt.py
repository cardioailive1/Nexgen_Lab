#!/usr/bin/env python3
"""
NexGen — Continued Pre-Training (CPT)
=====================================
Continues next-token training of an open-weight base model on RAW domain text
(papers, guidelines, manuals, documentation...) so it absorbs vocabulary and
knowledge BEFORE instruction fine-tuning. This is NOT pre-training from
scratch: that needs trillions of tokens and a GPU cluster. CPT on a few
hundred million tokens, with LoRA, fits one 80 GB GPU.

Pipeline:  train_cpt.py  ->  merge_adapter.py  ->  vllm_eval.py  ->  (train_lora.py on the merged model)

Data (any of): .jsonl with a "text" field (or "content"/"body"), .jsonl of chat
records with "messages", .csv, or plain .txt (blank-line separated documents).
Documents are tokenised, joined with EOS and packed into fixed-length blocks:
no padding, every token is trained on, loss on all tokens.

Usage:
    python train_cpt.py --config config_pro_cpt.yaml --data corpus.jsonl --preview
    python train_cpt.py --config config_pro_cpt.yaml --data corpus.jsonl --max-steps 5   # smoke test
    python train_cpt.py --config config_pro_cpt.yaml --data corpus.jsonl

Writes: <output_dir>/ (LoRA adapter + tokenizer) and <output_dir>/cpt_metrics.json
"""
import argparse
import json
import math
import os
from dataclasses import dataclass, field
from typing import List, Optional

import yaml


@dataclass
class CPTConfig:
    base_model: str = "Qwen/Qwen3.8-27B"
    train_file: str = "corpus.jsonl"
    eval_file: Optional[str] = None
    eval_fraction: float = 0.02        # used only when eval_file is not given
    output_dir: str = "checkpoints/nexgen-pro-cpt"

    block_size: int = 4096
    max_documents: Optional[int] = None  # cap, handy for smoke tests

    use_4bit: bool = True
    lora_r: int = 128                  # CPT needs more capacity than instruction tuning
    lora_alpha: int = 256
    lora_dropout: float = 0.0
    lora_target_regex: Optional[str] = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    train_embeddings: bool = False     # also train embed_tokens + lm_head (needs a lot more memory)

    learning_rate: float = 5e-5        # lower than SFT: we are adding knowledge, not changing behaviour
    lr_scheduler_type: str = "cosine"
    num_train_epochs: float = 1
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 32
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 100
    save_total_limit: int = 2
    seed: int = 42
    report_to: str = "none"


def load_config(path):
    cfg = CPTConfig()
    if path and os.path.exists(path):
        with open(path) as f:
            for k, v in (yaml.safe_load(f) or {}).items():
                if not hasattr(cfg, k):
                    raise ValueError(f"Unknown config key: {k}")
                setattr(cfg, k, v)
    return cfg


def record_to_text(rec) -> str:
    """One training document from one record (dict or str)."""
    if isinstance(rec, str):
        return rec.strip()
    for k in ("text", "content", "body", "document"):
        if isinstance(rec.get(k), str) and rec[k].strip():
            return rec[k].strip()
    if isinstance(rec.get("messages"), list):
        return "\n\n".join(str(m.get("content", "")) for m in rec["messages"] if m.get("content")).strip()
    parts = [v.strip() for v in rec.values() if isinstance(v, str) and v.strip()]
    return "\n\n".join(parts)


def read_documents(path: str, limit: Optional[int] = None) -> List[str]:
    docs: List[str] = []
    low = path.lower()
    if low.endswith((".txt", ".md")):
        with open(path, encoding="utf-8", errors="ignore") as f:
            docs = [d.strip() for d in f.read().split("\n\n\n") if d.strip()] or [open(path, encoding="utf-8", errors="ignore").read()]
    elif low.endswith(".csv"):
        import csv
        with open(path, newline="", encoding="utf-8", errors="ignore") as f:
            docs = [record_to_text(r) for r in csv.DictReader(f)]
    else:
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    docs.append(record_to_text(json.loads(line)))
                except json.JSONDecodeError:
                    docs.append(line)
    docs = [d for d in docs if len(d) > 20]
    return docs[:limit] if limit else docs


def pack(docs: List[str], tokenizer, block_size: int) -> List[List[int]]:
    """Tokenise, join with EOS, cut into block_size chunks (the tail shorter than a block is dropped)."""
    eos = tokenizer.eos_token_id
    buf: List[int] = []
    blocks: List[List[int]] = []
    for i in range(0, len(docs), 256):
        for ids in tokenizer(docs[i:i + 256], add_special_tokens=False)["input_ids"]:
            buf.extend(ids + ([eos] if eos is not None else []))
            while len(buf) >= block_size:
                blocks.append(buf[:block_size])
                buf = buf[block_size:]
    return blocks


class BlockDataset:
    def __init__(self, blocks):
        self.blocks = blocks

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, i):
        import torch
        ids = torch.tensor(self.blocks[i], dtype=torch.long)
        return {"input_ids": ids, "labels": ids.clone(), "attention_mask": torch.ones_like(ids)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=None, help="training corpus (overrides train_file)")
    ap.add_argument("--eval-data", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--max-steps", type=int, default=-1, help="stop after N steps (smoke test)")
    ap.add_argument("--preview", action="store_true", help="show corpus statistics and exit (no GPU needed)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.data: cfg.train_file = args.data
    if args.eval_data: cfg.eval_file = args.eval_data
    if args.output_dir: cfg.output_dir = args.output_dir

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)

    docs = read_documents(cfg.train_file, cfg.max_documents)
    if not docs:
        raise SystemExit(f"No usable documents in {cfg.train_file}")
    if cfg.eval_file:
        eval_docs = read_documents(cfg.eval_file)
    else:
        n_eval = max(1, int(len(docs) * cfg.eval_fraction)) if len(docs) > 50 else 0
        eval_docs, docs = docs[:n_eval], docs[n_eval:]
    train_blocks = pack(docs, tokenizer, cfg.block_size)
    eval_blocks = pack(eval_docs, tokenizer, cfg.block_size) if eval_docs else []
    total_tokens = len(train_blocks) * cfg.block_size
    print(f"documents: {len(docs)} train / {len(eval_docs)} eval | blocks: {len(train_blocks)} train / {len(eval_blocks)} eval "
          f"| train tokens: {total_tokens:,}")
    if not train_blocks:
        raise SystemExit(f"Corpus is smaller than one block ({cfg.block_size} tokens). Add more text or lower block_size.")
    if total_tokens < 5_000_000:
        print("WARNING: under 5M tokens. CPT on a corpus this small mostly memorises it; consider SFT instead.")
    if args.preview:
        print("--- first block (decoded, 600 chars) ---")
        print(tokenizer.decode(train_blocks[0])[:600])
        return

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments

    kwargs = dict(torch_dtype=torch.bfloat16, device_map="auto")
    if cfg.use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = None
    for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        try:
            import transformers
            model = getattr(transformers, cls_name).from_pretrained(cfg.base_model, **kwargs)
            break
        except Exception as e:  # vision-language bases may not map to the text-only class
            print(f"{cls_name} could not load the base model ({e.__class__.__name__}); trying next")
    if model is None:
        raise SystemExit("Could not load the base model")
    if cfg.use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False

    lora = LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, bias="none", task_type="CAUSAL_LM",
        target_modules=cfg.lora_target_regex or cfg.lora_target_modules,
        modules_to_save=["embed_tokens", "lm_head"] if cfg.train_embeddings else None,
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=cfg.output_dir, bf16=True, seed=cfg.seed, report_to=cfg.report_to,
        per_device_train_batch_size=cfg.per_device_train_batch_size, gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate, lr_scheduler_type=cfg.lr_scheduler_type, warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay, num_train_epochs=cfg.num_train_epochs, max_steps=args.max_steps,
        logging_steps=cfg.logging_steps, save_steps=cfg.save_steps, save_total_limit=cfg.save_total_limit,
        eval_strategy="steps" if eval_blocks else "no", eval_steps=cfg.eval_steps if eval_blocks else None,
        optim="paged_adamw_8bit" if cfg.use_4bit else "adamw_torch", gradient_checkpointing=True,
        remove_unused_columns=False, dataloader_num_workers=2,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=BlockDataset(train_blocks),
                      eval_dataset=BlockDataset(eval_blocks) if eval_blocks else None)
    result = trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    metrics = {"stage": "cpt", "base_model": cfg.base_model, "train_tokens": total_tokens, "blocks": len(train_blocks),
               "train_loss": round(result.training_loss, 4), "block_size": cfg.block_size, "lora_r": cfg.lora_r}
    if eval_blocks:
        ev = trainer.evaluate()
        metrics["eval_loss"] = round(ev["eval_loss"], 4)
        metrics["eval_perplexity"] = round(math.exp(min(ev["eval_loss"], 20)), 3)
    os.makedirs(cfg.output_dir, exist_ok=True)
    with open(os.path.join(cfg.output_dir, "cpt_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("CPT done:", json.dumps(metrics))


if __name__ == "__main__":
    main()
