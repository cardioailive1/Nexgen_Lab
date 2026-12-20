#!/usr/bin/env python3
"""Merge a LoRA adapter into its base model and save a plain HF checkpoint that vLLM can serve directly.

    python merge_adapter.py --base Qwen/Qwen3.8-27B --adapter checkpoints/nexgen-pro-cpt --out merged/nexgen-pro-cpt

Loads the base in bf16 (not 4-bit): merging into quantised weights is lossy. Needs ~2 bytes/param of CPU or GPU RAM.
"""
import argparse
import torch
import transformers
from peft import PeftModel
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--adapter", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

model = None
for cls in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
    try:
        model = getattr(transformers, cls).from_pretrained(a.base, torch_dtype=torch.bfloat16, device_map="auto")
        break
    except Exception as e:
        print(f"{cls}: {e.__class__.__name__}, trying next")
if model is None:
    raise SystemExit("could not load base model")
model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
model.save_pretrained(a.out, safe_serialization=True)
AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
print("merged model saved to", a.out)
