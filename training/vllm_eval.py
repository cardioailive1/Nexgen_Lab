#!/usr/bin/env python3
"""
NexGen — vLLM evaluation for continued pre-training
===================================================
Runs the BASE model and the CPT model through vLLM and compares them:
  1. Held-out perplexity on the domain text (should go DOWN after CPT).
  2. General-text perplexity on a small built-in sample (should stay roughly FLAT; a big rise means
     catastrophic forgetting: lower the learning rate or mix general text into the corpus).
  3. A few sample completions for eyeballing.

vLLM runs in its own process per model (it holds the GPU), so this script launches itself once per model.

    python vllm_eval.py --base Qwen/Qwen3.8-27B --model merged/nexgen-pro-cpt --eval-data eval.jsonl --out eval_report.json
Requires: pip install vllm   (use a separate venv: see setup_cpt.sh)
"""
import argparse
import json
import math
import os
import subprocess
import sys

GENERAL_SAMPLE = [
    "The city council met on Tuesday evening to discuss the proposed changes to the public transport schedule, "
    "which would add two new bus routes and extend service hours on weekends.",
    "To make a basic tomato sauce, heat olive oil in a pan, add chopped garlic and cook briefly before adding "
    "crushed tomatoes, salt and basil. Simmer for twenty minutes, stirring occasionally.",
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
    "Photosynthesis is the process by which green plants convert light energy into chemical energy, storing it "
    "as glucose while releasing oxygen as a by-product.",
]
PROMPTS = ["Explain, in three sentences, the most important idea in this field for a newcomer.",
           "List the key terms a student should know first."]


def doc_texts(path, limit=200):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from train_cpt import read_documents
    return read_documents(path, limit)


def worker(a):
    """Runs inside a fresh process: load ONE model in vLLM, score text, print JSON."""
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model_path, dtype="bfloat16", max_model_len=a.max_len, gpu_memory_utilization=a.gpu_util,
              trust_remote_code=True, enforce_eager=False)
    tok = llm.get_tokenizer()

    def ppl(texts):
        ids = [tok(t, add_special_tokens=False)["input_ids"][: a.max_len - 1] for t in texts]
        ids = [[tok.bos_token_id] + x if tok.bos_token_id is not None else x for x in ids]
        ids = [x for x in ids if len(x) > 8]
        outs = llm.generate([{"prompt_token_ids": x} for x in ids],
                            SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0))
        total, n = 0.0, 0
        for x, o in zip(ids, outs):
            for tid, lp in zip(x[1:], (o.prompt_logprobs or [])[1:]):
                if lp and tid in lp:
                    total += lp[tid].logprob
                    n += 1
        return {"perplexity": round(math.exp(-total / n), 3), "tokens": n} if n else {"perplexity": None, "tokens": 0}

    res = {"domain": ppl(doc_texts(a.eval_data)), "general": ppl(GENERAL_SAMPLE)}
    gens = llm.generate(PROMPTS, SamplingParams(max_tokens=160, temperature=0.2))
    res["samples"] = [{"prompt": p, "reply": g.outputs[0].text.strip()} for p, g in zip(PROMPTS, gens)]
    print("@@RESULT@@" + json.dumps(res))


def run_model(a, path):
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--model-path", path, "--eval-data", a.eval_data,
           "--max-len", str(a.max_len), "--gpu-util", str(a.gpu_util)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("@@RESULT@@"):
            return json.loads(line[len("@@RESULT@@"):])
    raise SystemExit(f"vLLM run failed for {path}:\n{p.stderr[-2000:]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base"); ap.add_argument("--model"); ap.add_argument("--eval-data")
    ap.add_argument("--out", default="eval_report.json")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--worker", action="store_true"); ap.add_argument("--model-path")
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    base, cpt = run_model(a, a.base), run_model(a, a.model)
    d_b, d_c = base["domain"]["perplexity"], cpt["domain"]["perplexity"]
    g_b, g_c = base["general"]["perplexity"], cpt["general"]["perplexity"]
    verdict = []
    if d_b and d_c:
        verdict.append(f"domain perplexity {d_b} -> {d_c} ({'better' if d_c < d_b else 'WORSE'})")
    if g_b and g_c:
        rise = (g_c - g_b) / g_b * 100
        verdict.append(f"general perplexity {g_b} -> {g_c} ({rise:+.1f}%{', forgetting risk' if rise > 15 else ''})")
    report = {"stage": "cpt_eval", "base": base, "cpt": cpt, "summary": "; ".join(verdict),
              "domain_ppl_improvement_pct": round((d_b - d_c) / d_b * 100, 2) if d_b and d_c else None,
              "general_ppl_change_pct": round((g_c - g_b) / g_b * 100, 2) if g_b and g_c else None}
    with open(a.out, "w") as f:
        json.dump(report, f, indent=2)
    print(report["summary"])


if __name__ == "__main__":
    main()
