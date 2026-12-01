#!/usr/bin/env python3
"""
NexGen Ultra - baseline / after-training eval for an Omni model served by vLLM (OpenAI-compatible API).

Run it on the BASE model first (before any fine-tune) and again on the tuned model, with the same
eval.jsonl, then compare the two reports. That shows where the base model is weak, which tells us
which domains and languages are worth collecting more data for.

Eval file = held-out lines in the Ultra export format (train.jsonl layout). Media paths are relative
to --root (the extracted dataset ZIP).

Metrics per modality and per language:
  - voice, transcript-only examples (audio -> "Transcribe this audio."): WER (CER for zh/ja/ko/th)
  - everything else: token F1 vs the reference answer, and length ratio (answer length / reference)
  - error and truncation counts

Usage:
  export NEXGEN_API_KEY=...        # the vLLM --api-key (never paste it into chat)
  python eval_omni_baseline.py --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
      --data eval.jsonl --root . --out report_base.json
"""
import argparse, base64, collections, io, json, mimetypes, os, re, sys, time
import urllib.request

CJK_LANGS = {"zh", "ja", "ko", "th"}


def tokens(s, lang):
    s = re.sub(r"[^\w\s]", " ", s.lower())
    return list(s.replace(" ", "")) if lang in CJK_LANGS else s.split()


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def error_rate(ref, hyp, lang):
    r, h = tokens(ref, lang), tokens(hyp, lang)
    return edit_distance(r, h) / max(1, len(r))


def f1(ref, hyp, lang):
    r, h = collections.Counter(tokens(ref, lang)), collections.Counter(tokens(hyp, lang))
    common = sum((r & h).values())
    if not common:
        return 0.0
    p, rc = common / sum(h.values()), common / sum(r.values())
    return 2 * p * rc / (p + rc)


def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def to_openai(msgs, root):
    out = []
    for m in msgs:
        c = m["content"]
        if not isinstance(c, list):
            out.append({"role": m["role"], "content": c})
            continue
        parts = []
        for b in c:
            if b["type"] == "text":
                parts.append({"type": "text", "text": b["text"]})
            elif b["type"] == "image":
                p = os.path.join(root, b["image"])
                mt = mimetypes.guess_type(p)[0] or "image/jpeg"
                parts.append({"type": "image_url", "image_url": {"url": f"data:{mt};base64,{b64(p)}"}})
            elif b["type"] == "audio":
                parts.append({"type": "input_audio", "input_audio": {"data": b64(os.path.join(root, b["audio"])), "format": "wav"}})
        out.append({"role": m["role"], "content": parts})
    return out


def call(base_url, key, model, messages, max_tokens, timeout):
    body = json.dumps({"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    ch = d["choices"][0]
    return ch["message"]["content"] or "", ch.get("finish_reason")


def modality(ex):
    kinds = {b["type"] for m in ex["messages"] if isinstance(m["content"], list) for b in m["content"]}
    return "voice" if "audio" in kinds else "vision" if "image" in kinds else "text"


def is_asr(ex):
    u = ex["messages"][0]["content"]
    return isinstance(u, list) and any(b["type"] == "audio" for b in u) and any(b.get("text", "").startswith("Transcribe") for b in u)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="eval.jsonl")
    ap.add_argument("--root", default=".")
    ap.add_argument("--max-examples", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out", default="report.json")
    a = ap.parse_args()
    key = os.environ.get("NEXGEN_API_KEY", "")
    if not key:
        sys.exit("Set NEXGEN_API_KEY in this shell (the vLLM --api-key).")

    exs = [json.loads(l) for l in open(a.data) if l.strip()]
    if a.max_examples:
        exs = exs[:a.max_examples]
    rows = []
    for i, ex in enumerate(exs, 1):
        mod, lang, ref = modality(ex), ex.get("language", "en"), ex["messages"][-1]["content"]
        msgs = ([{"role": "system", "content": ex["system"]}] if ex.get("system") else []) + to_openai(ex["messages"][:-1], a.root)
        row = {"modality": mod, "language": lang, "asr": mod == "voice" and is_asr(ex), "domain": (ex.get("system") or "")[-40:]}
        try:
            t0 = time.time()
            hyp, fin = call(a.base_url, key, a.model, msgs, a.max_tokens, a.timeout)
            row.update(ok=True, seconds=round(time.time() - t0, 2), truncated=fin == "length",
                       length_ratio=round(len(hyp) / max(1, len(ref)), 3))
            row["error_rate" if row["asr"] else "f1"] = round(error_rate(ref, hyp, lang) if row["asr"] else f1(ref, hyp, lang), 4)
        except Exception as e:
            row.update(ok=False, error=str(e)[:200])
        rows.append(row)
        print(f"[{i}/{len(exs)}] {mod}/{lang} " + ("ok" if row["ok"] else "ERROR " + row["error"]), flush=True)

    def summarize(sub):
        ok = [r for r in sub if r["ok"]]
        m = lambda k: round(sum(r[k] for r in ok if k in r) / max(1, sum(1 for r in ok if k in r)), 4) if any(k in r for r in ok) else None
        return {"n": len(sub), "errors": len(sub) - len(ok), "truncated": sum(r.get("truncated", False) for r in ok),
                "f1": m("f1"), "asr_error_rate": m("error_rate"), "length_ratio": m("length_ratio")}
    report = {"model": a.model, "data": a.data, "overall": summarize(rows),
              "by_modality": {k: summarize([r for r in rows if r["modality"] == k]) for k in sorted({r["modality"] for r in rows})},
              "by_language": {k: summarize([r for r in rows if r["language"] == k]) for k in sorted({r["language"] for r in rows})}}
    json.dump({"summary": report, "rows": rows}, open(a.out, "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
