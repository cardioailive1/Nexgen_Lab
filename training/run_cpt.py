#!/usr/bin/env python3
"""One command for the whole CPT stage: train -> merge -> vLLM evaluation -> (optional) report to the Lab.

    python run_cpt.py --config config_pro_cpt.yaml --data corpus.jsonl [--max-steps 5] [--skip-eval]
    python run_cpt.py --lab-config config.yaml     # the config.yaml the Lab console puts on the pod

--lab-config reads the file the Console generates (data.url, model.base_tier, model.training_stage), downloads the
dataset, picks the matching tier config and reports metrics back when REPORT_URL and REPORT_TOKEN are set.
"""
import argparse
import json
import os
import subprocess
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
VENV_PY = "/workspace/venv-vllm/bin/python"
TIER_CONFIG = {"pro": "config_pro_cpt.yaml", "flash": "config_flash_cpt.yaml", "ultra": "config_pro_cpt.yaml"}


def sh(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def report(status, metrics=None, checkpoint=None):
    url, token = os.environ.get("REPORT_URL"), os.environ.get("REPORT_TOKEN")
    if not (url and token):
        return
    body = json.dumps({"token": token, "status": status, "metrics": metrics, "checkpoint_uri": checkpoint}).encode()
    try:
        urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "application/json"}), timeout=30)
    except Exception as e:
        print("report failed:", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config"); ap.add_argument("--data"); ap.add_argument("--eval-data")
    ap.add_argument("--lab-config"); ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--skip-eval", action="store_true")
    a = ap.parse_args()

    cfg_path, data = a.config, a.data
    if a.lab_config:
        import yaml
        lab = yaml.safe_load(open(a.lab_config))
        data = os.path.join(HERE, "corpus.jsonl")
        urllib.request.urlretrieve(lab["data"]["url"], data)
        cfg_path = os.path.join(HERE, TIER_CONFIG.get(lab["model"].get("base_tier", "pro"), "config_pro_cpt.yaml"))
    if not (cfg_path and data):
        ap.error("need --config and --data, or --lab-config")

    import yaml
    cfg = yaml.safe_load(open(cfg_path))
    out = cfg.get("output_dir", "checkpoints/nexgen-cpt")
    merged = os.path.join("merged", os.path.basename(out))
    report("running")
    try:
        sh([sys.executable, os.path.join(HERE, "train_cpt.py"), "--config", cfg_path, "--data", data, "--max-steps", str(a.max_steps)]
           + (["--eval-data", a.eval_data] if a.eval_data else []))
        metrics = json.load(open(os.path.join(out, "cpt_metrics.json")))
        if not a.skip_eval:
            sh([sys.executable, os.path.join(HERE, "merge_adapter.py"), "--base", cfg["base_model"], "--adapter", out, "--out", merged])
            py = VENV_PY if os.path.exists(VENV_PY) else sys.executable
            ev_data = a.eval_data or data
            sh([py, os.path.join(HERE, "vllm_eval.py"), "--base", cfg["base_model"], "--model", merged, "--eval-data", ev_data, "--out", "eval_report.json"])
            ev = json.load(open("eval_report.json"))
            metrics.update({"vllm_summary": ev["summary"], "domain_ppl_improvement_pct": ev["domain_ppl_improvement_pct"],
                            "general_ppl_change_pct": ev["general_ppl_change_pct"]})
        report("completed", metrics, os.environ.get("CHECKPOINT_URI"))   # only a real remote URI: the Lab registers it as a model version
        print(json.dumps(metrics, indent=2))
    except Exception as e:
        report("failed", {"error": str(e)[:500]})
        raise


if __name__ == "__main__":
    main()
