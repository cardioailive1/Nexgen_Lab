#!/usr/bin/env python3
"""Create a NexGen endpoint (Pro or Flash) on Hugging Face Inference Endpoints, in YOUR Hugging Face account.

The same container image serves every tier; only the model repo, served name and GPU differ, so
--tier picks sensible defaults:
    --tier pro    nexgen2/nexgen-pro-v1-merged    served as nexgen-pro-v1    1x A100 80 GB
    --tier flash  nexgen2/nexgen-flash-v1-merged  served as nexgen-flash-v1  1x L40S 48 GB

    pip install -U huggingface_hub
    export HF_TOKEN=hf_...            # fine-grained token: manage Inference Endpoints + read the model repo
    python deploy_endpoint.py --name nexgen-pro --dry-run     # shows exactly what it would create
    python deploy_endpoint.py --name nexgen-pro

Two ways to protect the endpoint:
  --access authenticated (default)  Hugging Face checks the caller's HF token before a request reaches the container.
                                    Callers send `Authorization: Bearer <HF token>`. No NexGen key is set.
  --access public                   Anyone with the URL can reach it, so the container demands its own NexGen API key
                                    (generated here and printed once, or pass --api-key). Callers send `Bearer <that key>`.
"""
import argparse
import json
import os
import secrets
import sys

DEFAULT_IMAGE = "ghcr.io/cardioailive1/nexgen-pro:latest"

# Per-tier defaults. Any of these can still be overridden with the matching flag.
TIERS = {
    "pro":   {"repository": "nexgen2/nexgen-pro-v1-merged",   "served_name": "nexgen-pro-v1",   "instance_type": "nvidia-a100", "instance_size": "x1", "max_model_len": 16384, "lab_var": "NEXGEN_PRO_INFERENCE_URL"},
    "flash": {"repository": "nexgen2/nexgen-flash-v1-merged", "served_name": "nexgen-flash-v1", "instance_type": "nvidia-l40s", "instance_size": "x1", "max_model_len": 16384, "lab_var": "NEXGEN_FLASH_INFERENCE_URL"},
}


def build_request(a):
    env = {"MODEL_NAME": a.served_name, "MAX_MODEL_LEN": str(a.max_model_len)}
    if a.quantization:
        env["QUANTIZATION"] = a.quantization
    secrets_ = {}
    api_key = None
    if a.access == "public":
        api_key = a.api_key or secrets.token_urlsafe(32)
        secrets_["NEXGEN_API_KEY"] = api_key
    kwargs = dict(
        name=a.name, repository=a.repository, framework="custom", task="custom", accelerator="gpu",
        instance_type=a.instance_type, instance_size=a.instance_size, region=a.region,
        type=a.access, min_replica=a.min_replicas, max_replica=a.max_replicas,
        custom_image={"url": a.image, "port": 8000, "healthRoute": "/health"},
        env=env, secrets=secrets_ or None, tags=["nexgen", "nexgen-" + a.tier],
    )
    if a.namespace:
        kwargs["namespace"] = a.namespace
    if a.scale_to_zero_minutes:
        kwargs["min_replica"] = 0
        kwargs["scale_to_zero_timeout"] = a.scale_to_zero_minutes
    if a.registry_user:
        pw = os.environ.get("REGISTRY_PASSWORD")
        if not pw:
            sys.exit("Set REGISTRY_PASSWORD in the environment for --registry-user.")
        kwargs.update(container_registry_username=a.registry_user, container_registry_password=pw)
    return kwargs, api_key


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="Endpoint name (lowercase letters, numbers, dashes)")
    p.add_argument("--tier", choices=sorted(TIERS), default="pro", help="Which NexGen tier this endpoint serves (default: %(default)s)")
    p.add_argument("--repository", help="Model repo with the merged weights (default depends on --tier)")
    p.add_argument("--image", default=DEFAULT_IMAGE, help="Container image (default: %(default)s). Pin a version tag in production.")
    p.add_argument("--access", choices=["authenticated", "public"], default="authenticated")
    p.add_argument("--api-key", help="NexGen API key for --access public (generated if omitted)")
    p.add_argument("--instance-type", help="GPU type (default depends on --tier: pro nvidia-a100, flash nvidia-l40s)")
    p.add_argument("--instance-size", help="Number of GPUs as x1, x2, ... (default: x1)")
    p.add_argument("--namespace", help="HF organization to create it in (default: your own account)")
    p.add_argument("--region", default="us", help="us or eu (default: %(default)s)")
    p.add_argument("--min-replicas", type=int, default=1)
    p.add_argument("--max-replicas", type=int, default=1)
    p.add_argument("--scale-to-zero-minutes", type=int, default=0, help="Stop the GPU after this many idle minutes (0 = always on). Cold start takes minutes.")
    p.add_argument("--quantization", default="", help="e.g. fp8 to fit a 48 GB GPU. Unverified for NexGen Pro: run the eval first.")
    p.add_argument("--max-model-len", type=int, help="Context length in tokens (default: 16384; 32768 may fit but is not verified - if the endpoint fails to start, vLLM logs the largest length that fits)")
    p.add_argument("--served-name", help="Model name the endpoint reports (default depends on --tier)")
    p.add_argument("--registry-user", help="Registry username if the image is private (password in REGISTRY_PASSWORD)")
    p.add_argument("--dry-run", action="store_true", help="Print the request and exit")
    a = p.parse_args()
    t = TIERS[a.tier]
    for k in ("repository", "served_name", "instance_type", "instance_size", "max_model_len"):
        if getattr(a, k) is None:
            setattr(a, k, t[k])

    kwargs, api_key = build_request(a)
    shown = {**kwargs, "secrets": {k: "***" for k in (kwargs.get("secrets") or {})} or None}
    if kwargs.get("container_registry_password"):
        shown["container_registry_password"] = "***"
    print(json.dumps(shown, indent=2))
    if a.dry_run:
        return

    from huggingface_hub import HfApi
    api = HfApi()
    try:
        api.model_info(a.repository)
    except Exception as e:
        sys.exit(f"Cannot read {a.repository} with your token ({type(e).__name__}). Ask NexGen to grant your Hugging Face account access, "
                 f"and make sure your token can read it.")
    ep = api.create_inference_endpoint(**kwargs)
    print(f"\nCreated endpoint '{ep.name}' (status: {ep.status}). The first start downloads the weights and can take 10-20 minutes.")
    print("Waiting for it to be ready (Ctrl+C is safe; the endpoint keeps starting)...")
    ep.wait(timeout=3600)
    print(f"\nReady: {ep.url}")
    print("\nTest:")
    token = api_key or "<your HF token>"
    print(f"  curl -s {ep.url}/v1/chat/completions -H 'Authorization: Bearer {token}' -H 'Content-Type: application/json' \\\n"
          f"    -d '{{\"messages\":[{{\"role\":\"user\",\"content\":\"Say hello\"}}],\"max_tokens\":50}}'")
    print("\nLab settings:\n  " + t["lab_var"] + "=" + ep.url.rstrip("/"))
    print("  NEXGEN_INFERENCE_API_KEY=" + (api_key if api_key else "<an HF token that can call this endpoint>"))
    if api_key and not a.api_key:
        print("\nThis key is shown once. Store it now.")


if __name__ == "__main__":
    main()
