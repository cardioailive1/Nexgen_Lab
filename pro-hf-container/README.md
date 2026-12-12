# NexGen Pro: serving container (Hugging Face Inference Endpoints)

## How customers use Pro (the product)

Customers never deploy anything and don't need a Hugging Face account. **NexGen runs one shared Pro service**
from this container, in NexGen's own account. Customers use the NexGen **Console** (sign-up, API keys, agents,
deployments) and call the Console API with a NexGen API key. The Lab is NexGen's private staff tool and is never
exposed to customers. Console and Lab run in the same backend (`lab/server.js` on Render):

```
customer app ──NexGen API key──> Console API /v1/console/* (keys, orgs, usage, tools/JSON) ──one private credential──> this container
```

Only the backend holds the endpoint URL and credential (`NEXGEN_PRO_INFERENCE_URL`, `NEXGEN_INFERENCE_API_KEY` on Render).
Capacity grows by raising the endpoint's replica count, not by adding customers. How many replicas you need depends
on requests per second and prompt length, not on the number of sign-ups: load-test one A100 before sizing.
A customer that insists on hosting in its own cloud can use the same container and the script below (an
enterprise extra, not the default path).

## Container details

A GPU container that serves the merged NexGen Pro model (Qwen3.8-27B fine-tune, text + image input) with
vLLM 0.34.0, behind a small gateway that handles the API key and the NexGen Lab's request format.
The image holds **no weights**. Hugging Face mounts the model repo at `/repository` when the endpoint starts.

```
caller ──HTTPS──> HF endpoint ──> gateway :8000 (auth, format) ──> vLLM 127.0.0.1:8001 ──> /repository
                                   GET /health   GET /v1/models   POST /v1/chat/completions
```

## Deploy (about 15 minutes, mostly the model download)

NexGen does this once for the shared service (replicas: `--min-replicas 1 --max-replicas N`). A dedicated-hosting customer
does the same in their own account. You need: a Hugging Face account with billing on, read access to the NexGen Pro
weights repo (`nexgen2/nexgen-pro-v1-merged`), and a token that can manage Inference Endpoints.

```bash
pip install -U huggingface_hub
export HF_TOKEN=hf_...
python deploy_endpoint.py --name nexgen-pro --dry-run   # review first
python deploy_endpoint.py --name nexgen-pro             # creates it, waits, prints the URL and a test command
```

Prefer the web UI? New Inference Endpoint → model repo above → Container Configuration: **Custom**, image
`ghcr.io/cardioailive1/nexgen-pro:latest`, port `8000`, health route `/health`, GPU **NVIDIA A100 x1**.

## Pick one way to protect it

| Endpoint type | Who can call it | Who checks the key | What callers send |
|---|---|---|---|
| `authenticated` (default) | Anyone with an HF token that has access to your endpoint | Hugging Face | `Authorization: Bearer <HF token>` |
| `public` | Anyone with the URL | This container, using `NEXGEN_API_KEY` | `Authorization: Bearer <NexGen key>` |

Use `authenticated` unless you need a plain API key. With `public`, `deploy_endpoint.py --access public` makes a key
and prints it once. Without a key a public endpoint is open to the internet and every call costs you GPU time.

## Hardware

| GPU | Works? |
|---|---|
| 1x A100 80 GB or H100 80 GB | **Yes.** The setting Pro was verified on (bf16; verified at 8192 context, presets now use 16384 - see "Context length" below). |
| 1x L40S 48 GB | Only with `--quantization fp8`. **Not verified**: run the eval before trusting it. |
| 24 GB cards (A10G, L4) | No. The model is about 54 GB in bf16. |

An always-on A100 bills every hour, idle or not. `--scale-to-zero-minutes 15` stops the GPU when idle, but the next
request waits for a full cold start (several minutes), so use it for testing, not for a customer-facing app.

## Call it

```bash
curl -s "$ENDPOINT/v1/chat/completions" -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Summarise what a LoRA adapter is."}],"max_tokens":200}'
```

Works with the OpenAI SDK (`base_url=$ENDPOINT/v1`). Images go in as OpenAI `image_url` blocks (data URL or https URL)
or as the Lab's base64 `image` blocks; up to 4 per request. `stream: true` is supported. Replies are OpenAI-shaped
and also carry the Lab's `content` and `usage.input_tokens/output_tokens`.

Limits: `max_tokens` is capped at 4096 (default 1024), request bodies at 25 MB, context at `MAX_MODEL_LEN` tokens (presets: 16384).
`tools` and `response_format` are rejected with a 400 here: tool calling and JSON output run in the NexGen Lab
gateway, which works with any tier.

## Connect it to the NexGen backend (Render settings)

```
NEXGEN_PRO_INFERENCE_URL=https://<your-endpoint>.endpoints.huggingface.cloud
NEXGEN_INFERENCE_API_KEY=<HF token (authenticated) or the NexGen key (public)>
```

Then test in the Lab's **Test Chat** (staff only) before opening it to customers.

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `NEXGEN_API_KEY` (secret) | unset | If set, every `/v1/*` call must send it. Leave unset on `authenticated` endpoints. |
| `MODEL_NAME` | `nexgen-pro-v1` | Name vLLM serves the model under |
| `MAX_MODEL_LEN` | `8192` (container default; the deploy presets set `16384`) | Context length. Longer needs more GPU memory. |
| `GPU_MEM_UTIL` | `0.90` | Share of GPU memory vLLM may use |
| `IMAGES_PER_PROMPT` | `4` | Images per request |
| `QUANTIZATION` | unset | e.g. `fp8` |
| `TENSOR_PARALLEL_SIZE` | unset | For multi-GPU instances |
| `VLLM_EXTRA_ARGS` | unset | Extra `vllm serve` flags, space separated |
| `MODEL_PATH` / `MODEL_ID` | `/repository` | Only for hosts other than HF: a local path, or a repo to download (add `HF_TOKEN` if private) |
| `DEFAULT_MAX_TOKENS`, `MAX_TOKENS_CAP`, `MAX_BODY_BYTES`, `REQUEST_TIMEOUT` | 1024, 4096, 25 MB, 300 s | Gateway limits |

## Building the image

GitHub Actions (`.github/workflows/pro-container.yml`) tests the gateway and publishes
`ghcr.io/cardioailive1/nexgen-pro` on every change to this folder on `main`. The image contains no weights or keys
and can be public. For production, pin a commit tag (`:<sha>`) instead of `:latest`. By hand:
`docker build -t nexgen-pro pro-hf-container` (needs a GPU host to run it, not to build it).

Tests: `pip install fastapi httpx uvicorn pytest && pytest -q tests` (the gateway against a fake vLLM).

## Status: what has and has not been checked

- Checked: gateway behaviour (auth, format conversion, errors, streaming, health) against a fake vLLM; the Lab's
  structured-output code against the gateway; the deploy script's request against the installed `huggingface_hub`.
- **Not checked:** building the image, starting vLLM 0.34.0 with these flags in the container, or running a real
  endpoint. The flags match the setup Pro was verified on (RunPod, `vllm serve` on the merged weights), but nothing
  here has run in a real container yet. The first deploy is the real test: watch the endpoint logs for
  "Application startup complete".
- The older `../pro-hf-deploy/` (a transformers `handler.py`) is slower and is superseded by this container.

## NexGen Flash (same container)

The image is model-agnostic: it serves whatever repository HF mounts. Flash uses the same image and the same
deploy script with `--tier flash` (repo `nexgen2/nexgen-flash-v1-merged`, served as `nexgen-flash-v1`,
1x L40S 48 GB):

```
python deploy_endpoint.py --tier flash --name nexgen-flash --namespace nexgen2 --dry-run
python deploy_endpoint.py --tier flash --name nexgen-flash --namespace nexgen2
```

Then set `NEXGEN_FLASH_INFERENCE_URL` on Render to the endpoint URL. A 24 GB GPU (`--instance-type nvidia-l4`)
is cheaper but tight for a 9B model at 8192 context; if you try it, add `--max-model-len 4096`. Not verified:
Flash serving on vLLM v0.34.0, image input on Flash, and the L4 memory fit.


## Context length

The deploy presets use `MAX_MODEL_LEN=16384` for both tiers (the container itself defaults to 8192 when the variable is not set).
8192 is what was verified on the A100; 16384 doubles the KV cache that fits per request and should fit on both presets, but it
has not been run on these endpoints yet.

To change an endpoint that already exists: Hugging Face -> the endpoint -> **Settings** -> **Environment variables** ->
set `MAX_MODEL_LEN` -> save (the endpoint restarts). Then watch **Logs** for `Application startup complete`.

* Try `32768` the same way. If it does not fit, vLLM stops at startup and prints the largest length that does - use that number
  (or go back to `16384`).
* If an endpoint stays at 8192, that is the value it was created with; nothing changes until you edit the variable.
* Longer context costs GPU memory, not money, but fewer requests fit at once. Large documents are better handled by the
  Console's document upload (it sends only the relevant sections), so a very large window is rarely needed.
