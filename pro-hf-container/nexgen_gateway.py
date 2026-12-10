"""NexGen Pro gateway: the public face of the container.

Sits in front of vLLM (which listens on 127.0.0.1 only, behind a random per-boot key) and does three jobs:

1. Auth. If NEXGEN_API_KEY is set, every /v1/* call must send `Authorization: Bearer <key>`. If it is not set
   the gateway does no key check, which is what you want on a Hugging Face "authenticated" endpoint (HF checks
   the caller's HF token before the request ever reaches the container).
2. Format. Accepts OpenAI chat requests and the NexGen Lab's format (top-level `system`, Anthropic-style
   base64 image blocks) and sends vLLM a clean OpenAI request.
3. Replies. Returns vLLM's OpenAI response with the Lab's fields added (`content`, `usage.input_tokens`,
   `usage.output_tokens`), so both OpenAI SDKs and the Lab can read the same reply. `stream: true` is passed through.

Routes: GET /health (open), GET /v1/models, POST /v1/chat/completions.
"""
import contextlib
import hmac
import json
import os

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

UPSTREAM = os.environ.get("VLLM_URL", "http://127.0.0.1:8001").rstrip("/")
UPSTREAM_KEY = os.environ.get("VLLM_INTERNAL_KEY", "")
MODEL = os.environ.get("MODEL_NAME", "nexgen-pro-v1")
API_KEY = os.environ.get("NEXGEN_API_KEY", "")
DEFAULT_MAX_TOKENS = int(os.environ.get("DEFAULT_MAX_TOKENS", "1024"))
MAX_TOKENS_CAP = int(os.environ.get("MAX_TOKENS_CAP", "4096"))
MAX_BODY_BYTES = int(os.environ.get("MAX_BODY_BYTES", str(25 * 1024 * 1024)))
TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "300"))

PASS_THROUGH = ("temperature", "top_p", "stop", "seed", "presence_penalty", "frequency_penalty")
UNSUPPORTED = ("tools", "tool_choice", "response_format")


@contextlib.asynccontextmanager
async def lifespan(app):
    async with httpx.AsyncClient(timeout=httpx.Timeout(TIMEOUT, connect=10.0)) as client:
        app.state.client = client
        yield


app = FastAPI(title="NexGen Pro", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


def err(status, message, kind="invalid_request_error"):
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status)


def check_auth(request: Request):
    """Returns an error response, or None when the caller may continue."""
    if not API_KEY:
        return None
    h = request.headers.get("authorization", "")
    token = h[7:] if h.lower().startswith("bearer ") else ""
    if token and hmac.compare_digest(token.encode(), API_KEY.encode()):
        return None
    return err(401, "Missing or invalid API key.", "authentication_error")


def _block(b):
    if isinstance(b, str):
        return {"type": "text", "text": b}
    if not isinstance(b, dict):
        raise ValueError("Content blocks must be strings or objects.")
    t = b.get("type")
    if t == "text":
        return {"type": "text", "text": str(b.get("text", ""))}
    if t == "image_url":
        return b
    if t == "image":  # Anthropic-style base64 block
        src = b.get("source") or {}
        if src.get("type") == "base64" and src.get("data"):
            return {"type": "image_url", "image_url": {"url": f"data:{src.get('media_type', 'image/jpeg')};base64,{src['data']}"}}
        if isinstance(b.get("image"), str):
            return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b["image"]}}
        raise ValueError("Unsupported image block: send base64 data or an image_url.")
    raise ValueError(f"Unsupported content block type: {t}")


def to_openai(body):
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object.")
    for k in UNSUPPORTED:
        if body.get(k) is not None:
            raise ValueError(f"'{k}' is not handled by this container. Tool calling and JSON output run in the NexGen Lab gateway.")
    msgs = []
    if body.get("system"):
        msgs.append({"role": "system", "content": str(body["system"])})
    src = body.get("messages")
    if not isinstance(src, list) or not src:
        raise ValueError("'messages' must be a non-empty array.")
    for m in src:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant"):
            raise ValueError("Each message needs a role of system, user or assistant.")
        c = m.get("content", "")
        msgs.append({"role": m["role"], "content": c if isinstance(c, str) else [_block(b) for b in c]})
    mt = body.get("max_tokens", body.get("max_completion_tokens", DEFAULT_MAX_TOKENS))
    out = {"model": MODEL, "messages": msgs, "max_tokens": max(1, min(int(mt), MAX_TOKENS_CAP))}
    for k in PASS_THROUGH:
        if body.get(k) is not None:
            out[k] = body[k]
    if body.get("stream") is True:
        out["stream"] = True
        out["stream_options"] = {"include_usage": True}
    return out


def _headers():
    return {"Content-Type": "application/json", **({"Authorization": f"Bearer {UPSTREAM_KEY}"} if UPSTREAM_KEY else {})}


def _upstream_error(resp_status, data):
    e = data.get("error") if isinstance(data, dict) else None
    msg = e if isinstance(e, str) else (e or {}).get("message") if isinstance(e, dict) else None
    msg = msg or (data.get("message") if isinstance(data, dict) else None) or f"Inference server returned HTTP {resp_status}."
    return err(resp_status if resp_status in (400, 413, 422, 429, 503) else 502, msg, "upstream_error")


@app.get("/health")
async def health(request: Request):
    """Ready only when vLLM is. HF keeps traffic away until this returns 200."""
    try:
        r = await request.app.state.client.get(f"{UPSTREAM}/health", timeout=5.0)
        if r.status_code == 200:
            return {"ok": True}
    except Exception:
        pass
    return JSONResponse({"ok": False, "detail": "model is still loading"}, status_code=503)


@app.get("/v1/models")
async def models(request: Request):
    bad = check_auth(request)
    if bad:
        return bad
    return {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "nexgen"}]}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    bad = check_auth(request)
    if bad:
        return bad
    client = request.app.state.client
    raw = await request.body()
    if len(raw) > MAX_BODY_BYTES:
        return err(413, f"Request is larger than {MAX_BODY_BYTES} bytes.")
    try:
        payload = to_openai(json.loads(raw))
    except (ValueError, TypeError, json.JSONDecodeError) as e:
        return err(400, str(e))

    if payload.get("stream"):
        try:
            up = await client.send(client.build_request("POST", f"{UPSTREAM}/v1/chat/completions", json=payload, headers=_headers()), stream=True)
        except Exception as e:
            return err(502, f"Inference server unreachable: {e}", "upstream_error")
        if up.status_code != 200:
            body = await up.aread()
            await up.aclose()
            try:
                data = json.loads(body)
            except Exception:
                data = {}
            return _upstream_error(up.status_code, data)

        async def gen():
            try:
                async for chunk in up.aiter_raw():
                    yield chunk
            finally:
                await up.aclose()
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    try:
        r = await client.post(f"{UPSTREAM}/v1/chat/completions", json=payload, headers=_headers())
    except Exception as e:
        return err(502, f"Inference server unreachable: {e}", "upstream_error")
    try:
        data = r.json()
    except Exception:
        data = {}
    if r.status_code != 200:
        return _upstream_error(r.status_code, data)
    text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    u = data.get("usage") or {}
    data["model"] = MODEL
    data["content"] = [{"type": "text", "text": text}]  # NexGen Lab format, next to the OpenAI fields
    data["usage"] = {**u, "input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)}
    return data
