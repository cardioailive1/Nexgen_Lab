"""Tests the gateway against a fake vLLM. Run: pytest -q (from this folder)."""
import importlib, json, os, socket, sys, threading, time

import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
seen = []  # what the fake vLLM received


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def make_fake():
    f = FastAPI()
    state = {"fail": None, "ready": True}
    f.state_ = state

    @f.get("/health")
    def h():
        return JSONResponse({}, status_code=200 if state["ready"] else 503)

    @f.post("/v1/chat/completions")
    async def c(request: Request):
        body = await request.json()
        seen.append({"body": body, "auth": request.headers.get("authorization")})
        if state["fail"]:
            return JSONResponse({"error": {"message": state["fail"][1]}}, status_code=state["fail"][0])
        if body.get("stream"):
            def gen():
                yield b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
                yield b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
                yield b"data: [DONE]\n\n"
            return StreamingResponse(gen(), media_type="text/event-stream")
        return {"id": "x", "object": "chat.completion", "model": "nexgen-pro-v1",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9}}
    return f


@pytest.fixture(scope="module")
def upstream():
    app = make_fake(); port = free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True); t.start()
    for _ in range(50):
        try: socket.create_connection(("127.0.0.1", port), 0.2).close(); break
        except OSError: time.sleep(0.1)
    yield app.state_, port
    srv.should_exit = True


def gateway(port, key=""):
    os.environ.update(VLLM_URL=f"http://127.0.0.1:{port}", VLLM_INTERNAL_KEY="internal-secret", NEXGEN_API_KEY=key)
    import nexgen_gateway
    importlib.reload(nexgen_gateway)
    c = TestClient(nexgen_gateway.app)
    c.__enter__()  # runs the app lifespan (creates the HTTP client)
    return c


LAB = {"system": "Be brief", "max_tokens": 50, "temperature": 0.2,
       "messages": [{"role": "user", "content": [
           {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}},
           {"type": "text", "text": "What is this?"}]}]}


def test_lab_request_converted_and_reply_has_both_shapes(upstream):
    st, port = upstream; st["fail"] = None; seen.clear()
    r = gateway(port).post("/v1/chat/completions", json=LAB)
    assert r.status_code == 200
    d = r.json()
    assert d["content"][0]["text"] == "Hello" and d["choices"][0]["message"]["content"] == "Hello"
    assert d["usage"]["input_tokens"] == 7 and d["usage"]["output_tokens"] == 2 and d["usage"]["prompt_tokens"] == 7
    sent = seen[-1]["body"]
    assert sent["messages"][0] == {"role": "system", "content": "Be brief"}
    assert sent["messages"][1]["content"][0] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
    assert sent["model"] == "nexgen-pro-v1" and sent["max_tokens"] == 50 and sent["temperature"] == 0.2


def test_openai_style_request_and_defaults(upstream):
    st, port = upstream; seen.clear()
    r = gateway(port).post("/v1/chat/completions", json={"model": "whatever", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 999999, "junk": 1})
    assert r.status_code == 200
    sent = seen[-1]["body"]
    assert sent["max_tokens"] == 4096 and sent["model"] == "nexgen-pro-v1" and "junk" not in sent
    seen.clear(); gateway(port).post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert seen[-1]["body"]["max_tokens"] == 1024


def test_callers_key_never_reaches_vllm(upstream):
    st, port = upstream; seen.clear()
    gateway(port, key="customer-key").post("/v1/chat/completions", headers={"Authorization": "Bearer customer-key"}, json={"messages": [{"role": "user", "content": "hi"}]})
    assert seen[-1]["auth"] == "Bearer internal-secret"


def test_auth_required_when_key_set(upstream):
    st, port = upstream; g = gateway(port, key="customer-key"); body = {"messages": [{"role": "user", "content": "hi"}]}
    assert g.post("/v1/chat/completions", json=body).status_code == 401
    assert g.post("/v1/chat/completions", headers={"Authorization": "Bearer nope"}, json=body).status_code == 401
    assert g.post("/v1/chat/completions", headers={"Authorization": "customer-key"}, json=body).status_code == 401
    assert g.post("/v1/chat/completions", headers={"Authorization": "Bearer customer-key"}, json=body).status_code == 200
    assert g.get("/v1/models").status_code == 401
    assert g.get("/v1/models", headers={"Authorization": "Bearer customer-key"}).json()["data"][0]["id"] == "nexgen-pro-v1"
    assert g.get("/health").status_code == 200  # health stays open for the platform


def test_no_key_means_no_check(upstream):
    st, port = upstream
    assert gateway(port).post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}).status_code == 200


def test_bad_requests_rejected_before_vllm(upstream):
    st, port = upstream; g = gateway(port); seen.clear()
    ok = [{"role": "user", "content": "hi"}]
    for bad in ({}, {"messages": []}, {"messages": [{"role": "tool", "content": "x"}]},
                {"messages": ok, "tools": [{"type": "function"}]}, {"messages": ok, "response_format": {"type": "json_object"}},
                {"messages": [{"role": "user", "content": [{"type": "audio"}]}]},
                {"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url"}}]}]}):
        assert g.post("/v1/chat/completions", json=bad).status_code == 400, bad
    assert g.post("/v1/chat/completions", content=b"not json").status_code == 400
    assert not seen


def test_upstream_errors_mapped(upstream):
    st, port = upstream; g = gateway(port); body = {"messages": [{"role": "user", "content": "hi"}]}
    st["fail"] = (400, "prompt too long"); r = g.post("/v1/chat/completions", json=body)
    assert r.status_code == 400 and "prompt too long" in r.json()["error"]["message"]
    st["fail"] = (500, "boom"); assert g.post("/v1/chat/completions", json=body).status_code == 502
    st["fail"] = None


def test_streaming_passthrough(upstream):
    st, port = upstream; seen.clear()
    r = gateway(port).post("/v1/chat/completions", json={"stream": True, "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert "Hel" in r.text and r.text.strip().endswith("[DONE]")
    assert seen[-1]["body"]["stream"] is True


def test_health_follows_vllm(upstream):
    st, port = upstream; g = gateway(port)
    st["ready"] = False; assert g.get("/health").status_code == 503
    st["ready"] = True; assert g.get("/health").status_code == 200


def test_health_503_when_vllm_down():
    assert gateway(free_port()).get("/health").status_code == 503
    r = gateway(free_port()).post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 502
