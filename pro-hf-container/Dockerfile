# NexGen Pro: vLLM serving the merged Qwen3.8-27B fine-tune, behind the NexGen gateway.
# The vLLM version is the one Pro was verified on (0.34.0). Change it only after re-running the eval.
ARG VLLM_VERSION=v0.34.0
FROM vllm/vllm-openai:${VLLM_VERSION}

# Qwen3.8 needs transformers >= 5.8.0 (same requirement as training).
RUN pip install --no-cache-dir "transformers>=5.8.0" \
 && python3 -c "import transformers, fastapi, uvicorn, httpx; v=tuple(int(x) for x in transformers.__version__.split('.')[:2]); assert v >= (5, 8), transformers.__version__"

WORKDIR /app
COPY nexgen_gateway.py entrypoint.sh /app/
RUN chmod +x /app/entrypoint.sh

ENV PORT=8000 \
    MODEL_NAME=nexgen-pro-v1 \
    PYTHONUNBUFFERED=1
EXPOSE 8000

# The base image's entrypoint starts vLLM directly; ours starts vLLM and the gateway together.
ENTRYPOINT ["/app/entrypoint.sh"]
