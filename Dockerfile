# Small CPU image: models are reached over APIs (Sarvam, Gemini, vLLM on a GPU box), so the API tier
# scales horizontally on cheap instances.
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv

COPY pyproject.toml README.md ./
COPY app ./app
RUN pip install --upgrade pip && pip install ".[postgres]"
COPY static ./static

RUN useradd --create-home --uid 10001 sathi && chown -R sathi /srv
USER sathi
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

# One worker per container; scale with replicas. WebSocket sessions are stateful, so the load balancer
# must keep a connection on one replica (it does by default for an upgraded connection).
# PORT is injected by Railway/Cloud Run style platforms; defaults to 8000 elsewhere.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*' --ws-max-size 1048576"]
