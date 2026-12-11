FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MRF_STATE_DB=/app/data/mrf_lens_surface.sqlite3 \
    MRF_HTTP_PORT=18484

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY docs ./docs
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 18484

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:18484/healthz', timeout=3)" || exit 1

CMD ["python3", "-m", "mrf_lens_surface.cli", "serve", "--host", "0.0.0.0", "--port", "18484"]
