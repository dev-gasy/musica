FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_SYSTEM_PYTHON=1
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 curl \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md musica.toml ./
RUN uv sync --locked --no-dev --extra serving --no-install-project
COPY src ./src
COPY docs/RAG_CORPUS.md ./docs/RAG_CORPUS.md
RUN uv sync --locked --no-dev --extra serving
ENV PATH="/app/.venv/bin:$PATH"

RUN useradd --create-home musica && mkdir -p /app/models && chown musica /app /app/models
COPY deployment/musica-chords-v1.keras ./deployment/
ENV MUSICA_LOCAL_MODEL_PATH=/app/deployment/musica-chords-v1.keras
USER musica

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD curl -fsS http://localhost:8000/health | grep -q '"model_loaded":true'
CMD ["uvicorn", "musica.serving.app:get_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
