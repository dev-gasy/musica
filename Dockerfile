FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_SYSTEM_PYTHON=1
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 curl \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md musica.toml ./
COPY src ./src
RUN uv pip install --system ".[serving]"

RUN useradd --create-home musica && mkdir -p /app/models && chown -R musica /app
USER musica

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["uvicorn", "musica.serving.app:get_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
