"""Runtime settings for the API, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value == "" else value


@dataclass(frozen=True)
class ServingSettings:
    model_name: str = field(default_factory=lambda: _env("MUSICA_MODEL_NAME", "musica-chords"))
    model_alias: str = field(default_factory=lambda: _env("MUSICA_MODEL_ALIAS", "champion"))
    tracking_uri: str = field(
        default_factory=lambda: _env("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    )
    local_model_path: Path = field(
        default_factory=lambda: Path(_env("MUSICA_LOCAL_MODEL_PATH", "models/best_model.keras"))
    )
    config_path: Path = field(default_factory=lambda: Path(_env("MUSICA_CONFIG", "musica.toml")))
    max_upload_bytes: int = field(
        default_factory=lambda: int(_env("MUSICA_MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))
    )
    top_k: int = field(default_factory=lambda: int(_env("MUSICA_TOP_K", "3")))
    drift_dir: Path = field(default_factory=lambda: Path(_env("MUSICA_DRIFT_DIR", "reports/drift")))
    assistant_corpus: Path = field(
        default_factory=lambda: Path(_env("MUSICA_ASSISTANT_CORPUS", "docs/RAG_CORPUS.md"))
    )
    ollama_url: str = field(
        default_factory=lambda: _env("MUSICA_OLLAMA_URL", "http://127.0.0.1:11434")
    )
    assistant_model: str = field(
        default_factory=lambda: os.environ.get("MUSICA_ASSISTANT_MODEL", "")
    )
