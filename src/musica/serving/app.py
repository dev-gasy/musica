"""Application factory and lifecycle for the Musica API."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException

from musica.observability.logging import configure_json_logging, log_event
from musica.observability.metrics import MetricsRegistry, instrument, set_model_info
from musica.serving.assistant import Assistant
from musica.serving.errors import http_error_handler, unhandled_error_handler
from musica.serving.features import chroma_features
from musica.serving.model_loader import LoadedModel, ModelLoadError, load_model
from musica.serving.routes import router
from musica.serving.settings import ServingSettings

ModelFactory = Callable[[ServingSettings], LoadedModel]
FeatureFn = Callable[[np.ndarray, int], np.ndarray]


def _feature_fn_from_config(settings: ServingSettings) -> FeatureFn:
    kwargs: dict[str, Any] = {}
    try:
        from musica.config import MusicaConfig

        cfg = MusicaConfig.load(settings.config_path)
        for key in ("sample_rate", "target_duration", "hop_length", "bins_per_octave", "n_chroma"):
            if hasattr(cfg, key):
                kwargs[key] = getattr(cfg, key)
    except Exception as exc:  # noqa: BLE001 - fall back to defaults
        log_event("api", "config_fallback", level=logging.WARNING, error_type=type(exc).__name__)
    return lambda audio, sr: chroma_features(audio, sr, **kwargs)


def create_app(
    settings: ServingSettings | None = None,
    model_factory: ModelFactory = load_model,
    feature_fn: FeatureFn | None = None,
) -> FastAPI:
    settings = settings or ServingSettings()
    metrics = MetricsRegistry()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log_event("api", "startup")
        app.state.feature_fn = feature_fn or _feature_fn_from_config(settings)
        try:
            app.state.model = model_factory(settings)
        except ModelLoadError as exc:
            log_event(
                "api", "model_unavailable", level=logging.ERROR, error_type=type(exc).__name__
            )
            app.state.model = None
        else:
            model = app.state.model
            set_model_info(model.name, model.version, model.source, metrics=metrics)
            if model.test_accuracy is not None:
                metrics.accuracy.labels(model_version=model.version).set(model.test_accuracy)
        try:
            app.state.assistant = Assistant(settings)
        except (OSError, ValueError, sqlite3.Error, AttributeError, ImportError) as exc:
            app.state.assistant = None
            log_event(
                "assistant",
                "corpus_unavailable",
                level=logging.ERROR,
                error_type=type(exc).__name__,
            )
        try:
            yield
        finally:
            if app.state.assistant is not None:
                app.state.assistant.close()
            log_event("api", "shutdown")

    app = FastAPI(title="Musica chord recognition API", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.metrics = metrics

    instrument(app, metrics=metrics, drift_dir=settings.drift_dir)

    app.add_exception_handler(HTTPException, http_error_handler)
    app.add_exception_handler(Exception, unhandled_error_handler)
    app.include_router(router)
    return app


def get_app() -> FastAPI:
    configure_json_logging()
    return create_app()
