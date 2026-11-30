"""FastAPI application: /health, /model, /predict."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse

from musica.observability.logging import configure_json_logging, get_request_id, log_event
from musica.observability.metrics import (
    MetricsRegistry,
    instrument,
    record_prediction,
    set_model_info,
)
from musica.serving.assistant import ABSTENTION, SEARCH_ONLY, Assistant
from musica.serving.features import InvalidAudioError, chroma_features, decode_wav
from musica.serving.model_loader import LoadedModel, ModelLoadError, load_model
from musica.serving.schemas import (
    AssistantQuestion,
    AssistantResponse,
    AssistantSource,
    ChordScore,
    HealthResponse,
    ModelInfo,
    PredictionResponse,
)
from musica.serving.settings import ServingSettings

ALLOWED_CONTENT_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/vnd.wave",
    "application/octet-stream",
}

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

    instrument(app, metrics=metrics, drift_dir=settings.drift_dir)

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": _error_name(exc.status_code),
                "detail": str(exc.detail),
                "request_id": request.headers.get("X-Request-ID") or get_request_id(),
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception):
        log_event("api", "internal_error", level=logging.ERROR, error_type=type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_error",
                "detail": "Erreur interne du serveur",
                "request_id": request.headers.get("X-Request-ID") or get_request_id(),
            },
        )

    def _model_or_503(request: Request) -> LoadedModel:
        model: LoadedModel | None = getattr(request.app.state, "model", None)
        if model is None:
            raise HTTPException(status_code=503, detail="Aucun modele disponible")
        return model

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        model: LoadedModel | None = getattr(request.app.state, "model", None)
        return HealthResponse(
            status="ok" if model is not None else "degraded",
            model_loaded=model is not None,
            model=ModelInfo(**model.info()) if model is not None else None,
        )

    @app.get("/model", response_model=ModelInfo)
    async def model_info(request: Request) -> ModelInfo:
        return ModelInfo(**_model_or_503(request).info())

    @app.post("/predict", response_model=PredictionResponse)
    async def predict(
        request: Request,
        file: UploadFile = File(..., description="Extrait audio WAV"),
        top_k: int | None = Query(None, ge=1, le=36),
    ) -> PredictionResponse:
        model = _model_or_503(request)
        filename = file.filename or ""
        if not filename.lower().endswith(".wav"):
            raise HTTPException(status_code=415, detail="Extension .wav requise")
        if file.content_type and file.content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(status_code=415, detail=f"Type non supporte: {file.content_type}")

        data = await file.read(settings.max_upload_bytes + 1)
        if not data:
            raise HTTPException(status_code=400, detail="Fichier vide")
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail="Fichier trop volumineux")

        try:
            audio, sr = decode_wav(data)
            features = request.app.state.feature_fn(audio, sr)
        except InvalidAudioError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        try:
            proba = model.predict_proba(features)
        except Exception as exc:  # noqa: BLE001
            log_event("api", "inference_error", level=logging.ERROR, error_type=type(exc).__name__)
            raise HTTPException(status_code=500, detail="Echec de l'inference") from exc
        if proba.ndim != 1 or len(proba) != len(model.labels):
            raise HTTPException(status_code=500, detail="Sortie du modele incoherente")

        k = min(top_k or settings.top_k, len(proba))
        order = np.argsort(proba)[::-1][:k]
        scores = [ChordScore(label=model.labels[i], probability=float(proba[i])) for i in order]
        request_id = get_request_id()
        record_prediction(
            scores[0].label,
            scores[0].probability,
            model.version,
            audio_duration_s=len(audio) / sr,
            audio_rms=float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))),
            metrics=metrics,
        )
        return PredictionResponse(
            prediction=scores[0].label,
            confidence=scores[0].probability,
            top_k=scores,
            model=ModelInfo(**model.info()),
            request_id=request_id,
        )

    @app.post("/assistant", response_model=AssistantResponse)
    async def ask_assistant(question: AssistantQuestion, request: Request) -> AssistantResponse:
        assistant = request.app.state.assistant
        if assistant is None:
            raise HTTPException(status_code=503, detail="Corpus documentaire indisponible")
        passages = assistant.retrieve(question.question)
        mode = "retrieval"
        if passages and settings.assistant_model:
            try:
                selected = await assistant.select(question.question, passages)
                if selected is not None:
                    passages = selected
                    mode = "rag"
            except (
                httpx.HTTPError,
                httpx.InvalidURL,
                TimeoutError,
                ValueError,
                KeyError,
                TypeError,
            ) as exc:
                log_event(
                    "assistant",
                    "generation_fallback",
                    level=logging.WARNING,
                    error_type=type(exc).__name__,
                )
        if not passages:
            mode = "abstention"
        answer = ABSTENTION
        if mode == "rag":
            answer = "\n\n".join(f"{p.text} [{p.id}]" for p in passages)
        elif mode == "retrieval":
            answer = SEARCH_ONLY
        log_event("assistant", "answer", mode=mode, source_ids=[p.id for p in passages])
        return AssistantResponse(
            answer=answer,
            mode=mode,
            sources=[
                AssistantSource(id=p.id, title=p.title, document=assistant.document, excerpt=p.text)
                for p in passages
            ],
        )

    return app


def _error_name(status: int) -> str:
    return {
        400: "bad_request",
        413: "payload_too_large",
        415: "unsupported_media_type",
        422: "invalid_input",
        503: "model_unavailable",
    }.get(status, "error" if status < 500 else "internal_error")


def get_app() -> FastAPI:
    configure_json_logging()
    return create_app()
