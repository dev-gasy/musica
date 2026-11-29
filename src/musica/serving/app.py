"""FastAPI application: /health, /model, /predict."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse

from musica.logging import logger
from musica.serving.features import InvalidAudioError, chroma_features, decode_wav
from musica.serving.model_loader import LoadedModel, ModelLoadError, load_model
from musica.serving.schemas import (
    ChordScore,
    HealthResponse,
    ModelInfo,
    PredictionResponse,
)
from musica.serving.settings import ServingSettings

ALLOWED_CONTENT_TYPES = {
    "audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave",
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
        logger.warning("Config {} non chargee ({}), parametres par defaut", settings.config_path, exc)
    return lambda audio, sr: chroma_features(audio, sr, **kwargs)


def create_app(
        settings: ServingSettings | None = None,
        model_factory: ModelFactory = load_model,
        feature_fn: FeatureFn | None = None,
) -> FastAPI:
    settings = settings or ServingSettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("Demarrage API musica")
        app.state.feature_fn = feature_fn or _feature_fn_from_config(settings)
        try:
            app.state.model = model_factory(settings)
        except ModelLoadError as exc:
            logger.error("Aucun modele charge: {}", exc)
            app.state.model = None
        yield
        logger.info("Arret API musica")

    app = FastAPI(title="Musica chord recognition API", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": _error_name(exc.status_code),
                "detail": str(exc.detail),
                "request_id": getattr(request.state, "request_id", None),
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception):
        logger.exception("Erreur interne: {}", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_error",
                "detail": "Erreur interne du serveur",
                "request_id": getattr(request.state, "request_id", None),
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
            logger.exception("Echec de l'inference")
            raise HTTPException(status_code=500, detail="Echec de l'inference") from exc
        if proba.ndim != 1 or len(proba) != len(model.labels):
            raise HTTPException(status_code=500, detail="Sortie du modele incoherente")

        k = min(top_k or settings.top_k, len(proba))
        order = np.argsort(proba)[::-1][:k]
        scores = [ChordScore(label=model.labels[i], probability=float(proba[i])) for i in order]
        request_id = request.state.request_id
        logger.info(
            "prediction request_id={} model_version={} label={} confidence={:.3f}",
            request_id, model.version, scores[0].label, scores[0].probability,
        )
        return PredictionResponse(
            prediction=scores[0].label,
            confidence=scores[0].probability,
            top_k=scores,
            model=ModelInfo(**model.info()),
            request_id=request_id,
        )

    return app


def _error_name(status: int) -> str:
    return {
        400: "bad_request", 413: "payload_too_large", 415: "unsupported_media_type",
        422: "invalid_input", 503: "model_unavailable",
    }.get(status, "error" if status < 500 else "internal_error")


def get_app() -> FastAPI:
    return create_app()
