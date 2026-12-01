"""HTTP endpoints for chord recognition and the documentation assistant."""

from __future__ import annotations

import logging

import httpx
import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from musica.observability.logging import get_request_id, log_event
from musica.observability.metrics import record_prediction
from musica.serving.assistant import ABSTENTION, SEARCH_ONLY, Assistant
from musica.serving.features import InvalidAudioError, decode_wav
from musica.serving.model_loader import LoadedModel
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

router = APIRouter()

ALLOWED_CONTENT_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/vnd.wave",
    "application/octet-stream",
}


def _model_or_503(request: Request) -> LoadedModel:
    model: LoadedModel | None = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Aucun modele disponible")
    return model


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    model: LoadedModel | None = getattr(request.app.state, "model", None)
    return HealthResponse(
        status="ok" if model is not None else "degraded",
        model_loaded=model is not None,
        model=ModelInfo(**model.info()) if model is not None else None,
    )


@router.get("/model", response_model=ModelInfo)
async def model_info(request: Request) -> ModelInfo:
    return ModelInfo(**_model_or_503(request).info())


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    request: Request,
    file: UploadFile = File(..., description="Extrait audio WAV"),
    top_k: int | None = Query(None, ge=1, le=36),
) -> PredictionResponse:
    model = _model_or_503(request)
    settings: ServingSettings = request.app.state.settings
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
        metrics=request.app.state.metrics,
    )
    return PredictionResponse(
        prediction=scores[0].label,
        confidence=scores[0].probability,
        top_k=scores,
        model=ModelInfo(**model.info()),
        request_id=request_id,
    )


@router.post("/assistant", response_model=AssistantResponse)
async def ask_assistant(question: AssistantQuestion, request: Request) -> AssistantResponse:
    settings: ServingSettings = request.app.state.settings
    assistant: Assistant | None = request.app.state.assistant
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
