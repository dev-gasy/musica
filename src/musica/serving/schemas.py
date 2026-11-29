"""Pydantic response schemas."""

from __future__ import annotations

from pydantic import BaseModel


class ModelInfo(BaseModel):
    name: str
    version: str
    source: str
    n_labels: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model: ModelInfo | None = None


class ChordScore(BaseModel):
    label: str
    probability: float


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    top_k: list[ChordScore]
    model: ModelInfo
    request_id: str


class ErrorResponse(BaseModel):
    error: str
    detail: str
    request_id: str | None = None
