"""Pydantic response schemas."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints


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


class AssistantQuestion(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True)] = Field(
        min_length=3, max_length=500
    )


class AssistantSource(BaseModel):
    id: int
    document: str
    title: str
    excerpt: str


class AssistantResponse(BaseModel):
    answer: str
    mode: Literal["rag", "retrieval", "abstention"]
    sources: list[AssistantSource]
