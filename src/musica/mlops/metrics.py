"""Metrics, overfitting analysis and model selection (pure numpy / scikit-learn).

Metric choice (multi-class, 36 balanced chord classes):
- accuracy: readable business metric ("how many chords are recognised");
- f1_macro: averages per-class F1, so a model that ignores rare/hard classes
  (e.g. diminished chords) is penalised; used as the selection metric;
- top3_accuracy: the product shows top-k candidates to the musician;
- log_loss: calibration of the probabilities shown to the user.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, top_k_accuracy_score

SELECTION_METRIC = "val_f1_macro"
OVERFITTING_THRESHOLD = 0.10


@dataclass(frozen=True)
class ClassificationMetrics:
    accuracy: float
    f1_macro: float
    top3_accuracy: float
    log_loss: float

    def prefixed(self, prefix: str) -> dict[str, float]:
        return {f"{prefix}_{key}": value for key, value in asdict(self).items()}


@dataclass(frozen=True)
class OverfittingReport:
    train_accuracy: float
    val_accuracy: float
    gap: float
    threshold: float
    overfitting: bool

    def as_metrics(self) -> dict[str, float]:
        return {"overfit_gap": self.gap, "overfitting": float(self.overfitting)}


def compute_metrics(
        y_true: np.ndarray,
        proba: np.ndarray,
        n_classes: int | None = None,
) -> ClassificationMetrics:
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=np.float64)
    if proba.ndim != 2 or proba.shape[0] != y_true.shape[0]:
        raise ValueError(f"proba shape {proba.shape} does not match y_true {y_true.shape}")
    n_classes = n_classes or proba.shape[1]
    labels = np.arange(n_classes)
    y_pred = np.argmax(proba, axis=1)
    k = min(3, n_classes - 1) if n_classes > 2 else 1
    return ClassificationMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        f1_macro=float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        top3_accuracy=float(top_k_accuracy_score(y_true, proba, k=k, labels=labels)),
        log_loss=float(log_loss(y_true, normalize_proba(proba), labels=labels)),
    )


def normalize_proba(proba: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Clip away exact 0/1 then renormalise rows so they sum to one."""
    clipped = np.clip(proba, eps, 1.0)
    return clipped / clipped.sum(axis=1, keepdims=True)


def overfitting_report(
        train: ClassificationMetrics,
        val: ClassificationMetrics,
        threshold: float = OVERFITTING_THRESHOLD,
) -> OverfittingReport:
    gap = train.accuracy - val.accuracy
    return OverfittingReport(
        train_accuracy=train.accuracy,
        val_accuracy=val.accuracy,
        gap=float(gap),
        threshold=threshold,
        overfitting=bool(gap > threshold),
    )


def select_best(
        results: Sequence[Mapping[str, Any]],
        metric: str = SELECTION_METRIC,
) -> Mapping[str, Any]:
    """Pick the best candidate on *validation* metrics (never on test, to avoid leakage).

    Ties are broken by the smaller overfitting gap.
    """
    if not results:
        raise ValueError("No candidate results to select from")
    return max(
        results,
        key=lambda r: (r["metrics"][metric], -r["metrics"].get("overfit_gap", 0.0)),
    )
