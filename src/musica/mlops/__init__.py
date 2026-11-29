"""MLOps layer: model comparison, MLflow tracking, registry, retrain and rollback."""

from musica.mlops.metrics import (
    ClassificationMetrics,
    OverfittingReport,
    compute_metrics,
    overfitting_report,
    select_best,
)
from musica.mlops.registry import ModelRegistry

__all__ = [
    "ClassificationMetrics",
    "ModelRegistry",
    "OverfittingReport",
    "compute_metrics",
    "overfitting_report",
    "select_best",
]
