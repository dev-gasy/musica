"""MLflow tracking configuration and per-candidate run logging."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
DEFAULT_EXPERIMENT = "musica-chords"


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)


def experiment_name() -> str:
    return os.environ.get("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT)


def configure_mlflow() -> None:
    import mlflow

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(experiment_name())


def flatten_params(params: dict[str, Any]) -> dict[str, str]:
    """MLflow params are strings limited to 6000 chars."""
    flat = {}
    for key, value in params.items():
        text = value if isinstance(value, str) else json.dumps(value, default=str)
        flat[key] = text[:6000]
    return flat


def confusion_matrix_csv(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> str:
    from sklearn.metrics import confusion_matrix

    matrix = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    lines = ["true\\pred," + ",".join(labels)]
    lines += [f"{labels[i]}," + ",".join(str(int(c)) for c in row) for i, row in enumerate(matrix)]
    return "\n".join(lines) + "\n"


def log_text_artifacts(files: dict[str, str]) -> None:
    import mlflow

    with tempfile.TemporaryDirectory() as tmp:
        for name, content in files.items():
            path = Path(tmp) / name
            path.write_text(content)
            mlflow.log_artifact(str(path), artifact_path="evaluation")


def log_model(fitted: Any, x_example: np.ndarray) -> str:
    """Log the fitted candidate with its flavor and return the model URI."""
    import mlflow
    from mlflow.models import infer_signature

    from musica.mlops.candidates import pool_features

    if fitted.flavor == "sklearn":
        x_in = pool_features(x_example)
        signature = infer_signature(x_in, fitted.model.predict_proba(x_in))
        info = mlflow.sklearn.log_model(fitted.model, name="model", signature=signature)
    else:
        signature = infer_signature(x_example, fitted.predict_proba(x_example))
        info = mlflow.tensorflow.log_model(fitted.model, name="model", signature=signature)
    return info.model_uri
