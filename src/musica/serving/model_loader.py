"""Model loading: MLflow Model Registry by alias, with local fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from musica.logging import logger
from musica.modeling.constants import QUALITIES, ROOTS
from musica.serving.settings import ServingSettings

DEFAULT_LABELS = [f"{root}_{quality}" for root in ROOTS for quality in QUALITIES]


class ModelLoadError(RuntimeError):
    """Raised when no model can be loaded from the registry nor locally."""


class Predictor(Protocol):
    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray: ...


@dataclass
class LoadedModel:
    model: Any
    name: str
    version: str
    source: str  # "registry" | "local"
    labels: list[str]
    test_accuracy: float | None = None

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        return self.predict_batch(features[np.newaxis, ...])[0]

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        if hasattr(self.model, "predict_proba"):
            from musica.mlops.candidates import pool_features

            return np.asarray(self.model.predict_proba(pool_features(batch)), dtype=np.float64)
        try:
            out = self.model.predict(batch, verbose=0)
        except TypeError:  # mlflow pyfunc models do not accept `verbose`
            out = self.model.predict(batch)
        return np.asarray(out, dtype=np.float64)

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "source": self.source,
            "n_labels": len(self.labels),
        }


def _load_from_registry(settings: ServingSettings) -> LoadedModel:
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(settings.tracking_uri)
    client = MlflowClient()
    mv = client.get_model_version_by_alias(settings.model_name, settings.model_alias)
    uri = f"models:/{settings.model_name}/{mv.version}"
    flavors = mlflow.models.get_model_info(uri).flavors
    if "sklearn" in flavors:
        model = mlflow.sklearn.load_model(uri)
    else:
        try:
            model = mlflow.tensorflow.load_model(uri)
        except Exception:  # noqa: BLE001 - legacy Keras / pyfunc flavor
            model = mlflow.pyfunc.load_model(uri)
    labels = DEFAULT_LABELS
    # labels.json is logged on the model's run or on its parent pipeline run.
    run_ids = [mv.run_id]
    test_accuracy = None
    try:
        run = client.get_run(mv.run_id)
        test_accuracy = run.data.metrics.get("test_accuracy")
        parent_id = run.data.tags.get("mlflow.parentRunId")
        if parent_id:
            run_ids.append(parent_id)
    except Exception:  # noqa: BLE001
        pass
    for run_id in run_ids:
        try:
            labels_dict = mlflow.artifacts.load_dict(f"runs:/{run_id}/labels.json")
            labels = list(labels_dict.get("labels", labels))
            break
        except Exception:  # noqa: BLE001 - labels artifact is optional
            continue
    else:
        logger.warning("Pas d'artefact labels.json, labels par defaut utilises")
    return LoadedModel(
        model, settings.model_name, str(mv.version), "registry", labels, test_accuracy
    )


def _load_local(settings: ServingSettings) -> LoadedModel:
    path = settings.local_model_path
    if not path.exists():
        raise ModelLoadError(f"Modele local introuvable: {path}")
    import tensorflow as tf

    model = tf.keras.models.load_model(path)
    return LoadedModel(model, path.stem, f"local:{path.name}", "local", DEFAULT_LABELS)


def load_model(settings: ServingSettings, *, allow_local_fallback: bool = True) -> LoadedModel:
    try:
        loaded = _load_from_registry(settings)
        logger.info(
            "Modele charge depuis le registry: {}@{} (v{})",
            settings.model_name,
            settings.model_alias,
            loaded.version,
        )
        return loaded
    except Exception as exc:  # noqa: BLE001
        if not allow_local_fallback:
            raise ModelLoadError(f"Chargement MLflow impossible ({type(exc).__name__})") from exc
        logger.warning("Registry MLflow indisponible ({}), repli local", type(exc).__name__)
    try:
        loaded = _load_local(settings)
    except ModelLoadError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ModelLoadError(f"Echec du chargement local: {exc}") from exc
    logger.info("Modele charge localement: {}", settings.local_model_path)
    return loaded
