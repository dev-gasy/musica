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

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        batch = features[np.newaxis, ...]
        try:
            out = self.model.predict(batch, verbose=0)
        except TypeError:  # mlflow pyfunc models do not accept `verbose`
            out = self.model.predict(batch)
        return np.asarray(out, dtype=np.float64)[0]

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
    uri = f"models:/{settings.model_name}@{settings.model_alias}"
    try:
        model = mlflow.tensorflow.load_model(uri)
    except Exception:  # noqa: BLE001 - flavour may differ (keras / pyfunc)
        model = mlflow.pyfunc.load_model(uri)
    labels = DEFAULT_LABELS
    # labels.json is logged on the model's run or on its parent pipeline run.
    run_ids = [mv.run_id]
    try:
        parent_id = client.get_run(mv.run_id).data.tags.get("mlflow.parentRunId")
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
    return LoadedModel(model, settings.model_name, str(mv.version), "registry", labels)


def _load_local(settings: ServingSettings) -> LoadedModel:
    path = settings.local_model_path
    if not path.exists():
        raise ModelLoadError(f"Modele local introuvable: {path}")
    import tensorflow as tf

    model = tf.keras.models.load_model(path)
    return LoadedModel(model, path.stem, f"local:{path.name}", "local", DEFAULT_LABELS)


def load_model(settings: ServingSettings) -> LoadedModel:
    try:
        loaded = _load_from_registry(settings)
        logger.info(
            "Modele charge depuis le registry: {}@{} (v{})",
            settings.model_name, settings.model_alias, loaded.version,
        )
        return loaded
    except Exception as exc:  # noqa: BLE001
        logger.warning("Registry MLflow indisponible ({}), repli local", type(exc).__name__)
    try:
        loaded = _load_local(settings)
    except ModelLoadError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ModelLoadError(f"Echec du chargement local: {exc}") from exc
    logger.info("Modele charge localement: {}", settings.local_model_path)
    return loaded
