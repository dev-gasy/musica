"""Candidate models compared by the pipeline.

- ``cnn``: the Keras CNN on chroma-CQT frames (existing ChordTrainer).
- ``logreg``: baseline scikit-learn logistic regression on time-pooled chroma
  (mean + std per pitch class). Cheap, interpretable reference: the CNN must
  beat it to justify its complexity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from musica.config import MusicaConfig
from musica.logging import logger
from musica.modeling.augmentation import TranspositionAugmenter
from musica.modeling.training import ChordTrainer, PreparedData


def pool_features(x: np.ndarray) -> np.ndarray:
    """(n, frames, chroma, 1) -> (n, 2*chroma): mean and std over time."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 4:
        x = x[..., 0]
    if x.ndim != 3:
        raise ValueError(f"Expected (n, frames, chroma[, 1]) features, got {x.shape}")
    return np.concatenate([x.mean(axis=1), x.std(axis=1)], axis=1)


@dataclass
class FittedCandidate:
    name: str
    flavor: str  # "tensorflow" | "sklearn"
    model: Any
    params: dict[str, Any]
    artifacts: dict[str, Path] = field(default_factory=dict)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.flavor == "sklearn":
            return self.model.predict_proba(pool_features(x))
        return np.asarray(self.model.predict(x, verbose=0))


class Candidate(Protocol):
    name: str

    def fit(self, prepared: PreparedData) -> FittedCandidate: ...


class CnnCandidate:
    name = "cnn"

    def __init__(self, config: MusicaConfig, project_root: Path) -> None:
        self.config = config
        self.project_root = project_root

    def fit(self, prepared: PreparedData) -> FittedCandidate:
        trainer = ChordTrainer(self.config, prepared.dataset, project_root=self.project_root)
        result = trainer.train_or_load(prepared)
        params = {
            k: v for k, v in trainer.training_params(prepared.split).items()
            if k != "labels"
        }
        params["cache_hit"] = result.cache_hit
        artifacts = {}
        if result.history_log_path.exists():
            artifacts["training_log.csv"] = result.history_log_path
        return FittedCandidate(self.name, "tensorflow", result.model, params, artifacts)


class LogRegCandidate:
    name = "logreg"

    def __init__(self, config: MusicaConfig, c: float = 1.0, max_iter: int = 2000) -> None:
        self.config = config
        self.c = c
        self.max_iter = max_iter

    def fit(self, prepared: PreparedData) -> FittedCandidate:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        x_aug, y_aug = TranspositionAugmenter().augment(prepared.x_train, prepared.y_train)
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=self.c, max_iter=self.max_iter, random_state=self.config.seed),
        )
        logger.info("Entrainement baseline logreg: {} exemples", x_aug.shape[0])
        model.fit(pool_features(x_aug), y_aug)
        params = {
            "model_type": "logistic_regression",
            "C": self.c,
            "max_iter": self.max_iter,
            "features": "chroma_mean_std_pooled",
            "augmentation": "all_transpositions_0_to_11",
            "seed": self.config.seed,
        }
        return FittedCandidate(self.name, "sklearn", model, params)


def build_candidates(
        names: list[str] | tuple[str, ...],
        config: MusicaConfig,
        project_root: Path,
) -> list[Candidate]:
    factories = {
        "cnn": lambda: CnnCandidate(config, project_root),
        "logreg": lambda: LogRegCandidate(config),
    }
    unknown = sorted(set(names) - set(factories))
    if unknown:
        raise ValueError(f"Unknown model(s): {', '.join(unknown)}; choices: {sorted(factories)}")
    return [factories[n]() for n in names]
