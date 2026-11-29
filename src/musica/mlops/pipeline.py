"""Single-command pipeline: raw WAV -> features -> 2+ models -> MLflow -> registry."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from musica.config import MusicaConfig
from musica.logging import logger
from musica.mlops import tracking
from musica.mlops.candidates import Candidate, FittedCandidate, build_candidates
from musica.mlops.metrics import (
    SELECTION_METRIC,
    compute_metrics,
    overfitting_report,
    select_best,
)
from musica.mlops.registry import ModelRegistry
from musica.modeling.preparation import prepare_data
from musica.modeling.training import PreparedData

PROJECT_ROOT = Path(__file__).resolve().parents[3]
GATE_METRIC = "test_f1_macro"


@dataclass(frozen=True)
class PipelineResult:
    parent_run_id: str
    candidates: list[dict[str, Any]]
    best: dict[str, Any]
    registered_version: int | None
    promoted: bool


def evaluate_candidate(fitted: FittedCandidate, prepared: PreparedData) -> dict[str, float]:
    n = len(prepared.dataset.labels)
    metrics: dict[str, float] = {}
    split_metrics = {}
    for split, (x, y) in {
        "train": (prepared.x_train, prepared.y_train),
        "val": (prepared.x_val, prepared.y_val),
        "test": (prepared.x_test, prepared.y_test),
    }.items():
        split_metrics[split] = compute_metrics(y, fitted.predict_proba(x), n_classes=n)
        metrics.update(split_metrics[split].prefixed(split))
    metrics.update(overfitting_report(split_metrics["train"], split_metrics["val"]).as_metrics())
    return metrics


def git_commit(root: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def should_promote(new_value: float, champion_value: float | None, force: bool) -> bool:
    """Promotion gate: never replace the champion by a worse model on test F1."""
    return force or champion_value is None or new_value >= champion_value


def run_pipeline(
        config: MusicaConfig,
        project_root: Path = PROJECT_ROOT,
        model_names: tuple[str, ...] = ("cnn", "logreg"),
        *,
        register: bool = True,
        promote: bool = True,
        force_promote: bool = False,
        run_name: str = "pipeline",
        prepare: Callable[..., PreparedData] = prepare_data,
        candidates: list[Candidate] | None = None,
        registry: ModelRegistry | None = None,
) -> PipelineResult:
    import mlflow
    from sklearn.metrics import classification_report

    tracking.configure_mlflow()
    logger.info("Pipeline MLOps: tracking={} modeles={}", tracking.tracking_uri(), model_names)
    prepared = prepare(config, project_root=project_root)
    labels = list(prepared.dataset.labels)
    candidates = candidates or build_candidates(model_names, config, project_root)

    results: list[dict[str, Any]] = []
    with mlflow.start_run(run_name=run_name) as parent:
        mlflow.set_tags({"git_commit": git_commit(project_root), "pipeline": run_name})
        mlflow.log_params(tracking.flatten_params({
            "models": list(model_names),
            "selection_metric": SELECTION_METRIC,
            "n_classes": len(labels),
            "train_size": len(prepared.y_train),
            "val_size": len(prepared.y_val),
            "test_size": len(prepared.y_test),
            "dataset_digest": prepared.dataset.digest_paths(prepared.dataset.audio_paths),
        }))
        mlflow.log_dict({"labels": labels}, "labels.json")

        for candidate in candidates:
            with mlflow.start_run(run_name=candidate.name, nested=True) as child:
                fitted = candidate.fit(prepared)
                mlflow.log_dict({"labels": labels}, "labels.json")
                mlflow.set_tag("model_name", fitted.name)
                mlflow.set_tag("flavor", fitted.flavor)
                mlflow.log_params(tracking.flatten_params(fitted.params))
                metrics = evaluate_candidate(fitted, prepared)
                mlflow.log_metrics(metrics)
                y_pred = np.argmax(fitted.predict_proba(prepared.x_test), axis=1)
                tracking.log_text_artifacts({
                    "classification_report.txt": classification_report(
                        prepared.y_test, y_pred, labels=range(len(labels)),
                        target_names=labels, zero_division=0,
                    ),
                    "confusion_matrix.csv": tracking.confusion_matrix_csv(
                        prepared.y_test, y_pred, labels
                    ),
                })
                for path in fitted.artifacts.values():
                    mlflow.log_artifact(str(path), artifact_path="training")
                model_uri = tracking.log_model(fitted, prepared.x_val[:5])
                logger.info("{}: {}", fitted.name, {k: round(v, 4) for k, v in metrics.items()})
                results.append({
                    "name": fitted.name,
                    "run_id": child.info.run_id,
                    "model_uri": model_uri,
                    "metrics": metrics,
                })

        best = dict(select_best(results))
        mlflow.set_tag("best_model", best["name"])
        mlflow.log_dict(
            {r["name"]: r["metrics"] for r in results}, "comparison.json"
        )

        version, promoted = None, False
        if register:
            registry = registry or ModelRegistry()
            champion_value = registry.champion_metric(GATE_METRIC)
            version = registry.register(
                best["model_uri"],
                tags={"model_name": best["name"], "parent_run_id": parent.info.run_id},
            )
            if promote and should_promote(best["metrics"][GATE_METRIC], champion_value, force_promote):
                registry.promote(version, reason=f"{run_name}: {GATE_METRIC}="
                                                 f"{best['metrics'][GATE_METRIC]:.4f}")
                promoted = True
            else:
                logger.warning(
                    "v{} non promu: {}={:.4f} < champion {}",
                    version, GATE_METRIC, best["metrics"][GATE_METRIC], champion_value,
                )
            mlflow.set_tag("registered_version", str(version))

    return PipelineResult(parent.info.run_id, results, best, version, promoted)
