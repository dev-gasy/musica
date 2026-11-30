"""Single-command pipeline: raw WAV -> features -> 2+ models -> MLflow -> registry."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from musica.config import MusicaConfig
from musica.data.guitarset import guitarset_player
from musica.logging import logger
from musica.mlops import tracking
from musica.mlops.candidates import Candidate, FittedCandidate, build_candidates
from musica.mlops.metrics import (
    SELECTION_METRIC,
    compute_metrics,
    overfitting_report,
    select_best,
)
from musica.mlops.registry import GUITARSET_MODEL_NAME, ModelRegistry
from musica.modeling.preparation import prepare_data
from musica.modeling.training import PreparedData
from musica.observability.logging import log_event

PROJECT_ROOT = Path(__file__).resolve().parents[3]
GUITARSET_SELECTION_METRIC = "val_guitarset_f1_macro"


@dataclass(frozen=True)
class PipelineResult:
    parent_run_id: str
    candidates: list[dict[str, Any]]
    best: dict[str, Any]
    registered_version: int | None
    promoted: bool


def evaluate_candidate(fitted: FittedCandidate, prepared: PreparedData) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score

    n = len(prepared.dataset.labels)
    metrics: dict[str, float] = {}
    split_metrics = {}
    for split, (x, y) in {
        "train": (prepared.x_train, prepared.y_train),
        "val": (prepared.x_val, prepared.y_val),
        "test": (prepared.x_test, prepared.y_test),
    }.items():
        proba = fitted.predict_proba(x)
        split_metrics[split] = compute_metrics(y, proba, n_classes=n)
        metrics.update(split_metrics[split].prefixed(split))
        if prepared.split is not None and split in {"val", "test"}:
            paths = prepared.split.val_paths if split == "val" else prepared.split.test_paths
            guitar = np.array([guitarset_player(path) is not None for path in paths])
            if guitar.any():
                predicted = np.argmax(proba, axis=1)
                for domain, mask in (("guitarset", guitar), ("local", ~guitar)):
                    if not mask.any():
                        continue
                    labels = np.unique(y[mask])
                    prefix = f"{split}_{domain}"
                    metrics[f"{prefix}_samples"] = float(mask.sum())
                    metrics[f"{prefix}_classes"] = float(len(labels))
                    metrics[f"{prefix}_accuracy"] = float(accuracy_score(y[mask], predicted[mask]))
                    metrics[f"{prefix}_f1_macro"] = float(
                        f1_score(
                            y[mask],
                            predicted[mask],
                            labels=labels,
                            average="macro",
                            zero_division=0,
                        )
                    )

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
    """Promotion gate: never replace the champion by a worse model on validation F1."""
    return force or champion_value is None or new_value >= champion_value


def prepare_pipeline_data(config: MusicaConfig, project_root: Path) -> PreparedData:
    from musica.data.sources import ESC50_SOURCE, RECORDED_SOURCE, run_extraction
    from musica.workflows.audio_bootstrap import ensure_training_audio_dataset

    log_event("extraction", "extraction_started")
    records = run_extraction(project_root)
    log_event(
        "extraction",
        "extraction_finished",
        ingested=sum(record.status == "ok" for record in records),
        failed=sum(record.status == "failed" for record in records),
    )
    for source in (ESC50_SOURCE, RECORDED_SOURCE):
        if not any(record.source == source and record.status == "ok" for record in records):
            raise RuntimeError(f"No raw files ingested for {source}")
    raw_dir = project_root / "data" / "raw"
    noise = config.noise.model_copy(update={"noise_download_dir": raw_dir / ESC50_SOURCE})
    config = config.model_copy(update={"noise": noise})
    ensure_training_audio_dataset(
        config,
        project_root,
        include_derived=True,
        recorded_source_dir=raw_dir / RECORDED_SOURCE,
    )
    if config.include_guitarset:
        from musica.data.guitarset import extract_guitarset

        extract_guitarset(
            raw_dir / "guitarset",
            config.resolve_path(project_root, config.dataset_dir) / "guitarset",
            config.target_duration,
        )
    return prepare_data(config, project_root, validated=True)


def run_pipeline(
    config: MusicaConfig,
    project_root: Path = PROJECT_ROOT,
    model_names: tuple[str, ...] = ("cnn", "logreg"),
    *,
    register: bool = True,
    promote: bool = True,
    force_promote: bool = False,
    run_name: str = "pipeline",
    prepare: Callable[..., PreparedData] = prepare_pipeline_data,
    candidates: list[Candidate] | None = None,
    registry: ModelRegistry | None = None,
) -> PipelineResult:
    import mlflow
    from sklearn.metrics import classification_report

    tracking.configure_mlflow()
    logger.info("Pipeline MLOps: tracking={} modeles={}", tracking.tracking_uri(), model_names)
    prepared = prepare(config, project_root=project_root)
    labels = list(prepared.dataset.labels)
    selection_metric = GUITARSET_SELECTION_METRIC if config.include_guitarset else SELECTION_METRIC
    candidates = candidates or build_candidates(model_names, config, project_root)

    results: list[dict[str, Any]] = []
    with mlflow.start_run(run_name=run_name) as parent:
        mlflow.set_tags({"git_commit": git_commit(project_root), "pipeline": run_name})
        mlflow.log_params(
            tracking.flatten_params(
                {
                    "models": list(model_names),
                    "selection_metric": selection_metric,
                    "n_classes": len(labels),
                    "train_size": len(prepared.y_train),
                    "val_size": len(prepared.y_val),
                    "test_size": len(prepared.y_test),
                    "dataset_digest": prepared.dataset.digest_paths(prepared.dataset.audio_paths),
                }
            )
        )
        mlflow.log_dict({"labels": labels}, "labels.json")
        if prepared.split is not None:
            mlflow.log_dict(
                {
                    name: [str(path.relative_to(project_root, walk_up=True)) for path in paths]
                    for name, paths in vars(prepared.split).items()
                },
                "dataset/split.json",
            )
            ingestion_log = project_root / "data" / "raw" / "ingestion_log.jsonl"
            if ingestion_log.is_file():
                mlflow.log_artifact(str(ingestion_log), artifact_path="dataset")
            if config.include_guitarset:
                guitarset_dir = config.resolve_path(project_root, config.dataset_dir) / "guitarset"
                for name in ("manifest.csv", "dataset.json"):
                    mlflow.log_artifact(
                        str(guitarset_dir / name), artifact_path="dataset/guitarset"
                    )

        for candidate in candidates:
            with mlflow.start_run(run_name=candidate.name, nested=True) as child:
                log_event(
                    "training", "train_started", candidate=candidate.name, run_id=child.info.run_id
                )
                fitted = candidate.fit(prepared)
                log_event(
                    "training", "train_finished", candidate=candidate.name, run_id=child.info.run_id
                )
                mlflow.log_dict({"labels": labels}, "labels.json")
                mlflow.set_tag("model_name", fitted.name)
                mlflow.set_tag("flavor", fitted.flavor)
                mlflow.log_params(tracking.flatten_params(fitted.params))
                metrics = evaluate_candidate(fitted, prepared)
                mlflow.log_metrics(metrics)
                log_event(
                    "evaluation", "evaluation_finished", candidate=candidate.name, metrics=metrics
                )
                y_pred = np.argmax(fitted.predict_proba(prepared.x_test), axis=1)
                tracking.log_text_artifacts(
                    {
                        "classification_report.txt": classification_report(
                            prepared.y_test,
                            y_pred,
                            labels=range(len(labels)),
                            target_names=labels,
                            zero_division=0,
                        ),
                        "confusion_matrix.csv": tracking.confusion_matrix_csv(
                            prepared.y_test, y_pred, labels
                        ),
                    }
                )
                for path in fitted.artifacts.values():
                    mlflow.log_artifact(str(path), artifact_path="training")
                model_uri = tracking.log_model(fitted, prepared.x_val[:5])
                logger.info("{}: {}", fitted.name, {k: round(v, 4) for k, v in metrics.items()})
                results.append(
                    {
                        "name": fitted.name,
                        "run_id": child.info.run_id,
                        "model_uri": model_uri,
                        "metrics": metrics,
                    }
                )

        best = dict(select_best(results, metric=selection_metric))
        mlflow.set_tag("best_model", best["name"])
        mlflow.log_dict({r["name"]: r["metrics"] for r in results}, "comparison.json")

        version, promoted = None, False
        if register:
            if registry is None:
                registry = (
                    ModelRegistry(name=GUITARSET_MODEL_NAME)
                    if config.include_guitarset
                    else ModelRegistry()
                )
            champion_value = registry.champion_metric(selection_metric)
            version = registry.register(
                best["model_uri"],
                tags={"model_name": best["name"], "parent_run_id": parent.info.run_id},
            )
            if promote and should_promote(
                best["metrics"][selection_metric], champion_value, force_promote
            ):
                registry.promote(
                    version,
                    reason=f"{run_name}: {selection_metric}={best['metrics'][selection_metric]:.4f}",
                )
                promoted = True
            else:
                logger.warning(
                    "v{} non promu: {}={:.4f} < champion {}",
                    version,
                    selection_metric,
                    best["metrics"][selection_metric],
                    champion_value,
                )
            mlflow.set_tag("registered_version", str(version))

    return PipelineResult(parent.info.run_id, results, best, version, promoted)
