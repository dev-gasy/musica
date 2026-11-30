"""End-to-end with a real (temporary sqlite) MLflow, sklearn-only candidates (no TF)."""

import mlflow
import pytest
from mlflow import MlflowClient

from musica.config import MusicaConfig
from musica.mlops.candidates import LogRegCandidate
from musica.mlops.pipeline import run_pipeline
from musica.mlops.registry import CHAMPION, PREVIOUS, ModelRegistry


class WeakCandidate(LogRegCandidate):
    """Heavily regularised baseline, expected to lose the comparison."""

    name = "logreg_weak"

    def fit(self, prepared):
        fitted = super().fit(prepared)
        fitted.name = self.name
        return fitted


def run(prepared, config, registry, **kwargs):
    return run_pipeline(
        config,
        model_names=("logreg", "logreg_weak"),
        prepare=lambda *a, **k: prepared,
        candidates=[LogRegCandidate(config), WeakCandidate(config, c=1e-4)],
        registry=registry,
        **kwargs,
    )


@pytest.fixture
def registry(mlflow_tmp):
    mlflow.set_tracking_uri(mlflow_tmp)
    return ModelRegistry(MlflowClient(tracking_uri=mlflow_tmp), name="test-chords")


def test_pipeline_logs_compares_registers_and_promotes(prepared, registry):
    config = MusicaConfig()
    result = run(prepared, config, registry)

    assert result.best["name"] == "logreg"
    assert result.registered_version == 1 and result.promoted
    assert registry.alias_version(CHAMPION) == 1

    client = registry.client
    child = client.get_run(result.best["run_id"])
    for key in ("train_accuracy", "val_f1_macro", "test_top3_accuracy", "overfit_gap"):
        assert key in child.data.metrics
    assert child.data.params["model_type"] == "logistic_regression"
    artifacts = {a.path for a in client.list_artifacts(child.info.run_id, "evaluation")}
    assert "evaluation/confusion_matrix.csv" in artifacts
    loaded = mlflow.sklearn.load_model(f"models:/test-chords@{CHAMPION}")
    assert loaded.predict_proba is not None


def test_retrain_then_rollback(prepared, registry):
    config = MusicaConfig()
    run(prepared, config, registry)
    second = run(prepared, config, registry, run_name="retrain")
    assert second.registered_version == 2 and second.promoted  # equal score passes the gate
    assert registry.alias_version(PREVIOUS) == 1

    assert registry.rollback() == 1
    assert registry.alias_version(CHAMPION) == 1


def test_no_promote_keeps_champion(prepared, registry):
    config = MusicaConfig()
    run(prepared, config, registry)
    result = run(prepared, config, registry, promote=False)
    assert result.registered_version == 2 and not result.promoted
    assert registry.alias_version(CHAMPION) == 1
