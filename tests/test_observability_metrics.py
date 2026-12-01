import json
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

pytest.importorskip("prometheus_client")

from prometheus_client import CollectorRegistry  # noqa: E402

from musica.observability.metrics import (  # noqa: E402
    MetricsRegistry,
    instrument,
    record_prediction,
    set_model_info,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def metrics():
    return MetricsRegistry(CollectorRegistry())


def _value(m, name, labels=None):
    return m.registry.get_sample_value(name, labels or {})


def test_record_prediction_updates_distributions(metrics):
    record_prediction(
        "C:maj",
        confidence=0.9,
        model_version="3",
        audio_duration_s=2.0,
        audio_rms=0.05,
        features={"chroma": 0.3},
        metrics=metrics,
    )
    assert (
        _value(metrics, "musica_predictions_total", {"model_version": "3", "label": "C:maj"}) == 1
    )
    assert _value(metrics, "musica_prediction_confidence_count", {"model_version": "3"}) == 1
    assert _value(metrics, "musica_input_audio_duration_seconds_sum") == 2.0
    assert _value(metrics, "musica_input_feature_mean_count", {"feature": "chroma"}) == 1


def test_set_model_info(metrics):
    set_model_info("chord-cnn", "7", stage="Production", metrics=metrics)
    assert (
        _value(
            metrics,
            "musica_model_info",
            {"name": "chord-cnn", "version": "7", "stage": "Production"},
        )
        == 1
    )
    assert (
        _value(metrics, "musica_model_loaded", {"model_name": "chord-cnn", "model_version": "7"})
        == 1
    )


def test_instrument_fastapi(metrics):
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    app = fastapi.FastAPI()

    @app.get("/items/{item_id}")
    def item(item_id: int):
        return {"id": item_id}

    @app.get("/boom")
    def boom():
        raise RuntimeError("fail")

    instrument(app, metrics=metrics)
    client = TestClient(app, raise_server_exceptions=False)

    r = client.get("/items/1", headers={"x-request-id": "abc123"})
    assert r.status_code == 200
    assert r.headers["x-request-id"] == "abc123"
    assert client.get("/items/2").headers["x-request-id"]
    assert client.get("/boom").status_code == 500

    labels = {"method": "GET", "route": "/items/{item_id}", "status": "200"}
    assert _value(metrics, "musica_http_requests_total", labels) == 2
    assert (
        _value(
            metrics,
            "musica_http_request_duration_seconds_count",
            {"method": "GET", "route": "/items/{item_id}"},
        )
        == 2
    )
    assert (
        _value(metrics, "musica_http_errors_total", {"route": "/boom", "kind": "RuntimeError"}) == 1
    )

    body = client.get("/metrics").text
    assert "musica_http_requests_total" in body
    # /metrics itself is not counted
    assert 'route="/metrics"' not in body


@pytest.mark.parametrize(
    "path", sorted((ROOT / "supervision").rglob("*.yml")) + [ROOT / "docker-compose.monitoring.yml"]
)
def test_monitoring_yaml_is_valid(path):
    assert yaml.safe_load(path.read_text()) is not None


@pytest.mark.parametrize("path", sorted((ROOT / "supervision/grafana/dashboards").glob("*.json")))
def test_dashboards_reference_existing_metrics(path):
    dash = json.loads(path.read_text())
    assert dash["uid"] and dash["panels"]
    exprs = [t["expr"] for p in dash["panels"] for t in p["targets"]]
    assert all(exprs)


def test_alert_rules_shape():
    rules = yaml.safe_load((ROOT / "supervision/prometheus/alerts.yml").read_text())
    names = {r["alert"] for g in rules["groups"] for r in g["rules"]}
    assert {"MusicaApiDown", "MusicaHighErrorRate", "MusicaDataDrift"} <= names
