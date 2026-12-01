"""Endpoint tests for the serving API with a mocked model."""

from __future__ import annotations

import io

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

from musica.serving.app import create_app  # noqa: E402
from musica.serving.model_loader import LoadedModel, ModelLoadError  # noqa: E402
from musica.serving.settings import ServingSettings  # noqa: E402

LABELS = ["C_maj", "C_min", "D_maj"]


class FakeKeras:
    def __init__(self, proba, fail=False):
        self.proba = np.asarray(proba, dtype=np.float32)
        self.fail = fail

    def predict(self, x, verbose=0):
        if self.fail:
            raise RuntimeError("boom")
        return self.proba[np.newaxis, :]


def wav_bytes(seconds: float = 0.5, sr: int = 22050) -> bytes:
    import soundfile as sf

    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    buf = io.BytesIO()
    sf.write(buf, 0.3 * np.sin(2 * np.pi * 261.63 * t), sr, format="WAV")
    return buf.getvalue()


def make_client(proba=(0.1, 0.7, 0.2), fail=False, factory=None, max_bytes=1_000_000):
    settings = ServingSettings(max_upload_bytes=max_bytes, top_k=2)

    def default_factory(_s):
        return LoadedModel(FakeKeras(proba, fail), "musica-chords", "7", "registry", LABELS)

    app = create_app(
        settings,
        model_factory=factory or default_factory,
        feature_fn=lambda audio, sr: np.zeros((65, 12, 1), dtype=np.float32),
    )
    return TestClient(app)


def post(client, data=None, name="a.wav", ctype="audio/wav", **params):
    data = wav_bytes() if data is None else data
    return client.post("/predict", files={"file": (name, data, ctype)}, params=params)


def test_health_ok_exposes_version():
    with make_client() as c:
        r = c.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model"]["version"] == "7"
    assert "X-Request-ID" in r.headers


def test_model_endpoint():
    with make_client() as c:
        r = c.get("/model")
    assert r.json() == {
        "name": "musica-chords",
        "version": "7",
        "source": "registry",
        "n_labels": 3,
    }


def test_predict_success():
    with make_client() as c:
        r = post(c)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["prediction"] == "C_min"
    assert body["confidence"] == pytest.approx(0.7)
    assert [s["label"] for s in body["top_k"]] == ["C_min", "D_maj"]
    assert body["model"]["version"] == "7"


def test_predict_top_k_param():
    with make_client() as c:
        r = post(c, top_k=3)
    assert len(r.json()["top_k"]) == 3


def test_predict_top_k_invalid():
    with make_client() as c:
        assert post(c, top_k=0).status_code == 422


def test_request_id_propagated():
    with make_client() as c:
        r = c.post(
            "/predict",
            files={"file": ("a.wav", wav_bytes(), "audio/wav")},
            headers={"X-Request-ID": "abc"},
        )
    assert r.headers["X-Request-ID"] == "abc" and r.json()["request_id"] == "abc"


def test_missing_file():
    with make_client() as c:
        assert c.post("/predict").status_code == 422


def test_wrong_extension():
    with make_client() as c:
        r = post(c, name="a.mp3")
    assert r.status_code == 415 and r.json()["error"] == "unsupported_media_type"


def test_wrong_content_type():
    with make_client() as c:
        assert post(c, ctype="text/plain").status_code == 415


def test_empty_file():
    with make_client() as c:
        r = post(c, data=b"")
    assert r.status_code == 400


def test_too_large():
    with make_client(max_bytes=100) as c:
        assert post(c).status_code == 413


def test_corrupted_wav():
    with make_client() as c:
        r = post(c, data=b"not a wav file at all")
    assert r.status_code == 422 and r.json()["error"] == "invalid_input"


def test_inference_failure_returns_500():
    with make_client(fail=True) as c:
        r = post(c)
    assert r.status_code == 500 and r.json()["error"] == "internal_error"


def test_inconsistent_model_output():
    with make_client(proba=(0.5, 0.5)) as c:
        assert post(c).status_code == 500


def test_no_model_degraded():
    def failing(_s):
        raise ModelLoadError("nothing")

    with make_client(factory=failing) as c:
        h = c.get("/health").json()
        r = post(c)
        m = c.get("/model")
    assert h["status"] == "degraded" and h["model_loaded"] is False
    assert r.status_code == 503 and r.json()["error"] == "model_unavailable"
    assert m.status_code == 503


def test_loader_falls_back_to_local(monkeypatch, tmp_path):
    from musica.serving import model_loader

    def boom(_s):
        raise RuntimeError("registry down")

    sentinel = LoadedModel(object(), "best_model", "local:best_model.keras", "local", LABELS)
    monkeypatch.setattr(model_loader, "_load_from_registry", boom)
    monkeypatch.setattr(model_loader, "_load_local", lambda _s: sentinel)
    assert model_loader.load_model(ServingSettings()) is sentinel


def test_loader_raises_when_nothing(monkeypatch, tmp_path):
    from musica.serving import model_loader

    monkeypatch.setattr(
        model_loader, "_load_from_registry", lambda _s: (_ for _ in ()).throw(RuntimeError())
    )
    settings = ServingSettings(local_model_path=tmp_path / "missing.keras")
    with pytest.raises(ModelLoadError):
        model_loader.load_model(settings)


def test_decode_wav_stereo_to_mono():
    import soundfile as sf

    from musica.serving.features import decode_wav

    buf = io.BytesIO()
    sf.write(buf, np.zeros((100, 2), dtype=np.float32), 8000, format="WAV")
    audio, sr = decode_wav(buf.getvalue())
    assert audio.shape == (100,) and sr == 8000


def test_prediction_is_exported_to_prometheus(tmp_path):
    import json

    (tmp_path / "drift_combined.json").write_text(
        json.dumps(
            {"alert": True, "data_drift": {"columns": [{"column": "rms", "statistic": 0.8}]}}
        )
    )
    app = create_app(
        ServingSettings(drift_dir=tmp_path),
        model_factory=lambda _: LoadedModel(
            FakeKeras([0.1, 0.7, 0.2]), "musica-chords", "7", "registry", LABELS, 0.9
        ),
        feature_fn=lambda audio, sr: np.zeros((65, 12, 1), dtype=np.float32),
    )
    with TestClient(app) as client:
        assert post(client).status_code == 200
        metrics = client.get("/metrics").text
    assert 'musica_predictions_total{label="C_min",model_version="7"} 1.0' in metrics
    assert 'musica_model_accuracy{model_version="7"} 0.9' in metrics
    assert 'musica_drift_score{feature="rms"} 0.8' in metrics
    assert "musica_drift_alert 1.0" in metrics
