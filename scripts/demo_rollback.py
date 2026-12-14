"""Vérifier deux modèles et un retour arrière dans un registre MLflow temporaire."""

from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import skops.io
import tensorflow as tf
from fastapi.testclient import TestClient

from musica.mlops.registry import ModelRegistry
from musica.serving.app import create_app
from musica.serving.model_loader import DEFAULT_LABELS
from musica.serving.settings import ServingSettings


def verify(settings: ServingSettings, version: int) -> None:
    with TestClient(create_app(settings=settings)) as api:
        info = api.get("/model").raise_for_status().json()
        wav = Path("examples/G_maj.wav")
        response = api.post("/predict", files={"file": (wav.name, wav.read_bytes(), "audio/wav")})
        result = response.raise_for_status().json()
        for model in (info, result["model"]):
            if model["source"] != "registry" or model["version"] != str(version):
                raise RuntimeError(f"Version inattendue : {model}")
        if result["prediction"] != "G_maj":
            raise RuntimeError("Accord inattendu")
        print(f"GET /model → registre v{version} | POST /predict → G_maj | HTTP 200", flush=True)


def demo(root: Path) -> None:
    uri = f"sqlite:///{root}/demo.db"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    experiment = mlflow.create_experiment("demo", artifact_location=(root / "artifacts").as_uri())
    settings = ServingSettings(
        model_name="demo-musica",
        model_alias="champion",
        tracking_uri=uri,
        local_model_path=root / "absent",
        assistant_model="",
    )
    registry = ModelRegistry(name=settings.model_name)
    for name in ("logreg", "cnn"):
        with mlflow.start_run(experiment_id=experiment, run_name=name):
            mlflow.log_dict({"labels": DEFAULT_LABELS}, "labels.json")
            if name == "logreg":
                model = skops.io.load("deployment/musica-logreg.skops")
                info = mlflow.sklearn.log_model(
                    model, name="model", pip_requirements=["scikit-learn", "skops"]
                )
            else:
                model = tf.keras.models.load_model("deployment/musica-chords-v1.keras")
                info = mlflow.tensorflow.log_model(
                    model, name="model", pip_requirements=["tensorflow"]
                )
            version = registry.register(info.model_uri)
        registry.promote(version)
        print(f"Promotion {name} v{version}", flush=True)
        verify(settings, version)
    if registry.rollback() != 1:
        raise RuntimeError("Retour à la v1 impossible")
    print("Retour arrière", flush=True)
    verify(settings, 1)


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        demo(Path(folder).resolve())
