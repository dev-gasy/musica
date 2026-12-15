"""Local upload page for the monitored Docker API."""

import logging
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

app = FastAPI()
root = Path(__file__).resolve().parent


@app.get("/")
def home():
    return FileResponse(root / "ui" / "upload.html")


@app.get("/example.wav")
def example():
    return FileResponse(root.parent / "examples" / "G_maj.wav")


def track(result):
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri="http://mlflow:5000")
    run = client.create_run("0", run_name="Démo audio")
    run_id = run.info.run_id
    try:
        client.log_metric(run_id, "confidence", result["confidence"])
        client.log_param(run_id, "prediction", result["prediction"])
        client.log_param(run_id, "model_version", result["model"]["version"])
        client.set_tag(run_id, "request_id", result["request_id"])
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id)
    return run_id


@app.post("/predict")
def predict(file: UploadFile):
    if not (file.filename or "").lower().endswith(".wav"):
        raise HTTPException(415, "Choisissez un fichier WAV.")
    if file.size and file.size > 5 * 1024 * 1024:
        raise HTTPException(413, "Le fichier dépasse 5 Mio.")
    try:
        response = httpx.post(
            "http://api:8000/predict",
            files={"file": ("extrait.wav", file.file, "audio/wav")},
            timeout=90,
        )
    except httpx.HTTPError as exc:
        raise HTTPException(502, "API Musica indisponible.") from exc
    if not response.is_success:
        return Response(response.content, response.status_code, media_type="application/json")
    result = response.json()
    try:
        result["run_id"] = track(result)
    except Exception:
        logging.exception("Suivi MLflow indisponible")
    return result
