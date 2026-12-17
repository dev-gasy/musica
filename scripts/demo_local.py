"""Start and stop the Musica demo with Docker Compose."""

import argparse
import json
import os
import secrets
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / "configs/mlflow.env"
STACK = [
    "docker",
    "compose",
    "--env-file",
    "configs/mlflow.env",
    "-f",
    "docker-compose.yml",
    "-f",
    "docker/compose/mlflow.yml",
    "-f",
    "docker/compose/demo.yml",
]
MONITOR = [
    "docker",
    "compose",
    "--project-directory",
    ".",
    "-f",
    "docker/compose/monitoring.yml",
    "-f",
    "docker/compose/demo-monitoring.yml",
]
MUSICA = ["uv", "run", "--locked", "--inexact", "--extra", "drift", "musica"]


def prepare_env():
    if ENV_FILE.exists():
        return
    lines = ENV_FILE.with_suffix(".env.example").read_text(encoding="utf-8").splitlines()
    with os.fdopen(
        os.open(ENV_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8"
    ) as stream:
        for line in lines:
            key = line.partition("=")[0]
            if key in {"POSTGRES_PASSWORD", "AWS_SECRET_ACCESS_KEY"}:
                line = f"{key}={secrets.token_hex(20)}"
            print(line, file=stream)


def run(command, *args):
    subprocess.run([*command, *args], cwd=ROOT, check=True)


def wait_for(endpoint, ready):
    url = f"http://127.0.0.1:{endpoint}"
    print(f"Checking {url}", flush=True)
    for _ in range(90):
        try:
            with urlopen(url, timeout=3) as response:
                if ready(response.read().decode()):
                    return
        except (OSError, ValueError):
            pass
        time.sleep(2)
    raise SystemExit(f"Service unavailable after 90 attempts: {url}")


def prepare_reports():
    for scenario in ("none", "combined"):
        if not any((ROOT / "reports/drift").glob(f"drift_{scenario}_*.html")):
            if not any((ROOT / "audio/chords/clean").glob("*/*.wav")):
                run(MUSICA, "setup-env")
            run(MUSICA, "drift", "--scenario", scenario, "--samples", "30")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "stop"], nargs="?", default="start")
    args = parser.parse_args()
    prepare_env()
    os.environ.update(
        MLFLOW_PORT="5001",
        API_PORT="8000",
        MLFLOW_TRACKING_URI="http://mlflow:5000",
        MUSICA_LOCAL_MODEL_PATH="/app/deployment/musica-chords-v1.keras",
    )
    if args.action == "stop":
        run(STACK, "stop")
        run(MONITOR, "stop")
        return
    run(STACK, "up", "-d", "mlflow")
    wait_for("5001/health", lambda body: "OK" in body)
    run(MONITOR, "up", "-d")
    run(STACK, "up", "-d", "api")
    wait_for("8000/health", lambda body: json.loads(body).get("model_loaded") is True)
    prepare_reports()
    run(STACK, "up", "-d", "web", "evidently")
    wait_for("8019/", lambda body: "drift_none_" in body and "drift_combined_" in body)
    wait_for("8018/", lambda body: "Musica" in body)
    wait_for("3000/api/health", lambda body: "database" in body)
    wait_for("3100/ready", lambda body: "ready" in body)
    wait_for("9093/-/ready", lambda body: "OK" in body)
    wait_for(
        "9090/api/v1/query?query=up%7Bjob%3D%22musica-api%22%7D",
        lambda body: any(item["value"][1] == "1" for item in json.loads(body)["data"]["result"]),
    )
    print("Musica demo → http://127.0.0.1:8018/")
    print("Evidently reports → http://127.0.0.1:8019/")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        raise SystemExit(f"File or command not found: {exc.filename}") from exc
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc
