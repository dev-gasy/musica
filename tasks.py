"""Musica task runner. Usage: python tasks.py help"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BIN = ROOT / ".venv" / ("Scripts" if os.name == "nt" else "bin")
PY = str(BIN / ("python.exe" if os.name == "nt" else "python"))
MUSICA = str(BIN / ("musica.exe" if os.name == "nt" else "musica"))
MLOPS = [PY, "-m", "musica.mlops.cli"]
DEMO = [sys.executable, "scripts/demo_local.py"]

TASKS = {
    "install": (
        "Set up .venv with uv",
        [
            "uv",
            "sync",
            "--locked",
            "--extra",
            "dev",
            "--extra",
            "serving",
            "--extra",
            "monitoring",
            "--extra",
            "drift",
        ],
    ),
    "demo": ("Start the Docker services", [*DEMO, "start"]),
    "stop": ("Stop the Docker services", [*DEMO, "stop"]),
    "data": ("Prepare audio files", [MUSICA, "setup-env"]),
    "fetch-guitarset": (
        "Download and verify GuitarSet archives",
        [PY, "scripts/fetch_guitarset.py"],
    ),
    "manifest": ("Build the audio manifest", [MUSICA, "build-manifest"]),
    "train": ("Compare and register models", [*MLOPS, "pipeline"]),
    "registry": ("List model versions and aliases", [*MLOPS, "versions"]),
    "promote": ("Set the champion alias", [*MLOPS, "promote"]),
    "retrain": ("Retrain the models", [*MLOPS, "retrain"]),
    "rollback": ("Restore a previous model version", [*MLOPS, "rollback"]),
    "api": (
        "Serve the local model on port 8000",
        [PY, "-m", "uvicorn", "musica.serving.app:get_app", "--factory", "--port", "8000"],
    ),
    "check-api": (
        "Test one prediction or all four examples with --verify",
        [PY, "scripts/check_api.py"],
    ),
    "drift": ("Generate an Evidently report", [MUSICA, "drift"]),
    "guide": (
        "Start the interactive guide on port 8017",
        [PY, "-m", "uvicorn", "demo.app:app", "--port", "8017"],
    ),
    "tests": ("Run the test suite", [PY, "-m", "pytest"]),
    "coverage": (
        "Measure test coverage",
        [PY, "-m", "coverage", "run", "-m", "pytest"],
    ),
}


def run_task(name, *args):
    description, command = TASKS[name]
    if command[0] in (PY, MUSICA) and not Path(command[0]).exists():
        raise SystemExit("Run python tasks.py install first.")
    print(f"\n=== {description} ===", flush=True)
    subprocess.run([*command, *args], cwd=ROOT, check=True)


def pipeline(*args):
    """Prepare data, train models and list registered versions."""
    run_task("data")
    run_task("train", *args)
    run_task("registry")


def main(args):
    name, *options = args or ["help"]
    if name in ("help", "-h", "--help"):
        print(__doc__)
        print(f"  {'pipeline':18} {pipeline.__doc__}")
        for key, (description, _) in TASKS.items():
            print(f"  {key:18} {description}")
    elif name == "pipeline":
        pipeline(*options)
    elif name in TASKS:
        run_task(name, *options)
        if name == "coverage":
            subprocess.run([PY, "-m", "coverage", "report"], cwd=ROOT, check=True)
    else:
        raise SystemExit(f"Unknown task: {name}. See python tasks.py help.")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc
    except FileNotFoundError as exc:
        raise SystemExit(f"Command not found: {exc.filename}") from exc
    except KeyboardInterrupt:
        raise SystemExit(130) from None
