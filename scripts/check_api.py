"""Compatibilité avec la commande initiale du projet."""

from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    run_path(str(Path(__file__).resolve().parents[1] / "src/verifier_api.py"), run_name="__main__")
