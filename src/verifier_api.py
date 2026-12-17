"""Tester le modèle Musica sur les exemples fournis."""

import argparse
import time
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="Vérifier les quatre accords du CNN livré"
    )
    args = parser.parse_args()
    examples = Path(__file__).resolve().parents[1] / "examples"
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=90) as client:
        for _ in range(60):
            try:
                health = client.get("/health", timeout=5).raise_for_status().json()
                if health.get("model_loaded") and health.get("model", {}).get("version"):
                    print(health)
                    break
            except httpx.HTTPError:
                pass
            time.sleep(2)
        else:
            raise SystemExit("Le service n’a pas chargé de modèle.")
        for label in ["G_maj", "G_min", "E_maj", "E_dim"] if args.verify else ["G_maj"]:
            path = examples / f"{label}.wav"
            files = {"file": (path.name, path.read_bytes(), "audio/wav")}
            result = client.post("/predict", files=files).raise_for_status().json()
            print(result)
            if args.verify and (
                result["prediction"] != label
                or not result["model"]["version"]
                or "top_k" in result
                or not 0 <= result["confidence"] <= 1
            ):
                raise SystemExit(f"Réponse inattendue pour {label}")


if __name__ == "__main__":
    main()
