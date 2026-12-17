"""Replay the RAG benchmark against the configured local Ollama model."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

from fastapi.testclient import TestClient

from musica.serving.app import create_app
from musica.serving.model_loader import ModelLoadError
from musica.serving.settings import ServingSettings

CASES_FILE = Path(__file__).resolve().parents[1] / "examples/rag/questions.fr.json"
CASES = json.loads(CASES_FILE.read_text(encoding="utf-8"))


def no_chord_model(_: ServingSettings) -> None:
    raise ModelLoadError("The RAG benchmark does not use the audio model")


def main() -> int:
    settings = ServingSettings()
    if not settings.assistant_model:
        raise SystemExit("Set MUSICA_ASSISTANT_MODEL to evaluate Ollama.")
    passed = 0
    with TestClient(create_app(settings, model_factory=no_chord_model)) as client:
        for case in CASES:
            question, expected, fragment = case["question"], case["sources"], case["fragment"]
            start = perf_counter()
            response = client.post("/assistant", json={"question": question})
            response.raise_for_status()
            elapsed = perf_counter() - start
            data = response.json()
            ids = [source["id"] for source in data["sources"]]
            mode = "rag" if expected else "abstention"
            cited_text = "\n\n".join(
                f"{source['excerpt']} [{source['id']}]" for source in data["sources"]
            )
            ok = (
                data["mode"] == mode
                and ids == expected
                and fragment in data["answer"]
                and (not expected or data["answer"] == cited_text)
            )
            passed += ok
            print(
                f"{'OK' if ok else 'FAIL'} | {elapsed:.3f} s | {data['mode']} | {ids} | {question}"
            )
    print(f"{passed}/{len(CASES)} scenarios passed")
    return int(passed != len(CASES))


if __name__ == "__main__":
    raise SystemExit(main())
