from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from musica.modeling.constants import QUALITIES, ROOTS


def synthetic_split(rng, per_class: int, n_frames: int = 8):
    """Chroma-like features: root + third + fifth energy, transposable by np.roll."""
    intervals = {0: (0, 4, 7), 1: (0, 3, 7), 2: (0, 3, 6)}
    xs, ys = [], []
    for label in range(len(ROOTS) * len(QUALITIES)):
        root, quality = divmod(label, len(QUALITIES))
        base = np.zeros(12, dtype=np.float32)
        for interval in intervals[quality % 3]:
            base[(root + interval) % 12] = 1.0
        for _ in range(per_class):
            x = base[None, :] + 0.05 * rng.standard_normal((n_frames, 12))
            xs.append(x[..., None])
            ys.append(label)
    return np.stack(xs).astype(np.float32), np.array(ys, dtype=np.int64)


@pytest.fixture
def prepared():
    rng = np.random.default_rng(0)
    x_train, y_train = synthetic_split(rng, 1)
    x_val, y_val = synthetic_split(rng, 1)
    x_test, y_test = synthetic_split(rng, 1)
    labels = [f"{r}_{q}" for r in ROOTS for q in QUALITIES]
    dataset = SimpleNamespace(
        labels=labels,
        audio_paths=[Path(f"{label}.wav") for label in labels],
        digest_paths=lambda paths: "digest",
    )
    return SimpleNamespace(
        dataset=dataset,
        split=None,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
    )


@pytest.fixture
def mlflow_tmp(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test-musica")
    monkeypatch.chdir(tmp_path)  # ./mlruns artifacts stay in tmp
    return uri
