"""Tabular, per-clip audio descriptors used to monitor input distributions.

The model consumes a chroma matrix; drift is easier to read on a handful of
interpretable scalars (loudness, brightness, noisiness, mean chroma per pitch
class), so each clip is summarised into one row.
"""

from __future__ import annotations

from typing import Any

import numpy as np

CHROMA_NAMES = [f"chroma_{i:02d}" for i in range(12)]
FEATURE_NAMES = [
    "rms",
    "peak",
    "zero_crossing_rate",
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_rolloff",
    "spectral_flatness",
    *CHROMA_NAMES,
]


def extract_summary_features(audio: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Summarise a mono signal into FEATURE_NAMES scalars."""
    import librosa

    y = np.asarray(audio, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=-1 if y.shape[-1] <= 2 else 0)
    if y.size == 0:
        raise ValueError("Cannot extract features from empty audio")

    features: dict[str, float] = {
        "rms": float(np.sqrt(np.mean(np.square(y, dtype=np.float64)))),
        "peak": float(np.max(np.abs(y))),
        "zero_crossing_rate": float(librosa.feature.zero_crossing_rate(y).mean()),
        "spectral_centroid": float(librosa.feature.spectral_centroid(y=y, sr=sample_rate).mean()),
        "spectral_bandwidth": float(librosa.feature.spectral_bandwidth(y=y, sr=sample_rate).mean()),
        "spectral_rolloff": float(librosa.feature.spectral_rolloff(y=y, sr=sample_rate).mean()),
        "spectral_flatness": float(librosa.feature.spectral_flatness(y=y).mean()),
    }
    chroma = librosa.feature.chroma_stft(y=y, sr=sample_rate).mean(axis=1)
    features.update({name: float(value) for name, value in zip(CHROMA_NAMES, chroma, strict=True)})
    return features


def features_frame(rows: list[dict[str, Any]]) -> Any:
    """Build a pandas DataFrame with FEATURE_NAMES first, extra columns after."""
    import pandas as pd

    frame = pd.DataFrame(rows)
    ordered = [c for c in FEATURE_NAMES if c in frame.columns]
    return frame[ordered + [c for c in frame.columns if c not in ordered]]
