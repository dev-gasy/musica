"""Audio decoding and feature extraction for uploaded WAV files."""

from __future__ import annotations

import io

import numpy as np


class InvalidAudioError(ValueError):
    """Raised when uploaded bytes cannot be decoded as usable audio."""


def decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    import soundfile as sf

    try:
        audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as exc:  # noqa: BLE001 - libsndfile raises various errors
        raise InvalidAudioError("Fichier audio illisible (WAV attendu)") from exc
    if audio.size == 0:
        raise InvalidAudioError("Fichier audio vide")
    mono = audio.mean(axis=1)
    if not np.isfinite(mono).all():
        raise InvalidAudioError("Echantillons audio non finis")
    return mono, int(sr)


def chroma_features(
        audio: np.ndarray,
        sr: int,
        *,
        sample_rate: int = 22050,
        target_duration: float = 1.5,
        hop_length: int = 512,
        bins_per_octave: int = 12,
        n_chroma: int = 12,
) -> np.ndarray:
    """Same features as ``FeatureExtractor.audio_features`` but from memory."""
    import librosa

    if sr != sample_rate:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
    target = int(target_duration * sample_rate)
    audio = audio[:target]
    audio = np.pad(audio, (0, max(0, target - len(audio))))
    chroma = librosa.feature.chroma_cqt(
        y=audio, sr=sample_rate, hop_length=hop_length,
        bins_per_octave=bins_per_octave, n_chroma=n_chroma,
    )
    return chroma.T[..., np.newaxis].astype(np.float32)
