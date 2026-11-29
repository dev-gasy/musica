"""Controlled drift simulation, reusing the augmentation primitives."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from musica.augmentation.noise import mix_at_snr
from musica.augmentation.realism import apply_gain, peak_limit


@dataclass(frozen=True)
class DriftScenario:
    """Perturbations applied to every recent clip.

    ``pitch_semitones`` changes the true chord root: it is a *concept* shift
    for the model (same input family, different label mapping) unless the
    labels are transposed accordingly, which ``shifts_labels`` reports.
    """

    name: str
    noise_snr_db: float | None = None
    gain_db: float = 0.0
    pitch_semitones: int = 0
    lowpass_hz: float | None = None

    @property
    def shifts_labels(self) -> bool:
        return self.pitch_semitones % 12 != 0

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


SCENARIOS: dict[str, DriftScenario] = {
    "none": DriftScenario("none"),
    "noise": DriftScenario("noise", noise_snr_db=5.0),
    "gain": DriftScenario("gain", gain_db=-18.0),
    "lowpass": DriftScenario("lowpass", lowpass_hz=1500.0),
    "pitch": DriftScenario("pitch", pitch_semitones=2),
    "combined": DriftScenario("combined", noise_snr_db=10.0, gain_db=-12.0, lowpass_hz=2500.0),
}


def apply_drift(
        audio: np.ndarray,
        sample_rate: int,
        scenario: DriftScenario,
        rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Return a perturbed mono copy of ``audio``."""
    rng = rng or np.random.default_rng(0)
    y = np.asarray(audio, dtype=np.float32).copy()

    if scenario.pitch_semitones:
        from musica.augmentation.transpose import pitch_shift_audio

        y = pitch_shift_audio(y[:, np.newaxis], sample_rate, scenario.pitch_semitones)[:, 0]
    if scenario.lowpass_hz:
        spectrum = np.fft.rfft(y)
        freqs = np.fft.rfftfreq(len(y), 1.0 / sample_rate)
        spectrum[freqs > scenario.lowpass_hz] = 0
        y = np.fft.irfft(spectrum, n=len(y)).astype(np.float32)
    if scenario.noise_snr_db is not None:
        noise = rng.standard_normal(len(y)).astype(np.float32)
        y = mix_at_snr(y, noise, scenario.noise_snr_db)
    if scenario.gain_db:
        y = apply_gain(y, scenario.gain_db)
    return peak_limit(y).astype(np.float32)
