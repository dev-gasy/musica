"""Preparation: build a typed catalog of WAV clips, clean it and validate it.

The catalog is a pandas DataFrame (one row per clip) validated with a Pandera
schema: types, allowed labels, value ranges and uniqueness. Rows with missing or
aberrant values (unreadable file, silence, clipping, abnormal duration) are
removed *before* validation and reported, never silently kept.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:  # pandera >= 0.24 exposes the pandas backend here
    import pandera.pandas as pa
except ImportError:  # pragma: no cover - older pandera
    import pandera as pa

from musica.audio.manifest import ROOT_ALIASES, SUPPORTED_QUALITIES
from musica.data.guitarset import guitarset_player
from musica.logging import logger

CANONICAL_ROOTS = sorted(set(ROOT_ALIASES.values()))
KINDS = ("clean", "noisy", "realistic", "recorded", "transposed", "guitarset", "other")

_NOISE_SUFFIX = re.compile(r"_noise-.*$")
_REAL_SUFFIX = re.compile(r"_real_v\d+$")
_FROM_PREFIX = re.compile(r"^.*?_from_")


@dataclass(frozen=True)
class QualityThresholds:
    min_duration: float = 0.25
    max_duration: float = 30.0
    min_rms: float = 1e-4  # below = silence
    max_clip_ratio: float = 0.01  # share of samples at |x| >= 0.999
    min_sample_rate: int = 8000


def origin_group(path: Path) -> str:
    """Return the id of the original clip a (possibly augmented) file derives from.

    ``C_maj_take001_noise-rain_snr10`` -> ``C_maj_take001``
    ``C_maj_take001_real_v002``        -> ``C_maj_take001``
    ``D_maj_from_C_maj_take001``       -> ``C_maj_take001``
    Keeping a whole group in a single split prevents data leakage.
    """
    player = guitarset_player(path)
    if player is not None:
        return f"guitarset/{player}/{path.parent.name}"
    stem = path.stem
    stem = _FROM_PREFIX.sub("", stem)
    stem = _NOISE_SUFFIX.sub("", stem)
    stem = _REAL_SUFFIX.sub("", stem)
    return stem


def kind_from_path(path: Path) -> str:
    if guitarset_player(path) is not None:
        return "guitarset"
    if "_from_" in path.stem:
        return "transposed"
    for part in reversed(path.parts[:-1]):
        if part in KINDS:
            return part
    return "other"


def parse_label(path: Path) -> tuple[str | None, str | None]:
    parts = path.stem.split("_")
    if len(parts) < 2:
        return None, None
    root = ROOT_ALIASES.get(parts[0])
    quality = parts[1] if parts[1] in SUPPORTED_QUALITIES else None
    return root, quality


def audio_stats(path: Path) -> dict[str, float]:
    import soundfile as sf

    data, sample_rate = sf.read(path, always_2d=True, dtype="float32")
    mono = data.mean(axis=1) if data.size else np.zeros(1, dtype=np.float32)
    return {
        "sample_rate": int(sample_rate),
        "channels": int(data.shape[1]),
        "duration": float(len(data) / sample_rate) if sample_rate else 0.0,
        "rms": float(np.sqrt(np.mean(mono**2))) if mono.size else 0.0,
        "peak": float(np.max(np.abs(data))) if data.size else 0.0,
        "clip_ratio": float(np.mean(np.abs(data) >= 0.999)) if data.size else 0.0,
    }


StatsReader = Callable[[Path], dict[str, float]]


def build_catalog(paths: Iterable[Path], stats_reader: StatsReader = audio_stats) -> pd.DataFrame:
    rows = []
    for path in sorted(paths):
        root, quality = parse_label(path)
        row: dict[str, object] = {
            "path": str(path),
            "root_note": root,
            "quality": quality,
            "label": f"{root}_{quality}" if root and quality else None,
            "kind": kind_from_path(path),
            "group": origin_group(path),
        }
        try:
            row.update(stats_reader(path))
        except Exception as error:  # noqa: BLE001 - unreadable file = missing values
            logger.warning("preparation.unreadable path={} error={}", path, error)
            row.update(
                {
                    k: np.nan
                    for k in ("sample_rate", "channels", "duration", "rms", "peak", "clip_ratio")
                }
            )
        rows.append(row)
    columns = [
        "path",
        "root_note",
        "quality",
        "label",
        "kind",
        "group",
        "sample_rate",
        "channels",
        "duration",
        "rms",
        "peak",
        "clip_ratio",
    ]
    return pd.DataFrame(rows, columns=columns)


def catalog_schema(thresholds: QualityThresholds = QualityThresholds()) -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            "path": pa.Column(str, unique=True, nullable=False),
            "root_note": pa.Column(str, pa.Check.isin(CANONICAL_ROOTS)),
            "quality": pa.Column(str, pa.Check.isin(sorted(SUPPORTED_QUALITIES))),
            "label": pa.Column(str, pa.Check.str_matches(r"^[A-G]#?_(maj|min|dim)$")),
            "kind": pa.Column(str, pa.Check.isin(KINDS)),
            "group": pa.Column(str, pa.Check.str_length(min_value=1)),
            "sample_rate": pa.Column(int, pa.Check.ge(thresholds.min_sample_rate), coerce=True),
            "channels": pa.Column(int, pa.Check.in_range(1, 8), coerce=True),
            "duration": pa.Column(
                float, pa.Check.in_range(thresholds.min_duration, thresholds.max_duration)
            ),
            "rms": pa.Column(float, pa.Check.ge(thresholds.min_rms)),
            "peak": pa.Column(float, pa.Check.in_range(0.0, 1.0 + 1e-6)),
            "clip_ratio": pa.Column(float, pa.Check.le(thresholds.max_clip_ratio)),
        },
        checks=[
            pa.Check(
                lambda df: df["label"] == df["root_note"] + "_" + df["quality"],
                error="label must equal root_note_quality",
            ),
        ],
        strict=True,
        coerce=False,
    )


@dataclass(frozen=True)
class CleaningReport:
    total: int
    kept: int
    dropped_missing: int
    dropped_outliers: int
    dropped_duplicates: int


def clean_catalog(
    catalog: pd.DataFrame,
    thresholds: QualityThresholds = QualityThresholds(),
) -> tuple[pd.DataFrame, CleaningReport]:
    total = len(catalog)
    df = catalog.dropna().copy()
    dropped_missing = total - len(df)

    before = len(df)
    df = df.drop_duplicates(subset="path")
    dropped_duplicates = before - len(df)

    outlier = (
        (df["duration"] < thresholds.min_duration)
        | (df["duration"] > thresholds.max_duration)
        | (df["rms"] < thresholds.min_rms)
        | (df["clip_ratio"] > thresholds.max_clip_ratio)
        | (df["sample_rate"] < thresholds.min_sample_rate)
    )
    dropped_outliers = int(outlier.sum())
    for path in df.loc[outlier, "path"]:
        logger.warning("preparation.outlier path={}", path)
    df = df.loc[~outlier].reset_index(drop=True)
    df["sample_rate"] = df["sample_rate"].astype(int)
    df["channels"] = df["channels"].astype(int)

    report = CleaningReport(total, len(df), dropped_missing, dropped_outliers, dropped_duplicates)
    logger.info("preparation.cleaned {}", report)
    return df, report


def validate_catalog(
    catalog: pd.DataFrame,
    thresholds: QualityThresholds = QualityThresholds(),
) -> pd.DataFrame:
    """Validate with Pandera; raises ``pandera.errors.SchemaErrors`` listing every failure."""
    validated = catalog_schema(thresholds).validate(catalog, lazy=True)
    logger.info("preparation.validated rows={}", len(validated))
    return validated


def prepare_catalog(
    paths: Iterable[Path],
    thresholds: QualityThresholds = QualityThresholds(),
    stats_reader: StatsReader = audio_stats,
) -> tuple[pd.DataFrame, CleaningReport]:
    catalog = build_catalog(paths, stats_reader=stats_reader)
    cleaned, report = clean_catalog(catalog, thresholds)
    return validate_catalog(cleaned, thresholds), report
