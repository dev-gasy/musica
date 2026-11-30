"""Per-feature distribution comparison and alert decision."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from musica.logging import logger


@dataclass(frozen=True)
class ColumnDrift:
    column: str
    statistic: float
    p_value: float
    drifted: bool
    reference_mean: float
    current_mean: float


@dataclass
class DriftResult:
    columns: list[ColumnDrift]
    p_value_threshold: float
    share_threshold: float
    evidently: dict[str, Any] | None = field(default=None, repr=False)

    @property
    def drifted_columns(self) -> list[str]:
        return [c.column for c in self.columns if c.drifted]

    @property
    def drift_share(self) -> float:
        return len(self.drifted_columns) / len(self.columns) if self.columns else 0.0

    @property
    def dataset_drift(self) -> bool:
        return bool(self.columns) and self.drift_share >= self.share_threshold

    def summary(self) -> dict[str, Any]:
        return {
            "dataset_drift": self.dataset_drift,
            "drift_share": round(self.drift_share, 4),
            "share_threshold": self.share_threshold,
            "p_value_threshold": self.p_value_threshold,
            "drifted_columns": self.drifted_columns,
            "columns": [asdict(c) for c in self.columns],
        }


def detect_drift(
    reference: Any,
    current: Any,
    *,
    columns: list[str] | None = None,
    p_value_threshold: float = 0.05,
    share_threshold: float = 0.3,
    html_path: Path | None = None,
    use_evidently: bool = True,
) -> DriftResult:
    """Compare two DataFrames column by column.

    The per-column decision uses a two-sample Kolmogorov-Smirnov test
    (deterministic and dependency-light, so it works in tests and CI). When
    Evidently is installed, its DataDriftPreset report is also computed and
    saved as HTML for visual inspection.
    """
    from scipy.stats import ks_2samp

    if not 0 < share_threshold <= 1:
        raise ValueError("share_threshold must be in (0, 1]")
    columns = columns or [
        c
        for c in reference.columns
        if c in current.columns and np.issubdtype(reference[c].dtype, np.number)
    ]
    results = []
    for column in columns:
        ref = reference[column].to_numpy(dtype=float)
        cur = current[column].to_numpy(dtype=float)
        stat, p_value = ks_2samp(ref, cur)
        results.append(
            ColumnDrift(
                column=column,
                statistic=float(stat),
                p_value=float(p_value),
                drifted=bool(p_value < p_value_threshold),
                reference_mean=float(np.mean(ref)),
                current_mean=float(np.mean(cur)),
            )
        )

    evidently = None
    if use_evidently:
        evidently = run_evidently(reference[columns], current[columns], html_path)
    return DriftResult(results, p_value_threshold, share_threshold, evidently)


def run_evidently(reference: Any, current: Any, html_path: Path | None) -> dict[str, Any] | None:
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError:
        logger.warning("Evidently non installe (uv sync --extra drift): rapport KS seul")
        return None

    snapshot = Report([DataDriftPreset()]).run(current, reference)
    if html_path is not None:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_path))
        logger.info("Rapport Evidently ecrit: {}", html_path)
    return snapshot.dict()
