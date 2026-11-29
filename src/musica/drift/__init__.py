"""Data / concept / performance drift detection for chord recognition.

Pipeline: reference features (training split) -> recent features (optionally
with a controlled, simulated drift) -> per-feature distribution comparison
(Evidently + KS fallback) -> alert threshold -> HTML/JSON report + event log
-> model evaluation on drifted labelled data.
"""

from __future__ import annotations

from musica.drift.detection import ColumnDrift, DriftResult, detect_drift
from musica.drift.features import FEATURE_NAMES, extract_summary_features, features_frame
from musica.drift.performance import PerformanceDrift, classify_drift, compare_performance
from musica.drift.simulation import SCENARIOS, DriftScenario, apply_drift

__all__ = [
    "FEATURE_NAMES",
    "SCENARIOS",
    "ColumnDrift",
    "DriftResult",
    "DriftScenario",
    "PerformanceDrift",
    "apply_drift",
    "classify_drift",
    "compare_performance",
    "detect_drift",
    "extract_summary_features",
    "features_frame",
]
