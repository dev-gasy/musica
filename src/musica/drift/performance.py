"""Model performance on drifted labelled data and drift-type classification."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class PerformanceDrift:
    reference_accuracy: float
    current_accuracy: float
    accuracy_drop: float
    max_accuracy_drop: float

    @property
    def degraded(self) -> bool:
        return self.accuracy_drop > self.max_accuracy_drop

    def as_dict(self) -> dict[str, object]:
        return {**asdict(self), "degraded": self.degraded}


def compare_performance(
        y_ref: np.ndarray,
        pred_ref: np.ndarray,
        y_cur: np.ndarray,
        pred_cur: np.ndarray,
        max_accuracy_drop: float = 0.1,
) -> PerformanceDrift:
    ref_acc = float(np.mean(np.asarray(y_ref) == np.asarray(pred_ref)))
    cur_acc = float(np.mean(np.asarray(y_cur) == np.asarray(pred_cur)))
    return PerformanceDrift(ref_acc, cur_acc, ref_acc - cur_acc, max_accuracy_drop)


def classify_drift(
        data_drift: bool,
        performance: PerformanceDrift | None,
        label_shift: bool = False,
) -> list[str]:
    """Name the drift kinds observed.

    - data_drift: P(X) moved (input feature distributions differ).
    - concept_drift: P(y|X) moved: the input->label relation changed
      (e.g. pitch shifted audio relabelled to the new root, or performance
      drops while inputs look unchanged).
    - performance_drift: accuracy fell beyond the tolerated drop.
    """
    kinds = []
    if data_drift:
        kinds.append("data_drift")
    degraded = performance is not None and performance.degraded
    if label_shift or (degraded and not data_drift):
        kinds.append("concept_drift")
    if degraded:
        kinds.append("performance_drift")
    return kinds or ["no_drift"]
