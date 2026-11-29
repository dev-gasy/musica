"""Leakage-safe train/validation/test split.

Augmented clips (noisy, realistic, transposed) derive from an original take. If
a take landed in train and its noisy copy in test, test accuracy would be
inflated: that is data leakage. We therefore split by ``group`` (origin clip),
stratifying on the label of each group, so every derivative of a take stays in
the same split. Recorded takes can optionally be reserved for the test set only
(real-world evaluation). Normalisation statistics must be fit on train only:
``fit_standardizer`` enforces that by taking only the train frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from musica.logging import logger

SPLITS = ("train", "validation", "test")


class DataLeakageError(AssertionError):
    pass


def group_split(
        catalog: pd.DataFrame,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 0,
        recorded_test_only: bool = False,
) -> pd.DataFrame:
    if not 0 < val_ratio + test_ratio < 1:
        raise ValueError("val_ratio + test_ratio must be in (0, 1)")
    df = catalog.copy()
    df["split"] = "train"
    rng = np.random.default_rng(seed)

    pool = df
    if recorded_test_only:
        recorded_groups = set(df.loc[df["kind"] == "recorded", "group"])
        df.loc[df["group"].isin(recorded_groups), "split"] = "test"
        pool = df.loc[~df["group"].isin(recorded_groups)]

    groups = pool.groupby("group")["label"].first()
    for label in sorted(groups.unique()):
        label_groups = sorted(groups[groups == label].index)
        order = [label_groups[i] for i in rng.permutation(len(label_groups))]
        n = len(order)
        n_test = int(round(n * test_ratio)) if not recorded_test_only else 0
        n_val = int(round(n * val_ratio))
        if n >= 3:
            n_val = max(1, n_val)
            n_test = max(1, n_test) if not recorded_test_only else n_test
        test_g = order[:n_test]
        val_g = order[n_test:n_test + n_val]
        df.loc[df["group"].isin(test_g), "split"] = "test"
        df.loc[df["group"].isin(val_g), "split"] = "validation"

    assert_no_leakage(df)
    logger.info("preparation.split {}", df["split"].value_counts().to_dict())
    return df


def assert_no_leakage(df: pd.DataFrame) -> None:
    splits_per_group = df.groupby("group")["split"].nunique()
    leaking = splits_per_group[splits_per_group > 1]
    if not leaking.empty:
        raise DataLeakageError(f"groups present in several splits: {list(leaking.index)[:10]}")
    if df["path"].duplicated().any():
        raise DataLeakageError("duplicate paths across splits")


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


def fit_standardizer(x_train: np.ndarray, eps: float = 1e-8) -> Standardizer:
    """Fit on the TRAIN features only, then apply to val/test."""
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    return Standardizer(mean=mean, std=np.where(std < eps, 1.0, std))
