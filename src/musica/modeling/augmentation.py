"""Training-data augmentation for chord transposition."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from musica.data.guitarset import guitarset_player
from musica.logging import logger
from musica.modeling.constants import QUALITIES, ROOTS


class TranspositionAugmenter:
    def __init__(self, n_notes: int = len(ROOTS), n_qualities: int = len(QUALITIES)) -> None:
        self.n_notes = n_notes
        self.n_qualities = n_qualities

    def augment(
        self,
        x: np.ndarray,
        y: np.ndarray,
        shifts: Iterable[int] = range(12),
    ) -> tuple[np.ndarray, np.ndarray]:
        x_aug = []
        y_aug = []
        shifts = tuple(shifts)
        logger.info("Augmentation par transposition: shifts={}", shifts)

        for shift in shifts:
            x_shifted = np.roll(x, shift=shift, axis=2)
            root = y // self.n_qualities
            quality = y % self.n_qualities
            shifted_root = (root + shift) % self.n_notes
            y_shifted = shifted_root * self.n_qualities + quality
            x_aug.append(x_shifted)
            y_aug.append(y_shifted)

        augmented_x = np.concatenate(x_aug, axis=0)
        augmented_y = np.concatenate(y_aug, axis=0)
        logger.info(
            "Augmentation terminee: {} -> {} exemples",
            x.shape[0],
            augmented_x.shape[0],
        )
        return augmented_x, augmented_y


def balanced_domain_weights(paths: list[Path]) -> np.ndarray | None:
    """Give GuitarSet and synthetic clips equal weight after transposition."""
    guitar = np.array([guitarset_player(path) is not None for path in paths])
    n_real = int(guitar.sum())
    n_total = len(guitar)
    if n_real == 0 or n_real == n_total:
        return None
    weights = np.where(guitar, n_total / (2 * n_real), n_total / (2 * (n_total - n_real)))
    return np.tile(weights.astype(np.float32), len(ROOTS))
