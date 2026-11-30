"""Dataset discovery, labels, and deterministic splits."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from musica.config import MusicaConfig
from musica.data.extraction import sha256_file
from musica.data.guitarset import PLAYER_SPLIT, guitarset_player
from musica.logging import logger
from musica.modeling.constants import NOTE_ALIASES
from musica.modeling.utils import label_sort_key, stable_digest


@dataclass(frozen=True)
class DatasetSplit:
    train_paths: list[Path]
    val_paths: list[Path]
    test_paths: list[Path]


class ChordDataset:
    def __init__(self, config: MusicaConfig, project_root: Path | None = None) -> None:
        self.config = config
        self.project_root = Path.cwd() if project_root is None else project_root
        self.dataset_dir = config.resolve_path(self.project_root, config.dataset_dir)
        self.audio_paths: list[Path] = []
        self.labels: list[str] = []
        self.label_to_index: dict[str, int] = {}

    def discover(self) -> ChordDataset:
        logger.info("Recherche des fichiers WAV dans {}", self.dataset_dir)
        self.audio_paths = sorted(self.dataset_dir.glob("**/*.wav"))
        if not self.config.include_guitarset:
            self.audio_paths = [path for path in self.audio_paths if guitarset_player(path) is None]
        if not self.audio_paths:
            raise FileNotFoundError(f"No WAV files found under {self.dataset_dir}")
        self.labels = sorted(
            {self.label_from_path(path) for path in self.audio_paths},
            key=label_sort_key,
        )
        self.label_to_index = {label: index for index, label in enumerate(self.labels)}
        logger.info(
            "Dataset decouvert: {} fichiers audio, {} classes",
            len(self.audio_paths),
            len(self.labels),
        )
        return self

    def split(self) -> DatasetSplit:
        if self.config.include_guitarset:
            return self.validated_split()
        if not self.audio_paths:
            self.discover()

        logger.info(
            "Creation du split stratifie: val_ratio={}, test_ratio={}, seed={}",
            self.config.val_ratio,
            self.config.test_ratio,
            self.config.seed,
        )
        rng = np.random.default_rng(self.config.seed)
        train_paths: list[Path] = []
        val_paths: list[Path] = []
        test_paths: list[Path] = []

        for label in self.labels:
            class_paths = [path for path in self.audio_paths if self.label_from_path(path) == label]
            indices = rng.permutation(len(class_paths))
            n_test = max(1, int(round(len(class_paths) * self.config.test_ratio)))
            n_val = max(1, int(round(len(class_paths) * self.config.val_ratio)))

            test_paths.extend(class_paths[int(index)] for index in indices[:n_test])
            val_paths.extend(class_paths[int(index)] for index in indices[n_test : n_test + n_val])
            train_paths.extend(class_paths[int(index)] for index in indices[n_test + n_val :])

        rng.shuffle(train_paths)
        rng.shuffle(val_paths)
        rng.shuffle(test_paths)
        logger.info(
            "Split pret: train={}, validation={}, test={}",
            len(train_paths),
            len(val_paths),
            len(test_paths),
        )
        return DatasetSplit(train_paths, val_paths, test_paths)

    def validated_split(self) -> DatasetSplit:
        from musica.data.splitting import assert_no_leakage, group_split
        from musica.data.validation import prepare_catalog

        if not self.audio_paths:
            self.discover()
        catalog, _ = prepare_catalog(self.audio_paths)
        real = catalog.loc[catalog["kind"] == "guitarset"].copy()
        assigned = group_split(
            catalog.loc[catalog["kind"] != "guitarset"],
            self.config.val_ratio,
            self.config.test_ratio,
            self.config.seed,
            recorded_test_only=True,
        )
        if self.config.include_guitarset:
            import pandas as pd

            players = real["path"].map(lambda path: guitarset_player(Path(path)))
            if set(players) != set(PLAYER_SPLIT):
                raise ValueError(
                    "GuitarSet must cover the six designated guitarists after validation."
                )
            real["split"] = players.map(PLAYER_SPLIT)
            assigned.loc[assigned["split"] == "validation", "split"] = "train"
            assigned = pd.concat([assigned, real], ignore_index=True)
            assert_no_leakage(assigned)
        self.audio_paths = [Path(path) for path in assigned["path"]]
        self.labels = sorted(
            {self.label_from_path(path) for path in self.audio_paths}, key=label_sort_key
        )
        self.label_to_index = {label: index for index, label in enumerate(self.labels)}
        paths = {
            name: [Path(path) for path in assigned.loc[assigned["split"] == name, "path"]]
            for name in ("train", "validation", "test")
        }
        if not all(paths.values()):
            raise ValueError("The validated dataset must contain train, validation and test clips.")
        if {self.label_from_path(path) for path in paths["train"]} != set(self.labels):
            raise ValueError("Each validated chord class must have at least one training clip.")
        return DatasetSplit(paths["train"], paths["validation"], paths["test"])

    @staticmethod
    def label_from_path(path: Path) -> str:
        note, quality = path.stem.split("_")[:2]
        note = NOTE_ALIASES.get(note, note)
        return f"{note}_{quality}"

    def digest_paths(self, paths: Iterable[Path]) -> str:
        payload = []
        for path in sorted(paths):
            payload.append(
                {
                    "path": str(path.relative_to(self.project_root, walk_up=True)),
                    "sha256": sha256_file(path),
                }
            )
        return stable_digest(payload)
