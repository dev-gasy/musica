"""MLflow Model Registry helpers: register, promote (alias), rollback.

Aliases are used instead of the deprecated stages:
- ``champion``: version served in production (``models:/musica-chords@champion``);
- ``previous``: former champion, target of a default rollback.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from musica.logging import logger

DEFAULT_MODEL_NAME = os.environ.get("MUSICA_MODEL_NAME", "musica-chords")
GUITARSET_MODEL_NAME = "musica-chords-guitarset"
CHAMPION = "champion"
PREVIOUS = "previous"


@dataclass(frozen=True)
class VersionInfo:
    version: int
    run_id: str
    aliases: tuple[str, ...]
    tags: dict[str, str]


class ModelRegistry:
    def __init__(self, client: Any | None = None, name: str = DEFAULT_MODEL_NAME) -> None:
        if client is None:
            from mlflow import MlflowClient

            client = MlflowClient()
        self.client = client
        self.name = name

    # -- queries -----------------------------------------------------------
    def versions(self) -> list[VersionInfo]:
        found = self.client.search_model_versions(f"name='{self.name}'")
        infos = [
            VersionInfo(
                version=int(v.version),
                run_id=v.run_id,
                aliases=tuple(getattr(v, "aliases", ()) or ()),
                tags=dict(getattr(v, "tags", {}) or {}),
            )
            for v in found
        ]
        return sorted(infos, key=lambda v: v.version)

    def alias_version(self, alias: str) -> int | None:
        try:
            return int(self.client.get_model_version_by_alias(self.name, alias).version)
        except Exception:  # noqa: BLE001 - MlflowException when alias is missing
            return None

    def champion_metric(self, metric: str) -> float | None:
        version = self.alias_version(CHAMPION)
        if version is None:
            return None
        run_id = self.client.get_model_version(self.name, str(version)).run_id
        return self.client.get_run(run_id).data.metrics.get(metric)

    # -- mutations ---------------------------------------------------------
    def register(self, model_uri: str, tags: dict[str, str] | None = None) -> int:
        import mlflow

        mv = mlflow.register_model(model_uri=model_uri, name=self.name, tags=tags)
        logger.info("Modele enregistre: {} v{}", self.name, mv.version)
        return int(mv.version)

    def promote(self, version: int, reason: str = "promotion") -> None:
        current = self.alias_version(CHAMPION)
        if current == version:
            logger.info("v{} est deja champion", version)
            return
        if current is not None:
            self.client.set_registered_model_alias(self.name, PREVIOUS, str(current))
        self.client.set_registered_model_alias(self.name, CHAMPION, str(version))
        self.client.set_model_version_tag(self.name, str(version), "promotion_reason", reason)
        logger.info("Promotion {}: champion v{} -> v{} ({})", self.name, current, version, reason)

    def rollback(self, version: int | None = None) -> int:
        """Point ``champion`` back to ``version`` (default: ``previous`` alias,
        else the highest version below the current champion)."""
        current = self.alias_version(CHAMPION)
        target = version
        if target is None:
            target = self.alias_version(PREVIOUS)
        if target is None and current is not None:
            older = [v.version for v in self.versions() if v.version < current]
            target = max(older) if older else None
        if target is None:
            raise RuntimeError(f"No version to roll back to for model {self.name}")
        if target not in {v.version for v in self.versions()}:
            raise ValueError(f"Version {target} does not exist for model {self.name}")
        if target == current:
            raise ValueError(f"Version {target} is already champion")
        self.promote(target, reason=f"rollback from v{current}")
        return target
