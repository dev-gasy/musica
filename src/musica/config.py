"""Configuration loading and validation for model training."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from musica.config_sections import (
    AtLeastOneInt as AtLeastOneInt,
)
from musica.config_sections import (
    AudioGenerationConfig,
    CallbackConfig,
    DatasetConfig,
    ExampleAudioConfig,
    FeatureConfig,
    GeneralConfig,
    HumanizationConfig,
    ManifestConfig,
    ModelConfig,
    NoiseConfig,
    PredictionConfig,
    RealismConfig,
    TrainingConfig,
    TranspositionConfig,
)
from musica.config_sections import (
    ConfigSection as ConfigSection,
)
from musica.config_sections import (
    LearningRateFactor as LearningRateFactor,
)
from musica.config_sections import (
    MidiProgram as MidiProgram,
)
from musica.config_sections import (
    MidiVelocity as MidiVelocity,
)
from musica.config_sections import (
    NonNegativeFloat as NonNegativeFloat,
)
from musica.config_sections import (
    NonNegativeInt as NonNegativeInt,
)
from musica.config_sections import (
    PositiveFloat as PositiveFloat,
)
from musica.config_sections import (
    SampleRate as SampleRate,
)
from musica.logging import logger

CONFIG_SECTIONS: dict[str, set[str]] = {
    "general": set(GeneralConfig.model_fields),
    "training": set(TrainingConfig.model_fields),
    "features": set(FeatureConfig.model_fields),
    "prediction": set(PredictionConfig.model_fields),
    "dataset": set(DatasetConfig.model_fields),
    "examples": set(ExampleAudioConfig.model_fields),
    "model": {"architecture", "model_architecture"},
    "audio": set(AudioGenerationConfig.model_fields),
    "humanization": set(HumanizationConfig.model_fields),
    "noise": set(NoiseConfig.model_fields),
    "realism": set(RealismConfig.model_fields),
    "transpose": set(TranspositionConfig.model_fields),
    "manifest": set(ManifestConfig.model_fields),
    "callbacks": set(CallbackConfig.model_fields),
}
FIELD_TO_SECTION = {
    field_name: section
    for section, field_names in CONFIG_SECTIONS.items()
    for field_name in field_names
}


class MusicaConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    general: GeneralConfig = Field(default_factory=GeneralConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    prediction: PredictionConfig = Field(default_factory=PredictionConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    examples: ExampleAudioConfig = Field(default_factory=ExampleAudioConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    audio: AudioGenerationConfig = Field(default_factory=AudioGenerationConfig)
    humanization: HumanizationConfig = Field(default_factory=HumanizationConfig)
    noise: NoiseConfig = Field(default_factory=NoiseConfig)
    realism: RealismConfig = Field(default_factory=RealismConfig)
    transpose: TranspositionConfig = Field(default_factory=TranspositionConfig)
    manifest: ManifestConfig = Field(default_factory=ManifestConfig)
    callbacks: CallbackConfig = Field(default_factory=CallbackConfig)

    @model_validator(mode="before")
    @classmethod
    def normalize_sections(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return normalize_config_data(data)
        return data

    @classmethod
    def load(cls, path: Path = Path("musica.toml")) -> MusicaConfig:
        logger.info("Chargement de la configuration: {}", path)
        data = load_toml_file(path)
        config = cls(**data)
        logger.info(
            "Configuration chargee: epochs={}, batch_size={}, lr={}, force_retrain={}",
            config.epochs,
            config.batch_size,
            config.learning_rate,
            config.force_retrain,
        )
        return config

    def __getattr__(self, name: str) -> Any:
        section = FIELD_TO_SECTION.get(name)
        if section is not None:
            return getattr(getattr(self, section), normalized_field_name(name))
        raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")

    def resolve_path(self, project_root: Path, path: Path) -> Path:
        return path if path.is_absolute() else project_root / path


def load_toml_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}

    with path.open("rb") as toml_file:
        return tomllib.load(toml_file)


def normalize_config_data(data: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, dict[str, Any]] = {}
    unknown: list[str] = []

    for key, value in data.items():
        if key in CONFIG_SECTIONS:
            if not isinstance(value, dict):
                unknown.append(key)
                continue
            merge_section(normalized, unknown, key, value)
            continue

        section = FIELD_TO_SECTION.get(key)
        if section is None:
            unknown.append(key)
            continue
        merge_section(normalized, unknown, section, {key: value})

    if unknown:
        raise ValueError(f"Unknown config keys: {', '.join(sorted(unknown))}")
    return normalized


def merge_section(
    normalized: dict[str, dict[str, Any]],
    unknown: list[str],
    section: str,
    values: dict[str, Any],
) -> None:
    section_data = normalized.setdefault(section, {})
    section_fields = CONFIG_SECTIONS[section]
    for key, value in values.items():
        if key not in section_fields:
            unknown.append(f"{section}.{key}")
            continue
        target_key = normalized_field_name(key)
        if target_key in section_data:
            raise ValueError(f"Duplicate config key: {key}")
        section_data[target_key] = value


def normalized_field_name(field_name: str) -> str:
    if field_name == "model_architecture":
        return "architecture"
    return field_name
