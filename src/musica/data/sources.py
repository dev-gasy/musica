"""Catalogue of data sources and one-shot extraction into the raw store.

See docs/DATA_SOURCES.md for the full description of each source.
"""

from __future__ import annotations

from pathlib import Path

from musica.augmentation.noise import DEFAULT_INTERNET_NOISES
from musica.data.extraction import (
    ExtractionError,
    IngestionRecord,
    RawStore,
    RetryPolicy,
    fetch_url,
    ingest_local_files,
)
from musica.logging import logger

RECORDED_SOURCE = "recorded_takes"
ESC50_SOURCE = "esc50_noises"


def run_extraction(
    project_root: Path,
    raw_dir: Path = Path("data/raw"),
    policy: RetryPolicy = RetryPolicy(),
    include_remote: bool = True,
) -> list[IngestionRecord]:
    store = RawStore(project_root / raw_dir)
    logger.info("extraction.start raw_dir={}", store.raw_dir)
    records = ingest_local_files(
        (project_root / "assets" / "recorded").glob("*.wav"), RECORDED_SOURCE, store
    )
    for noise in DEFAULT_INTERNET_NOISES:
        filename = f"{noise.name}.wav"
        bundled = project_root / "assets" / "noises" / "internet" / filename
        if bundled.is_file():
            records.extend(ingest_local_files([bundled], ESC50_SOURCE, store))
        elif include_remote:
            try:
                records.append(fetch_url(noise.url, ESC50_SOURCE, store, filename, policy))
            except ExtractionError:
                continue  # The failure is already in the ingestion log.
    logger.info("extraction.end records={}", len(records))
    return records
