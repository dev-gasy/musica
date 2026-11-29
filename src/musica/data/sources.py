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
    if include_remote:
        for noise in DEFAULT_INTERNET_NOISES:
            try:
                records.append(fetch_url(noise.url, ESC50_SOURCE, store, f"{noise.name}.wav", policy))
            except ExtractionError:
                # Already logged and recorded as failed; other sources keep going.
                continue
    logger.info("extraction.end records={}", len(records))
    return records
