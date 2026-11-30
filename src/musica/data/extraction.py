"""Extraction: fetch real sources with retries and store them as traced raw data.

Every ingested file is copied under ``<raw_dir>/<source>/`` and one JSON line is
appended to ``<raw_dir>/ingestion_log.jsonl`` (source, origin, sha256, size,
timestamp, status, attempts). Failures are logged too, so the raw store is
auditable end to end.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from musica.logging import logger

INGESTION_LOG = "ingestion_log.jsonl"
USER_AGENT = "musica-data-extractor/0.1"

Opener = Callable[[str, float], bytes]


class ExtractionError(RuntimeError):
    """Raised when a source cannot be extracted after all retries."""


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    backoff_seconds: float = 1.0
    backoff_factor: float = 2.0
    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.backoff_seconds < 0 or self.backoff_factor < 1:
            raise ValueError("invalid backoff configuration")

    def delay(self, attempt: int) -> float:
        return self.backoff_seconds * self.backoff_factor ** (attempt - 1)


@dataclass(frozen=True)
class IngestionRecord:
    source: str
    origin: str
    raw_path: str
    sha256: str
    size_bytes: int
    status: str
    attempts: int
    ingested_at: str
    error: str = ""


def default_opener(url: str, timeout: float) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        return response.read()


def is_retryable(error: Exception) -> bool:
    if isinstance(error, HTTPError):
        return error.code >= 500 or error.code == 429
    return isinstance(error, (URLError, TimeoutError, ConnectionError))


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class RawStore:
    """Append-only raw data store with a JSON-lines lineage log."""

    def __init__(self, raw_dir: Path) -> None:
        self.raw_dir = raw_dir
        self.log_path = raw_dir / INGESTION_LOG

    def source_dir(self, source: str) -> Path:
        path = self.raw_dir / source
        path.mkdir(parents=True, exist_ok=True)
        return path

    def record(self, record: IngestionRecord) -> IngestionRecord:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
        return record

    def read_log(self) -> list[IngestionRecord]:
        if not self.log_path.exists():
            return []
        with self.log_path.open(encoding="utf-8") as handle:
            return [IngestionRecord(**json.loads(line)) for line in handle if line.strip()]

    def known_hashes(self, source: str) -> set[str]:
        return {r.sha256 for r in self.read_log() if r.source == source and r.status == "ok"}


def fetch_url(
    url: str,
    source: str,
    store: RawStore,
    filename: str | None = None,
    policy: RetryPolicy = RetryPolicy(),
    opener: Opener = default_opener,
    sleep: Callable[[float], None] = time.sleep,
) -> IngestionRecord:
    """Download ``url`` into the raw store, retrying transient failures."""
    name = filename or Path(url.split("?")[0]).name or sha256_bytes(url.encode())[:12]
    destination = store.source_dir(source) / name
    last_error: Exception | None = None

    for attempt in range(1, policy.max_attempts + 1):
        try:
            logger.info("extraction.fetch source={} url={} attempt={}", source, url, attempt)
            payload = opener(url, policy.timeout_seconds)
            if not payload:
                raise ValueError("empty payload")
            tmp = destination.with_suffix(destination.suffix + ".part")
            tmp.write_bytes(payload)
            tmp.replace(destination)
            record = IngestionRecord(
                source=source,
                origin=url,
                raw_path=str(destination),
                sha256=sha256_bytes(payload),
                size_bytes=len(payload),
                status="ok",
                attempts=attempt,
                ingested_at=utc_now(),
            )
            logger.info(
                "extraction.stored source={} path={} sha256={}", source, destination, record.sha256
            )
            return store.record(record)
        except Exception as error:  # noqa: BLE001 - classified below
            last_error = error
            retryable = is_retryable(error)
            logger.warning(
                "extraction.error source={} url={} attempt={} retryable={} error={}",
                source,
                url,
                attempt,
                retryable,
                error,
            )
            if not retryable or attempt == policy.max_attempts:
                break
            sleep(policy.delay(attempt))

    store.record(
        IngestionRecord(
            source=source,
            origin=url,
            raw_path="",
            sha256="",
            size_bytes=0,
            status="failed",
            attempts=attempt,
            ingested_at=utc_now(),
            error=repr(last_error),
        )
    )
    logger.error("extraction.failed source={} url={} error={}", source, url, last_error)
    raise ExtractionError(f"Could not extract {url}: {last_error}") from last_error


def ingest_local_files(
    files: Iterable[Path],
    source: str,
    store: RawStore,
) -> list[IngestionRecord]:
    """Copy local files (e.g. recorded takes) into the raw store with lineage."""
    records: list[IngestionRecord] = []
    destination_dir = store.source_dir(source)
    for path in sorted(files):
        try:
            if not path.is_file():
                raise FileNotFoundError(path)
            digest = sha256_file(path)
            destination = destination_dir / path.name
            if not destination.exists() or sha256_file(destination) != digest:
                shutil.copy2(path, destination)
            records.append(
                store.record(
                    IngestionRecord(
                        source=source,
                        origin=str(path),
                        raw_path=str(destination),
                        sha256=digest,
                        size_bytes=path.stat().st_size,
                        status="ok",
                        attempts=1,
                        ingested_at=utc_now(),
                    )
                )
            )
        except OSError as error:
            logger.error("extraction.local_error source={} path={} error={}", source, path, error)
            records.append(
                store.record(
                    IngestionRecord(
                        source=source,
                        origin=str(path),
                        raw_path="",
                        sha256="",
                        size_bytes=0,
                        status="failed",
                        attempts=1,
                        ingested_at=utc_now(),
                        error=repr(error),
                    )
                )
            )
    logger.info(
        "extraction.local_done source={} ok={} failed={}",
        source,
        sum(r.status == "ok" for r in records),
        sum(r.status == "failed" for r in records),
    )
    return records
