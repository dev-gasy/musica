from urllib.error import HTTPError, URLError

import pytest

from musica.data.extraction import (
    ExtractionError,
    RawStore,
    RetryPolicy,
    fetch_url,
    ingest_local_files,
    sha256_bytes,
)

FAST = RetryPolicy(max_attempts=3, backoff_seconds=0.0)


def test_fetch_stores_payload_and_logs(tmp_path):
    store = RawStore(tmp_path)
    record = fetch_url("https://x/a.wav", "src", store, policy=FAST, opener=lambda u, t: b"abc")
    assert record.status == "ok" and record.attempts == 1
    assert (tmp_path / "src" / "a.wav").read_bytes() == b"abc"
    assert record.sha256 == sha256_bytes(b"abc")
    assert store.read_log() == [record]


def test_fetch_retries_transient_errors(tmp_path):
    calls, delays = [], []

    def flaky(url, timeout):
        calls.append(url)
        if len(calls) < 3:
            raise URLError("down")
        return b"ok"

    record = fetch_url(
        "https://x/a.wav",
        "src",
        RawStore(tmp_path),
        policy=RetryPolicy(3, 1.0, 2.0),
        opener=flaky,
        sleep=delays.append,
    )
    assert record.attempts == 3
    assert delays == [1.0, 2.0]


def test_fetch_gives_up_and_logs_failure(tmp_path):
    store = RawStore(tmp_path)

    def down(url, timeout):
        raise URLError("down")

    with pytest.raises(ExtractionError):
        fetch_url("https://x/a.wav", "src", store, policy=FAST, opener=down, sleep=lambda s: None)
    [log] = store.read_log()
    assert log.status == "failed" and log.attempts == 3


def test_fetch_does_not_retry_client_errors(tmp_path):
    calls = []

    def forbidden(url, timeout):
        calls.append(url)
        raise HTTPError(url, 403, "Forbidden", None, None)

    with pytest.raises(ExtractionError):
        fetch_url("https://x/a.wav", "src", RawStore(tmp_path), policy=FAST, opener=forbidden)
    assert len(calls) == 1


def test_fetch_rejects_empty_payload(tmp_path):
    with pytest.raises(ExtractionError):
        fetch_url(
            "https://x/a.wav", "src", RawStore(tmp_path), policy=FAST, opener=lambda u, t: b""
        )


def test_retry_policy_validation():
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)


def test_ingest_local_files_copies_and_records(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    (src / "C_maj_take001.wav").write_bytes(b"wav")
    store = RawStore(tmp_path / "raw")
    records = ingest_local_files([src / "C_maj_take001.wav", src / "missing.wav"], "rec", store)
    statuses = sorted(r.status for r in records)
    assert statuses == ["failed", "ok"]
    assert (tmp_path / "raw" / "rec" / "C_maj_take001.wav").read_bytes() == b"wav"
    assert store.known_hashes("rec") == {sha256_bytes(b"wav")}
