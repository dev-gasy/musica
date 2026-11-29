import io
import json
import logging

from musica.observability.logging import (
    configure_json_logging,
    get_request_id,
    log_event,
    redact,
    request_id_context,
)


def _capture():
    buf = io.StringIO()
    handler = configure_json_logging(level=logging.DEBUG, stream=buf)
    return buf, handler


def _lines(buf):
    return [json.loads(line) for line in buf.getvalue().splitlines() if line]


def test_json_record_has_required_fields():
    buf, handler = _capture()
    try:
        log_event("training", "train_started", epochs=3)
    finally:
        logging.getLogger("musica").removeHandler(handler)
    rec = _lines(buf)[-1]
    assert {"timestamp", "level", "component", "event", "context", "request_id"} <= rec.keys()
    assert rec["level"] == "INFO"
    assert rec["component"] == "training"
    assert rec["event"] == "train_started"
    assert rec["context"] == {"epochs": 3}


def test_secrets_are_redacted():
    buf, handler = _capture()
    try:
        log_event("api", "config", api_key="abc", nested={"password": "x", "ok": 1})
    finally:
        logging.getLogger("musica").removeHandler(handler)
    ctx = _lines(buf)[-1]["context"]
    assert ctx["api_key"] == "***"
    assert ctx["nested"] == {"password": "***", "ok": 1}
    assert "abc" not in buf.getvalue()


def test_redact_lists_and_plain_values():
    assert redact([{"token": "t"}, 1]) == [{"token": "***"}, 1]
    assert redact("plain") == "plain"


def test_request_id_context_binds_and_resets():
    assert get_request_id() is None
    buf, handler = _capture()
    try:
        with request_id_context("rid-1") as rid:
            assert rid == "rid-1"
            log_event("api", "x")
    finally:
        logging.getLogger("musica").removeHandler(handler)
    assert get_request_id() is None
    assert _lines(buf)[-1]["request_id"] == "rid-1"


def test_exception_is_serialised():
    buf, handler = _capture()
    try:
        try:
            raise ValueError("boom")
        except ValueError:
            logging.getLogger("musica.api").exception("failed", extra={"event": "error"})
    finally:
        logging.getLogger("musica").removeHandler(handler)
    rec = _lines(buf)[-1]
    assert rec["level"] == "ERROR"
    assert "ValueError: boom" in rec["exception"]
