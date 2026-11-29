"""Structured JSON logging.

Every record is one JSON line with: ``timestamp``, ``level``, ``component``,
``event``, ``message``, ``request_id`` and ``context``. Values whose key looks
like a secret are replaced by ``"***"`` before serialisation.
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
import sys
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

_REQUEST_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "musica_request_id", default=None
)

SECRET_KEY_PATTERN = re.compile(
    r"(pass(word|wd)?|secret|token|api[_-]?key|authorization|cookie|credential|private[_-]?key)",
    re.IGNORECASE,
)
REDACTED = "***"
_RESERVED = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


def redact(value: Any, _depth: int = 0) -> Any:
    """Recursively mask values stored under secret-looking keys."""
    if _depth > 6:
        return "<truncated>"
    if isinstance(value, Mapping):
        return {
            str(k): REDACTED if SECRET_KEY_PATTERN.search(str(k)) else redact(v, _depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [redact(v, _depth + 1) for v in value]
    return value


def new_request_id() -> str:
    return uuid.uuid4().hex


def get_request_id() -> str | None:
    return _REQUEST_ID.get()


@contextmanager
def request_id_context(request_id: str | None = None) -> Iterator[str]:
    """Bind a request id to the current context (thread/async task)."""
    rid = request_id or new_request_id()
    token = _REQUEST_ID.set(rid)
    try:
        yield rid
    finally:
        _REQUEST_ID.reset(token)


class JsonFormatter(logging.Formatter):
    def __init__(self, service: str = "musica") -> None:
        super().__init__()
        self.service = service

    def format(self, record: logging.LogRecord) -> str:
        context: dict[str, Any] = dict(getattr(record, "context", None) or {})
        for key, val in record.__dict__.items():
            if key not in _RESERVED and key not in {"context", "event", "component"}:
                context[key] = val
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "service": self.service,
            "component": getattr(record, "component", None) or record.name,
            "event": getattr(record, "event", None) or "log",
            "message": record.getMessage(),
            "request_id": get_request_id(),
            "context": redact(context),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_json_logging(
    level: str | int = "INFO", stream: Any = None, service: str = "musica"
) -> logging.Handler:
    """Install a JSON handler on the ``musica`` logger tree (idempotent)."""
    root = logging.getLogger("musica")
    for h in list(root.handlers):
        if getattr(h, "_musica_json", False):
            root.removeHandler(h)
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(JsonFormatter(service=service))
    handler._musica_json = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.setLevel(level)
    root.propagate = False
    return handler


def get_logger(component: str) -> logging.Logger:
    return logging.getLogger(f"musica.{component}")


def log_event(
    component: str, event: str, message: str = "", level: int = logging.INFO, **context: Any
) -> None:
    """Emit one structured event, e.g. ``log_event("api", "prediction", chord="C")``."""
    get_logger(component).log(
        level,
        message or event,
        extra={"component": component, "event": event, "context": context},
    )
