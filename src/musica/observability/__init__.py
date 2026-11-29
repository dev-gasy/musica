"""Observability: structured JSON logging + Prometheus metrics for musica."""

from musica.observability.logging import (
    JsonFormatter,
    configure_json_logging,
    get_logger,
    get_request_id,
    log_event,
    redact,
    request_id_context,
)
from musica.observability.metrics import (
    MetricsRegistry,
    get_metrics,
    instrument,
    record_prediction,
    set_model_info,
)

__all__ = [
    "JsonFormatter",
    "MetricsRegistry",
    "configure_json_logging",
    "get_logger",
    "get_metrics",
    "get_request_id",
    "instrument",
    "log_event",
    "record_prediction",
    "redact",
    "request_id_context",
    "set_model_info",
]
