"""Prometheus metrics + ``instrument(app)`` for FastAPI/any ASGI app."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    Info,
    generate_latest,
    platform_collector,
    process_collector,
)

from musica.observability.logging import _REQUEST_ID, get_request_id, log_event, new_request_id

REQUEST_ID_HEADER = "x-request-id"
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)


class MetricsRegistry:
    """All musica metrics on a dedicated registry (test-friendly)."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        if registry is None:
            process_collector.ProcessCollector(registry=self.registry)  # CPU / RSS
            platform_collector.PlatformCollector(registry=self.registry)
        r = self.registry
        self.requests = Counter(
            "musica_http_requests_total", "HTTP requests", ["method", "route", "status"], registry=r
        )
        self.latency = Histogram(
            "musica_http_request_duration_seconds",
            "HTTP request latency",
            ["method", "route"],
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.errors = Counter(
            "musica_http_errors_total", "HTTP 5xx / unhandled errors", ["route", "kind"], registry=r
        )
        self.in_progress = Gauge(
            "musica_http_requests_in_progress", "Requests in flight", registry=r
        )
        self.predictions = Counter(
            "musica_predictions_total", "Predictions served", ["model_version", "label"], registry=r
        )
        self.confidence = Histogram(
            "musica_prediction_confidence",
            "Top-1 probability of predictions",
            ["model_version"],
            buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
            registry=r,
        )
        self.input_duration = Histogram(
            "musica_input_audio_duration_seconds",
            "Duration of input audio clips",
            buckets=(0.25, 0.5, 1, 2, 3, 5, 10, 30),
            registry=r,
        )
        self.input_rms = Histogram(
            "musica_input_audio_rms",
            "RMS level of input audio",
            buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0),
            registry=r,
        )
        self.feature_value = Histogram(
            "musica_input_feature_mean",
            "Mean value of named input features",
            ["feature"],
            buckets=(-1, -0.5, -0.1, 0, 0.1, 0.25, 0.5, 0.75, 1, 2, 5),
            registry=r,
        )
        self.model_info = Info("musica_model", "Served model", registry=r)
        self.model_loaded = Gauge(
            "musica_model_loaded",
            "1 if a model is loaded",
            ["model_name", "model_version"],
            registry=r,
        )
        self.accuracy = Gauge(
            "musica_model_accuracy",
            "Accuracy on the labelled test split for the served model",
            ["model_version"],
            registry=r,
        )
        self.drift_score = Gauge(
            "musica_drift_score", "Latest drift score per feature", ["feature"], registry=r
        )

        self.drift_alert = Gauge(
            "musica_drift_alert", "Alert status from the latest drift report", registry=r
        )

    def render(self) -> bytes:
        return generate_latest(self.registry)


_METRICS: MetricsRegistry | None = None


def get_metrics() -> MetricsRegistry:
    global _METRICS
    if _METRICS is None:
        _METRICS = MetricsRegistry()
    return _METRICS


def set_model_info(
    name: str, version: str, stage: str = "", metrics: MetricsRegistry | None = None
) -> None:
    m = metrics or get_metrics()
    m.model_info.info({"name": name, "version": str(version), "stage": stage})
    m.model_loaded.labels(model_name=name, model_version=str(version)).set(1)
    log_event("model", "model_loaded", model_name=name, model_version=str(version), stage=stage)


def record_prediction(
    label: str,
    confidence: float | None = None,
    model_version: str = "unknown",
    audio_duration_s: float | None = None,
    audio_rms: float | None = None,
    features: dict[str, float] | None = None,
    metrics: MetricsRegistry | None = None,
) -> None:
    """Record input/output distribution of one prediction."""
    m = metrics or get_metrics()
    v = str(model_version)
    m.predictions.labels(model_version=v, label=label).inc()
    if confidence is not None:
        m.confidence.labels(model_version=v).observe(float(confidence))
    if audio_duration_s is not None:
        m.input_duration.observe(float(audio_duration_s))
    if audio_rms is not None:
        m.input_rms.observe(float(audio_rms))
    for name, value in (features or {}).items():
        m.feature_value.labels(feature=name).observe(float(value))
    log_event(
        "model",
        "prediction",
        label=label,
        confidence=confidence,
        model_version=v,
        audio_duration_s=audio_duration_s,
    )


def _route_template(scope: dict[str, Any]) -> str:
    route = scope.get("route")
    path = getattr(route, "path", None) or getattr(route, "path_format", None)
    return path or "__unmatched__"


class PrometheusMiddleware:
    """Pure ASGI middleware: metrics, request id propagation, access log."""

    def __init__(
        self,
        app: Any,
        metrics: MetricsRegistry | None = None,
        excluded_paths: Iterable[str] = ("/metrics",),
    ) -> None:
        self.app = app
        self.metrics = metrics or get_metrics()
        self.excluded = set(excluded_paths)

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope.get("path") in self.excluded:
            await self.app(scope, receive, send)
            return

        headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
        rid = headers.get(REQUEST_ID_HEADER) or new_request_id()
        token = _REQUEST_ID.set(rid)
        method = scope.get("method", "GET")
        status = {"code": 500}
        m = self.metrics
        start = time.perf_counter()
        m.in_progress.inc()

        async def send_wrapper(message: dict) -> None:
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                message.setdefault("headers", [])
                message["headers"] = list(message["headers"]) + [
                    (REQUEST_ID_HEADER.encode(), rid.encode())
                ]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as exc:
            route = _route_template(scope)
            m.errors.labels(route=route, kind=type(exc).__name__).inc()
            log_event(
                "api",
                "request_error",
                level=logging.ERROR,
                method=method,
                route=route,
                error_type=type(exc).__name__,
            )
            raise
        finally:
            elapsed = time.perf_counter() - start
            route = _route_template(scope)
            code = status["code"]
            m.in_progress.dec()
            m.requests.labels(method=method, route=route, status=str(code)).inc()
            m.latency.labels(method=method, route=route).observe(elapsed)
            if code >= 500:
                m.errors.labels(route=route, kind="http_5xx").inc()
            log_event(
                "api",
                "http_request",
                level=logging.WARNING if code >= 500 else logging.INFO,
                method=method,
                route=route,
                status=code,
                duration_ms=round(elapsed * 1000, 2),
            )
            _REQUEST_ID.reset(token)


def instrument(
    app: Any,
    metrics: MetricsRegistry | None = None,
    metrics_path: str = "/metrics",
    drift_dir: Path | None = None,
) -> Any:
    """Attach middleware and a ``/metrics`` endpoint to a FastAPI app."""
    m = metrics or get_metrics()
    app.add_middleware(PrometheusMiddleware, metrics=m, excluded_paths=(metrics_path,))

    from starlette.responses import Response

    async def metrics_endpoint() -> Response:
        if drift_dir is not None:
            latest = max(
                drift_dir.glob("drift_*.json"),
                key=lambda path: path.stat().st_mtime_ns,
                default=None,
            )
            if latest is not None:
                try:
                    report = json.loads(latest.read_text(encoding="utf-8"))
                    scores = {
                        row["column"]: float(row["statistic"])
                        for row in report["data_drift"]["columns"]
                    }
                    m.drift_score.clear()
                    for feature, score in scores.items():
                        m.drift_score.labels(feature=feature).set(score)
                    m.drift_alert.set(int(report["alert"]))
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    log_event("monitoring", "drift_report_error", error_type=type(exc).__name__)
            else:
                m.drift_score.clear()
                m.drift_alert.set(0)
        return Response(m.render(), media_type=CONTENT_TYPE_LATEST)

    app.add_api_route(metrics_path, metrics_endpoint, methods=["GET"], include_in_schema=False)
    return app


__all__ = [
    "MetricsRegistry",
    "PrometheusMiddleware",
    "get_metrics",
    "get_request_id",
    "instrument",
    "record_prediction",
    "set_model_info",
]
