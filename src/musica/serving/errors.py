"""JSON error responses for the Musica API."""

import logging

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from musica.observability.logging import get_request_id, log_event


async def http_error_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": _error_name(exc.status_code),
            "detail": str(exc.detail),
            "request_id": request.headers.get("X-Request-ID") or get_request_id(),
        },
    )


async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    log_event("api", "internal_error", level=logging.ERROR, error_type=type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_error",
            "detail": "Erreur interne du serveur",
            "request_id": request.headers.get("X-Request-ID") or get_request_id(),
        },
    )


def _error_name(status: int) -> str:
    return {
        400: "bad_request",
        413: "payload_too_large",
        415: "unsupported_media_type",
        422: "invalid_input",
        503: "model_unavailable",
    }.get(status, "error" if status < 500 else "internal_error")
