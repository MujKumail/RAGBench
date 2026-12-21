"""Consistent JSON error responses.

Every error the API returns has the shape {"error": {"code": ..., "message": ...}}.
Unexpected exceptions are logged with their traceback but never shown to the client.
"""

import logging

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.exceptions import AppError
from app.core.responses import UTF8JSONResponse
from app.embeddings.registry import UnknownModelError
from app.embeddings.service import ModelLoadError

logger = logging.getLogger(__name__)


def error_body(code: str, message: str, details: object | None = None) -> dict:
    body: dict = {"error": {"code": code, "message": message}}
    if details is not None:
        body["error"]["details"] = details
    return body


def _internal_error_response() -> JSONResponse:
    return UTF8JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=error_body("internal_error", "An internal error occurred"),
    )


class CatchUnhandledErrorsMiddleware:
    """Turn unexpected exceptions into the generic JSON 500 *inside* the CORS middleware.

    Starlette runs the app-level Exception handler outside all user middleware, so its 500
    responses carry no CORS headers; a browser then hides them and the UI wrongly reports
    that the API is unreachable. Add this middleware before CORSMiddleware so CORS wraps it.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def send_tracking(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, send_tracking)
        except Exception:
            if started:  # too late to send a different response
                raise
            logger.exception("Unhandled error on %s %s", scope.get("method"), scope.get("path"))
            await _internal_error_response()(scope, receive, send)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def app_error(_: Request, exc: AppError) -> JSONResponse:
        return UTF8JSONResponse(
            status_code=exc.status_code, content=error_body(exc.code, exc.message, exc.details)
        )

    @app.exception_handler(UnknownModelError)
    async def unknown_model(_: Request, exc: UnknownModelError) -> JSONResponse:
        return UTF8JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=error_body("invalid_input", str(exc)),
        )

    @app.exception_handler(ModelLoadError)
    async def model_load_error(_: Request, exc: ModelLoadError) -> JSONResponse:
        logger.error("Model load failed: %s", exc, exc_info=exc.__cause__)
        return UTF8JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=error_body(
                "model_unavailable",
                f"{exc}. Check the internet connection for the first download.",
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return UTF8JSONResponse(
            status_code=exc.status_code,
            content=error_body("http_error", str(exc.detail)),
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Keep only the location and message of each problem, not the raw input.
        details = [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]
        return UTF8JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=error_body("validation_error", "Request validation failed", details),
        )

    @app.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        # Fallback only: CatchUnhandledErrorsMiddleware normally handles these first.
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return _internal_error_response()
