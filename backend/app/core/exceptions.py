"""Domain exceptions raised by services and turned into JSON errors by core/errors.py.

Services raise these instead of FastAPI's HTTPException, so business logic does not
depend on the web layer. Messages must be safe to show to users.
"""

from typing import Any


class AppError(Exception):
    status_code = 400
    code = "bad_request"

    def __init__(self, message: str, details: Any | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ConflictError(AppError):
    status_code = 409
    code = "conflict"


class PayloadTooLargeError(AppError):
    status_code = 413
    code = "payload_too_large"


class UnsupportedMediaTypeError(AppError):
    status_code = 415
    code = "unsupported_media_type"


class InvalidInputError(AppError):
    status_code = 422
    code = "invalid_input"


class SampleUnavailableError(AppError):
    """The sample project's files could not be fetched or did not match what is expected."""

    status_code = 502
    code = "sample_unavailable"
