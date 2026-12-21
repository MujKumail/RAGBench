"""LLM client: one chat-completion call to Groq with timeouts, retries and rate-limit handling.

The rest of the app depends on the LLMClient protocol, not on Groq, so tests use a fake
client and another provider could be added without touching the RAG logic.

Retry policy:
* 429 rate limit: wait for Groq's `retry-after` (or exponential backoff), but only if the
  wait is short. A long wait (e.g. the daily request quota is used up) fails immediately
  with LLMRateLimitError carrying retry_after, instead of blocking the request.
* Timeouts, connection errors, 5xx: retried with exponential backoff.
* 401/403, unknown model, other 4xx: not retried; retrying cannot fix them.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Protocol

import groq

from app.core.config import get_settings
from app.core.exceptions import AppError

logger = logging.getLogger(__name__)


# ---- errors (AppError subclasses, so the API returns consistent JSON) -----------------


class LLMError(AppError):
    status_code = 502
    code = "llm_error"


class LLMNotConfiguredError(LLMError):
    status_code = 503
    code = "llm_not_configured"


class LLMRateLimitError(LLMError):
    status_code = 429
    code = "llm_rate_limited"

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message, details={"retry_after_seconds": retry_after})
        self.retry_after = retry_after


class LLMRequestError(LLMError):
    """The provider rejected the request (bad model name, invalid parameter, ...)."""

    code = "llm_request_rejected"


class LLMResponseError(LLMError):
    """The provider answered, but the answer is unusable (empty, malformed)."""

    code = "llm_invalid_response"


# ---- client ------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMCompletion:
    text: str
    finish_reason: str | None
    model: str  # model id echoed by the provider
    system_fingerprint: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None
    latency_ms: float  # time of the successful call only
    attempts: int  # 1 = no retries were needed
    cached: bool = False  # served from the LLM cache (no provider call was made)


class LLMClient(Protocol):
    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float,
        max_completion_tokens: int,
        seed: int | None = None,
        reasoning_effort: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMCompletion: ...


def _retry_after_seconds(response: Any) -> float | None:
    try:
        value = response.headers.get("retry-after")
        return float(value) if value is not None else None
    except (AttributeError, TypeError, ValueError):
        return None


class GroqClient:
    def __init__(
        self,
        api_key: str,
        *,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        max_retry_wait_seconds: float = 30.0,
        sdk: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key = api_key
        self._max_retries = max_retries
        self._max_wait = max_retry_wait_seconds
        self._sleep = sleep
        # The SDK's own retries are disabled so this class controls (and logs) every retry.
        self._sdk = sdk or (
            groq.Groq(api_key=api_key, timeout=timeout_seconds, max_retries=0) if api_key else None
        )

    def _backoff(self, attempt: int) -> float:
        return min(2.0 ** (attempt - 1), self._max_wait)

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float,
        max_completion_tokens: int,
        seed: int | None = None,
        reasoning_effort: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMCompletion:
        if self._sdk is None:
            raise LLMNotConfiguredError("GROQ_API_KEY is not set in the backend environment")
        if not model:
            raise LLMNotConfiguredError("No LLM model configured (set GROQ_MODEL)")

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_completion_tokens,
        }
        if seed is not None:
            kwargs["seed"] = seed
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        if response_format is not None:
            kwargs["response_format"] = response_format

        attempt = 0
        while True:
            attempt += 1
            started = time.perf_counter()
            try:
                response = self._sdk.chat.completions.create(**kwargs)
                return self._to_completion(response, (time.perf_counter() - started) * 1000, attempt)
            except groq.RateLimitError as exc:
                wait = _retry_after_seconds(exc.response) or self._backoff(attempt)
                if attempt > self._max_retries or wait > self._max_wait:
                    raise LLMRateLimitError(
                        f"Groq rate limit reached for '{model}'; retry in about {wait:.0f} s",
                        retry_after=wait,
                    ) from exc
                reason = "rate limited"
            except (groq.AuthenticationError, groq.PermissionDeniedError) as exc:
                raise LLMNotConfiguredError("Groq rejected the API key") from exc
            except groq.NotFoundError as exc:
                raise LLMRequestError(f"Groq model '{model}' is not available") from exc
            except groq.InternalServerError as exc:
                if attempt > self._max_retries:
                    raise LLMError(f"Groq server error (HTTP {exc.status_code})") from exc
                wait, reason = self._backoff(attempt), f"server error {exc.status_code}"
            except groq.APIStatusError as exc:
                raise LLMRequestError(f"Groq rejected the request (HTTP {exc.status_code})") from exc
            except (groq.APITimeoutError, groq.APIConnectionError) as exc:
                if attempt > self._max_retries:
                    raise LLMError("Groq did not respond (timeout or connection error)") from exc
                wait, reason = self._backoff(attempt), type(exc).__name__

            logger.warning(
                "Groq call failed (%s), attempt %s/%s; retrying in %.1f s",
                reason, attempt, self._max_retries + 1, wait,
            )
            self._sleep(wait)

    @staticmethod
    def _to_completion(response: Any, latency_ms: float, attempts: int) -> LLMCompletion:
        try:
            choice = response.choices[0]
            text = choice.message.content or ""
        except (AttributeError, IndexError, TypeError) as exc:
            raise LLMResponseError("Groq returned a response without an answer") from exc
        usage = getattr(response, "usage", None)
        details = getattr(usage, "completion_tokens_details", None)
        return LLMCompletion(
            text=text,
            finish_reason=getattr(choice, "finish_reason", None),
            model=getattr(response, "model", "") or "",
            system_fingerprint=getattr(response, "system_fingerprint", None),
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            reasoning_tokens=getattr(details, "reasoning_tokens", None),
            total_tokens=getattr(usage, "total_tokens", None),
            latency_ms=latency_ms,
            attempts=attempts,
        )


@lru_cache
def get_llm_client() -> LLMClient:
    """FastAPI dependency; tests override it with a fake client."""
    s = get_settings()
    return GroqClient(
        s.groq_api_key.get_secret_value(),
        timeout_seconds=s.groq_timeout_seconds,
        max_retries=s.groq_max_retries,
        max_retry_wait_seconds=s.groq_max_retry_wait_seconds,
    )
