"""GroqClient retry / error handling, with the Groq SDK replaced by a scripted fake."""

from types import SimpleNamespace

import groq
import httpx
import pytest

from app.generation.llm_client import (
    GroqClient,
    LLMError,
    LLMNotConfiguredError,
    LLMRateLimitError,
    LLMRequestError,
    LLMResponseError,
)

REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
MESSAGES = [{"role": "user", "content": "hi"}]


def status_error(cls: type, code: int, headers: dict | None = None) -> Exception:
    return cls("error", response=httpx.Response(code, headers=headers, request=REQUEST), body=None)


def ok_response(text: str = "Answer [1].") -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
        model="openai/gpt-oss-20b",
        system_fingerprint="fp_1",
        usage=SimpleNamespace(
            prompt_tokens=50, completion_tokens=12, total_tokens=62,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=7),
        ),
    )


class ScriptedSDK:
    """Mimics groq.Groq: each create() call pops the next scripted outcome."""

    def __init__(self, *outcomes) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_client(*outcomes, max_retries: int = 3, max_wait: float = 30.0):
    sdk = ScriptedSDK(*outcomes)
    sleeps: list[float] = []
    client = GroqClient("gsk_test", max_retries=max_retries, max_retry_wait_seconds=max_wait,
                        sdk=sdk, sleep=sleeps.append)
    return client, sdk, sleeps


def call(client: GroqClient, **overrides):
    args = dict(model="openai/gpt-oss-20b", temperature=0.0, max_completion_tokens=100)
    args.update(overrides)
    return client.complete(MESSAGES, **args)


def test_successful_call_maps_usage_and_metadata() -> None:
    client, sdk, sleeps = make_client(ok_response())
    result = call(client, seed=7, reasoning_effort="low")

    assert result.text == "Answer [1]."
    assert (result.prompt_tokens, result.completion_tokens, result.reasoning_tokens) == (50, 12, 7)
    assert result.model == "openai/gpt-oss-20b"
    assert result.attempts == 1 and sleeps == []
    assert sdk.calls[0]["seed"] == 7 and sdk.calls[0]["reasoning_effort"] == "low"


def test_optional_parameters_are_not_sent_when_unset() -> None:
    client, sdk, _ = make_client(ok_response())
    call(client)
    assert "seed" not in sdk.calls[0] and "reasoning_effort" not in sdk.calls[0]


def test_rate_limit_is_retried_after_retry_after_header() -> None:
    client, sdk, sleeps = make_client(
        status_error(groq.RateLimitError, 429, {"retry-after": "2"}), ok_response()
    )
    result = call(client)
    assert result.attempts == 2
    assert sleeps == [2.0]


def test_rate_limit_with_long_wait_fails_fast_with_retry_after() -> None:
    client, sdk, sleeps = make_client(
        status_error(groq.RateLimitError, 429, {"retry-after": "3600"})
    )
    with pytest.raises(LLMRateLimitError) as info:
        call(client)
    assert info.value.retry_after == 3600
    assert info.value.status_code == 429
    assert sleeps == [] and len(sdk.calls) == 1


def test_rate_limit_gives_up_after_max_retries() -> None:
    errors = [status_error(groq.RateLimitError, 429) for _ in range(3)]
    client, sdk, sleeps = make_client(*errors, max_retries=2)
    with pytest.raises(LLMRateLimitError):
        call(client)
    assert len(sdk.calls) == 3
    assert sleeps == [1.0, 2.0]  # exponential backoff without a retry-after header


def test_timeouts_and_server_errors_are_retried() -> None:
    client, _, sleeps = make_client(
        groq.APITimeoutError(request=REQUEST),
        status_error(groq.InternalServerError, 503),
        ok_response(),
    )
    assert call(client).attempts == 3
    assert sleeps == [1.0, 2.0]


def test_persistent_timeout_raises_llm_error() -> None:
    client, _, _ = make_client(*[groq.APITimeoutError(request=REQUEST)] * 2, max_retries=1)
    with pytest.raises(LLMError, match="did not respond"):
        call(client)


def test_bad_api_key_is_not_retried() -> None:
    client, sdk, _ = make_client(status_error(groq.AuthenticationError, 401))
    with pytest.raises(LLMNotConfiguredError, match="rejected the API key"):
        call(client)
    assert len(sdk.calls) == 1


def test_unknown_model_and_bad_request_are_not_retried() -> None:
    client, _, _ = make_client(status_error(groq.NotFoundError, 404))
    with pytest.raises(LLMRequestError, match="not available"):
        call(client, model="no-such-model")

    client, sdk, _ = make_client(status_error(groq.BadRequestError, 400))
    with pytest.raises(LLMRequestError):
        call(client)
    assert len(sdk.calls) == 1


def test_missing_api_key_or_model_raises_not_configured() -> None:
    with pytest.raises(LLMNotConfiguredError, match="GROQ_API_KEY"):
        call(GroqClient(""))
    client, _, _ = make_client(ok_response())
    with pytest.raises(LLMNotConfiguredError, match="GROQ_MODEL"):
        call(client, model="")


def test_malformed_response_raises_response_error() -> None:
    client, _, _ = make_client(SimpleNamespace(choices=[]))
    with pytest.raises(LLMResponseError):
        call(client)
