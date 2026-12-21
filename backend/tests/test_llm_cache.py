"""The PostgreSQL-backed LLM response cache."""

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.generation.llm_cache import CachingLLMClient, cache_key
from app.models import LLMCacheEntry
from tests.conftest import FakeLLMClient

MESSAGES = [{"role": "user", "content": "What retriever does RAG use?"}]
PARAMS = dict(model="m", temperature=0.0, max_completion_tokens=100)


def test_identical_request_is_served_from_cache(db_session: Session, llm: FakeLLMClient) -> None:
    client = CachingLLMClient(llm, db_session)
    first = client.complete(MESSAGES, **PARAMS)
    second = client.complete(MESSAGES, **PARAMS)

    assert len(llm.calls) == 1  # the provider was called once
    assert (first.cached, second.cached) == (False, True)
    assert second.text == first.text and second.prompt_tokens == first.prompt_tokens
    assert (client.hits, client.misses) == (1, 1)
    # A new client (e.g. a resumed run) also sees the stored entry.
    assert CachingLLMClient(llm, db_session).complete(MESSAGES, **PARAMS).cached is True


def test_any_parameter_change_is_a_different_entry(db_session: Session, llm: FakeLLMClient) -> None:
    client = CachingLLMClient(llm, db_session)
    client.complete(MESSAGES, **PARAMS)
    client.complete(MESSAGES, **{**PARAMS, "max_completion_tokens": 200})
    client.complete(MESSAGES, **PARAMS, seed=1)
    client.complete([{"role": "user", "content": "Other question"}], **PARAMS)
    assert len(llm.calls) == 4
    assert db_session.scalar(select(func.count()).select_from(LLMCacheEntry)) == 4


def test_nonzero_temperature_is_never_cached(db_session: Session, llm: FakeLLMClient) -> None:
    client = CachingLLMClient(llm, db_session)
    client.complete(MESSAGES, **{**PARAMS, "temperature": 0.7})
    client.complete(MESSAGES, **{**PARAMS, "temperature": 0.7})
    assert len(llm.calls) == 2
    assert db_session.scalar(select(func.count()).select_from(LLMCacheEntry)) == 0


def test_cache_key_is_stable_and_order_independent() -> None:
    a = cache_key(MESSAGES, model="m", temperature=0.0, response_format={"a": 1, "b": 2})
    b = cache_key(MESSAGES, temperature=0.0, model="m", response_format={"b": 2, "a": 1})
    assert a == b and len(a) == 64
