"""A caching wrapper around any LLMClient, backed by the llm_cache table.

Why: the free Groq tier allows ~100 requests per model per day. Experiment runs that are
resumed after hitting that limit, or configurations that retrieve the same chunks for a
question, would otherwise pay again for an identical request.

What is cached: only deterministic requests (temperature 0). Caching a temperature > 0
request would hide exactly the randomness such a run wants to observe. The key is a
SHA-256 of the complete request (model, messages, every generation parameter and the
response format), so any change to the prompt, context or settings is a different entry.

Caveat (also documented in the README): even at temperature 0, providers are not
perfectly deterministic. A cached answer is one real sample; repeating a run with the
cache disabled (use_cache=false) measures the run-to-run variance.
"""

import hashlib
import json
import logging
from dataclasses import asdict
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.generation.llm_client import LLMClient, LLMCompletion
from app.models import LLMCacheEntry

logger = logging.getLogger(__name__)

CACHE_KEY_VERSION = 1  # bump if the key recipe changes, to ignore old entries


def cache_key(messages: list[dict[str, str]], **params: Any) -> str:
    payload = {"v": CACHE_KEY_VERSION, "messages": messages, **params}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class CachingLLMClient:
    """LLMClient that reads/writes the cache through the given session.

    Each new entry is committed immediately, so a response that was paid for survives
    even if a later step of the same question fails (e.g. the judge call is rate limited).
    Call it only when the session has no other pending changes you are not ready to commit.
    """

    def __init__(self, inner: LLMClient, db: Session) -> None:
        self._inner = inner
        self._db = db
        self.hits = 0
        self.misses = 0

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
        params = dict(
            model=model, temperature=temperature, max_completion_tokens=max_completion_tokens,
            seed=seed, reasoning_effort=reasoning_effort, response_format=response_format,
        )
        if temperature != 0:
            return self._inner.complete(messages, **params)

        key = cache_key(messages, **params)
        entry = self._db.scalar(select(LLMCacheEntry).where(LLMCacheEntry.cache_key == key))
        if entry is not None:
            self.hits += 1
            return LLMCompletion(**{**entry.response, "cached": True})

        completion = self._inner.complete(messages, **params)
        self.misses += 1
        response = asdict(completion)
        response.pop("cached")
        self._db.add(LLMCacheEntry(cache_key=key, model=model, response=response))
        try:
            self._db.commit()
        except IntegrityError:  # stored concurrently by another run: keep theirs
            self._db.rollback()
            logger.info("LLM cache entry %s already existed", key[:12])
        return completion
