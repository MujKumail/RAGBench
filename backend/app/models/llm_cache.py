"""Cache of LLM responses, keyed by a hash of the complete request.

Used by experiment runs to avoid paying twice (in time and in the free-tier daily quota)
for an identical request, e.g. when a run is resumed after hitting the rate limit, or
when two configurations retrieve the same chunks. Only deterministic requests
(temperature 0) are cached; see app/generation/llm_cache.py.
"""

from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, String, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base


class LLMCacheEntry(Base):
    __tablename__ = "llm_cache"

    id: Mapped[int] = mapped_column(primary_key=True)
    cache_key: Mapped[str] = mapped_column(String(64), unique=True)
    model: Mapped[str] = mapped_column(String(200))
    response: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
