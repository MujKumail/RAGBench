"""Registry of FAISS index files.

PostgreSQL records which index exists for which (chunk set, embedding model) and where its
files are; FAISS holds the vectors themselves. FAISS vector IDs are chunks.id values.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base

if TYPE_CHECKING:
    from app.models.chunk import ChunkSet


class VectorIndex(Base):
    __tablename__ = "vector_indexes"
    __table_args__ = (UniqueConstraint("chunk_set_id", "embedding_model"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    chunk_set_id: Mapped[int] = mapped_column(ForeignKey("chunk_sets.id", ondelete="CASCADE"))
    embedding_model: Mapped[str] = mapped_column(String(100))
    model_revision: Mapped[str] = mapped_column(String(64))
    dimension: Mapped[int] = mapped_column(Integer)
    num_vectors: Mapped[int] = mapped_column(Integer)
    # Relative to VECTOR_STORE_DIR, without extension: "<model>/chunkset_<id>".
    file_stem: Mapped[str] = mapped_column(String(300))
    build_seconds: Mapped[float] = mapped_column(Float)
    # Updated on every rebuild; also used to invalidate the in-memory index cache.
    built_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    chunk_set: Mapped[ChunkSet] = relationship(back_populates="vector_indexes")
