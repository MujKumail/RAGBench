"""Chunks of a document, grouped by the chunking configuration that produced them."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base

if TYPE_CHECKING:
    from app.models.document import Document
    from app.models.vector_index import VectorIndex


class ChunkSet(Base):
    """One chunking of one document (e.g. size 400 / overlap 80).

    A document can have several chunk sets at once, which is what lets experiments compare
    chunking strategies on the same document without re-uploading it.
    """

    __tablename__ = "chunk_sets"
    __table_args__ = (
        UniqueConstraint("document_id", "strategy", "chunk_size", "chunk_overlap"),
        CheckConstraint("chunk_overlap >= 0 AND chunk_overlap < chunk_size", name="overlap_range"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    strategy: Mapped[str] = mapped_column(String(50))
    chunk_size: Mapped[int] = mapped_column(Integer)
    chunk_overlap: Mapped[int] = mapped_column(Integer)
    chunk_count: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    document: Mapped[Document] = relationship(back_populates="chunk_sets")
    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="chunk_set",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Chunk.chunk_index",
    )
    vector_indexes: Mapped[list[VectorIndex]] = relationship(
        back_populates="chunk_set", cascade="all, delete-orphan", passive_deletes=True
    )


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("chunk_set_id", "chunk_index"),
        CheckConstraint("start_char >= 0 AND end_char > start_char", name="char_range"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    # No separate index: the (chunk_set_id, chunk_index) unique constraint already covers it.
    chunk_set_id: Mapped[int] = mapped_column(ForeignKey("chunk_sets.id", ondelete="CASCADE"))
    # Denormalised for convenient filtering and for chunk metadata in retrieval results.
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    # Stable, human-readable ID used in retrieval results and evaluation,
    # e.g. "document_3_s400_o80_chunk_12".
    chunk_key: Mapped[str] = mapped_column(String(100), unique=True)
    chunk_index: Mapped[int] = mapped_column(Integer)  # 0-based, across the whole document
    page_number: Mapped[int] = mapped_column(Integer)
    # Offsets into document_pages.text for this page: page_text[start_char:end_char] == content.
    start_char: Mapped[int] = mapped_column(Integer)
    end_char: Mapped[int] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)

    chunk_set: Mapped[ChunkSet] = relationship(back_populates="chunks")


def make_chunk_key(document_id: int, chunk_size: int, chunk_overlap: int, chunk_index: int) -> str:
    return f"document_{document_id}_s{chunk_size}_o{chunk_overlap}_chunk_{chunk_index}"
