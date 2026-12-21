"""An uploaded PDF and the cleaned text of each of its pages."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base

if TYPE_CHECKING:
    from app.models.chunk import ChunkSet


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    # Display name only (sanitised); never used to build a file path.
    filename: Mapped[str] = mapped_column(String(255))
    # Path relative to the documents storage folder, e.g. "<sha256>.pdf".
    file_path: Mapped[str] = mapped_column(String(500))
    # SHA-256 of the file bytes; the unique constraint is what blocks duplicate uploads.
    file_hash: Mapped[str] = mapped_column(String(64), unique=True)
    file_size_bytes: Mapped[int] = mapped_column(Integer)
    page_count: Mapped[int] = mapped_column(Integer)
    # Pages with no extractable text (blank, or scanned images that would need OCR).
    empty_page_count: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    # passive_deletes: let PostgreSQL's ON DELETE CASCADE remove children in one statement.
    pages: Mapped[list[DocumentPage]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="DocumentPage.page_number",
    )
    chunk_sets: Mapped[list[ChunkSet]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="ChunkSet.id",
    )


class DocumentPage(Base):
    """Cleaned text of one page.

    This text is the coordinate system shared by chunks (start_char/end_char) and by
    ground-truth evidence passages, so it is stored once and never re-derived.
    """

    __tablename__ = "document_pages"
    __table_args__ = (UniqueConstraint("document_id", "page_number"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    # No separate index: the (document_id, page_number) unique constraint already covers it.
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    page_number: Mapped[int] = mapped_column(Integer)  # 1-based
    text: Mapped[str] = mapped_column(Text)
    char_count: Mapped[int] = mapped_column(Integer)

    document: Mapped[Document] = relationship(back_populates="pages")

    @property
    def is_empty(self) -> bool:
        return self.char_count == 0
