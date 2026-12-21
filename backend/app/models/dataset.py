"""Evaluation datasets: questions with human-verified evidence passages.

Ground truth is stored as evidence passages (document, page, exact quote, character span)
rather than chunk IDs, because chunk IDs change with chunk size and overlap. Relevant
chunks are derived from the passages for whichever chunking an experiment uses.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base


class Dataset(Base):
    """One version of an evaluation dataset. (name, version) is unique.

    A locked dataset (used by an experiment run) is read-only: changing ground truth under
    existing results would make them meaningless. Edit a new version instead.
    """

    __tablename__ = "datasets"
    __table_args__ = (UniqueConstraint("name", "version"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    version: Mapped[int] = mapped_column(Integer, default=1)
    description: Mapped[str] = mapped_column(Text, default="")
    locked: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    questions: Mapped[list[Question]] = relationship(
        back_populates="dataset",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Question.id",
    )


class Question(Base):
    __tablename__ = "questions"
    __table_args__ = (UniqueConstraint("dataset_id", "question_key"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"))
    question_key: Mapped[str] = mapped_column(String(50))  # e.g. "q1", stable across versions
    question: Mapped[str] = mapped_column(Text)
    reference_answer: Mapped[str] = mapped_column(Text, default="")
    # False = the documents do not answer it; the correct behaviour is to abstain.
    answerable: Mapped[bool] = mapped_column(Boolean, default=True)
    category: Mapped[str] = mapped_column(String(50), default="")  # e.g. single_fact, multi_passage
    # Set by a human after checking the evidence against the PDF. Drafts start unverified.
    verified: Mapped[bool] = mapped_column(Boolean, default=False)
    notes: Mapped[str] = mapped_column(Text, default="")

    dataset: Mapped[Dataset] = relationship(back_populates="questions")
    evidence: Mapped[list[EvidencePassage]] = relationship(
        back_populates="question",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="EvidencePassage.id",
    )


class EvidencePassage(Base):
    __tablename__ = "evidence_passages"
    __table_args__ = (
        CheckConstraint("start_char >= 0 AND end_char > start_char", name="char_range"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    question_id: Mapped[int] = mapped_column(
        ForeignKey("questions.id", ondelete="CASCADE"), index=True
    )
    # RESTRICT: a document that ground truth points to cannot be deleted silently.
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="RESTRICT"), index=True
    )
    page_number: Mapped[int] = mapped_column(Integer)
    quote: Mapped[str] = mapped_column(Text)  # exact text as stored in document_pages.text
    start_char: Mapped[int] = mapped_column(Integer)
    end_char: Mapped[int] = mapped_column(Integer)

    question: Mapped[Question] = relationship(back_populates="evidence")
