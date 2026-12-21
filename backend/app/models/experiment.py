"""Experiments, their runs, and per-question results.

* Experiment: a named study on one dataset (e.g. "chunk size vs reranking").
* ExperimentRun: one configuration executed over the dataset. The configuration is stored
  fully resolved (no "use the default" values), with a hash and an environment snapshot
  (model revisions, prompt hashes, package versions), so a run can be reproduced.
* RunResult: the outcome for one question. Stored as each question finishes, so progress
  survives a crash and an interrupted run can resume where it stopped.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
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

# Run statuses
QUEUED = "queued"
RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"
CANCELLED = "cancelled"
INTERRUPTED = "interrupted"  # the server stopped while the run was queued or running
ACTIVE_STATUSES = (QUEUED, RUNNING)
RESUMABLE_STATUSES = (FAILED, CANCELLED, INTERRUPTED)


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    description: Mapped[str] = mapped_column(Text, default="")
    # RESTRICT: a dataset with experiments cannot be deleted (it is locked anyway).
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="RESTRICT"), index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    runs: Mapped[list[ExperimentRun]] = relationship(
        back_populates="experiment",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="ExperimentRun.id",
    )


class ExperimentRun(Base):
    __tablename__ = "experiment_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(
        ForeignKey("experiments.id", ondelete="CASCADE"), index=True
    )
    label: Mapped[str] = mapped_column(String(300), default="")
    mode: Mapped[str] = mapped_column(String(20))  # "retrieval" | "full"
    config: Mapped[dict[str, Any]] = mapped_column(JSONB)
    config_hash: Mapped[str] = mapped_column(String(64), index=True)
    environment: Mapped[dict[str, Any]] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(String(20), default=QUEUED, index=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    error: Mapped[str | None] = mapped_column(Text)
    total_questions: Mapped[int] = mapped_column(Integer)
    completed_questions: Mapped[int] = mapped_column(Integer, default=0)
    summary: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    experiment: Mapped[Experiment] = relationship(back_populates="runs")
    results: Mapped[list[RunResult]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="RunResult.question_id",
    )


class RunResult(Base):
    __tablename__ = "run_results"
    __table_args__ = (UniqueConstraint("run_id", "question_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("experiment_runs.id", ondelete="CASCADE"))
    question_id: Mapped[int] = mapped_column(
        ForeignKey("questions.id", ondelete="RESTRICT"), index=True
    )
    # Snapshots, so results stay readable on their own.
    question_key: Mapped[str] = mapped_column(String(50))
    answerable: Mapped[bool] = mapped_column(Boolean)
    verified: Mapped[bool] = mapped_column(Boolean)

    # Retrieval (always)
    retrieved_chunk_ids: Mapped[list[str]] = mapped_column(JSONB, default=list)
    relevant_chunk_ids: Mapped[list[str]] = mapped_column(JSONB, default=list)
    precision_at_k: Mapped[float | None] = mapped_column(Float)
    recall_at_k: Mapped[float | None] = mapped_column(Float)
    evidence_recall_at_k: Mapped[float | None] = mapped_column(Float)
    reciprocal_rank: Mapped[float | None] = mapped_column(Float)
    pre_rerank_scores: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    retrieval_ms: Mapped[float | None] = mapped_column(Float)

    # Generation and judge ("full" mode only)
    answer: Mapped[str | None] = mapped_column(Text)
    abstained: Mapped[bool | None] = mapped_column(Boolean)
    abstention_correct: Mapped[bool | None] = mapped_column(Boolean)
    generation: Mapped[dict[str, Any] | None] = mapped_column(JSONB)  # model, tokens, latency...
    faithfulness: Mapped[float | None] = mapped_column(Float)
    answer_relevance: Mapped[float | None] = mapped_column(Float)
    context_relevance: Mapped[float | None] = mapped_column(Float)
    answer_correctness: Mapped[float | None] = mapped_column(Float)
    judge: Mapped[dict[str, Any] | None] = mapped_column(JSONB)  # claims, reasoning, error...

    # A per-question failure (e.g. an empty LLM answer). The run continues.
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    run: Mapped[ExperimentRun] = relationship(back_populates="results")
