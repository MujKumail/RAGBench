from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.experiments.config import RunConfigIn


class ExperimentCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = Field("", max_length=5000)
    dataset_id: int


class RunCreate(BaseModel):
    label: str = Field("", max_length=300)
    config: RunConfigIn = Field(default_factory=RunConfigIn)


class SweepFactor(BaseModel):
    """One factor of a controlled experiment, e.g. name "chunking" with levels
    [{"chunk_size": 200, "chunk_overlap": 40}, {"chunk_size": 400, "chunk_overlap": 80}].
    Each level overrides some settings of the base configuration."""

    name: str = Field(min_length=1, max_length=50)
    levels: list[dict[str, Any]] = Field(min_length=1, max_length=10)


class SweepCreate(BaseModel):
    base: RunConfigIn = Field(default_factory=RunConfigIn)
    factors: list[SweepFactor] = Field(min_length=1, max_length=3)


class RunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    experiment_id: int
    label: str
    mode: str
    status: str
    error: str | None
    cancel_requested: bool
    total_questions: int
    completed_questions: int
    config: dict[str, Any]
    config_hash: str
    environment: dict[str, Any]
    summary: dict[str, Any] | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class ExperimentSummaryOut(BaseModel):
    id: int
    name: str
    description: str
    dataset_id: int
    dataset_name: str
    dataset_version: int
    run_count: int
    created_at: datetime


class ExperimentOut(ExperimentSummaryOut):
    runs: list[RunOut]


class RunResultOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    run_id: int
    question_id: int
    question_key: str
    answerable: bool
    verified: bool
    retrieved_chunk_ids: list[str]
    relevant_chunk_ids: list[str]
    precision_at_k: float | None
    recall_at_k: float | None
    evidence_recall_at_k: float | None
    reciprocal_rank: float | None
    pre_rerank_scores: dict[str, Any] | None
    retrieval_ms: float | None
    answer: str | None
    abstained: bool | None
    abstention_correct: bool | None
    generation: dict[str, Any] | None
    faithfulness: float | None
    answer_relevance: float | None
    context_relevance: float | None
    answer_correctness: float | None
    judge: dict[str, Any] | None
    error: str | None


class RunStat(BaseModel):
    run_id: int
    mean: float | None
    n: int


class PairedOut(BaseModel):
    run_id: int
    n_pairs: int
    mean_difference: float | None  # this run minus the baseline
    ci_low: float | None  # 95% bootstrap interval of the mean difference
    ci_high: float | None
    wins: int
    losses: int
    ties: int


class MetricComparisonOut(BaseModel):
    metric: str
    runs: list[RunStat]
    vs_baseline: list[PairedOut]


class ComparedRunOut(BaseModel):
    id: int
    label: str
    mode: str
    config: dict[str, Any]


class QuestionComparisonOut(BaseModel):
    question_id: int
    question_key: str
    values: dict[str, dict[str, float | None]]  # run id -> metric -> value


class ComparisonOut(BaseModel):
    baseline_run_id: int
    runs: list[ComparedRunOut]
    varied_settings: dict[str, list[Any]]  # setting -> value in each run (run order)
    warnings: list[str]
    metrics: list[MetricComparisonOut]
    questions: list[QuestionComparisonOut]
