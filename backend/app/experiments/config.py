"""Experiment run configuration: what the user sends, and the fully resolved form we store.

The request (RunConfigIn) may leave values out ("use the default"). Before a run is
stored, every value is resolved against the current settings (RunConfig), so the stored
configuration alone says exactly what ran, even if .env defaults change later.

Settings that cannot affect a run are stored as None (e.g. the reranker when rerank is
off, the LLM settings of a retrieval-only run), so two runs only "differ" in a setting
when it actually mattered. That keeps comparisons honest about what was varied.
"""

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import Settings
from app.core.exceptions import InvalidInputError
from app.embeddings.registry import get_embedding_spec, get_reranker_spec
from app.evaluation.judge import JudgeConfig
from app.generation.generator import GenerationConfig
from app.generation.prompts import get_prompt
from app.ingestion.chunker import STRATEGY_NAME
from app.models import Dataset, Question
from app.schemas.evaluation import RetrievalConfigIn
from app.services import document_service
from app.services.evaluation_service import RetrievalSettings
from app.services.retrieval_service import resolve_candidate_k

Mode = Literal["retrieval", "full"]


class RunConfigIn(RetrievalConfigIn):
    """A run as requested. Omitted values fall back to the server's configured defaults."""

    mode: Mode = Field(
        "retrieval",
        description="retrieval: metrics from ground truth only (no LLM calls). "
        "full: also generate and judge answers (up to 2 LLM calls per question).",
    )
    verified_only: bool = False
    question_keys: list[str] | None = Field(
        None, max_length=1000, description="Evaluate only these questions (e.g. a smoke test)"
    )
    llm_model: str | None = None
    prompt_version: str | None = Field(None, pattern=r"^v\d+$")
    temperature: float | None = Field(None, ge=0, le=2)
    max_completion_tokens: int | None = Field(None, ge=16, le=8192)
    seed: int | None = None
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    judge_model: str | None = None
    judge_prompt_version: str | None = Field(None, pattern=r"^v\d+$")
    use_cache: bool = Field(True, description="Reuse identical temperature-0 LLM responses")


class RunConfig(BaseModel):
    """Fully resolved configuration, as stored with the run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Mode
    document_ids: list[int]
    chunking_strategy: str
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    top_k: int
    rerank: bool
    reranker_model: str | None
    candidate_k: int  # FAISS candidates fetched (= top_k without reranking)
    verified_only: bool
    question_keys: list[str] | None
    # Generation and judge: None in retrieval mode.
    llm_model: str | None = None
    prompt_version: str | None = None
    temperature: float | None = None
    max_completion_tokens: int | None = None
    seed: int | None = None
    reasoning_effort: str | None = None
    max_context_chars: int | None = None
    judge_model: str | None = None
    judge_prompt_version: str | None = None
    judge_temperature: float | None = None
    judge_max_completion_tokens: int | None = None
    judge_reasoning_effort: str | None = None
    use_cache: bool | None = None

    def hash(self) -> str:
        canonical = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def retrieval_settings(self) -> RetrievalSettings:
        return RetrievalSettings(
            document_ids=self.document_ids,
            chunking=document_service.make_chunking_config(self.chunk_size, self.chunk_overlap),
            embedding_model=self.embedding_model,
            top_k=self.top_k,
            rerank=self.rerank,
            reranker_model=self.reranker_model,
            candidate_k=self.candidate_k if self.rerank else None,
        )

    def generation_config(self) -> GenerationConfig:
        assert self.mode == "full" and self.llm_model and self.prompt_version
        return GenerationConfig(
            model=self.llm_model,
            prompt_version=self.prompt_version,
            temperature=self.temperature or 0.0,
            max_completion_tokens=self.max_completion_tokens or 1024,
            seed=self.seed,
            reasoning_effort=self.reasoning_effort,
            max_context_chars=self.max_context_chars or 12_000,
        )

    def judge_config(self) -> JudgeConfig:
        assert self.mode == "full" and self.judge_model and self.judge_prompt_version
        return JudgeConfig(
            model=self.judge_model,
            prompt_version=self.judge_prompt_version,
            temperature=self.judge_temperature or 0.0,
            max_completion_tokens=self.judge_max_completion_tokens or 2048,
            reasoning_effort=self.judge_reasoning_effort,
        )


def select_questions(dataset: Dataset, config: RunConfig | RunConfigIn) -> list[Question]:
    questions = list(dataset.questions)
    if config.question_keys is not None:
        wanted = set(config.question_keys)
        unknown = sorted(wanted - {q.question_key for q in questions})
        if unknown:
            raise InvalidInputError(f"Unknown question_keys: {', '.join(unknown)}")
        questions = [q for q in questions if q.question_key in wanted]
    if config.verified_only:
        questions = [q for q in questions if q.verified]
    if not questions:
        raise InvalidInputError(
            "No questions to evaluate"
            + (" (none of the selected questions are verified)" if config.verified_only else "")
        )
    return questions


def resolve(body: RunConfigIn, settings: Settings, dataset: Dataset) -> RunConfig:
    """Fill in defaults and validate everything that can be checked before running."""
    get_embedding_spec(body.embedding_model)  # unknown model -> 422
    chunking = document_service.make_chunking_config(body.chunk_size, body.chunk_overlap)
    reranker_model = None
    if body.rerank:
        reranker_model = body.reranker_model or settings.default_reranker_model
        get_reranker_spec(reranker_model)
    candidate_k = resolve_candidate_k(body.top_k, body.candidate_k, body.rerank)

    evidence_docs = sorted({e.document_id for q in dataset.questions for e in q.evidence})
    document_ids = sorted(set(body.document_ids)) if body.document_ids else evidence_docs
    if not document_ids:
        raise InvalidInputError("Give document_ids: the dataset has no evidence passages")
    missing = set(evidence_docs) - set(document_ids)
    if missing:
        raise InvalidInputError(
            f"Evidence comes from document(s) {sorted(missing)} that are not in document_ids; "
            "recall would be meaningless"
        )

    values = dict(
        mode=body.mode,
        document_ids=document_ids,
        chunking_strategy=STRATEGY_NAME,
        chunk_size=chunking.chunk_size,
        chunk_overlap=chunking.chunk_overlap,
        embedding_model=body.embedding_model,
        top_k=body.top_k,
        rerank=body.rerank,
        reranker_model=reranker_model,
        candidate_k=candidate_k,
        verified_only=body.verified_only,
        question_keys=sorted(set(body.question_keys)) if body.question_keys else None,
    )
    if body.mode == "full":
        llm_model = body.llm_model or settings.groq_model
        if not llm_model:
            raise InvalidInputError("No LLM model configured: set GROQ_MODEL or give llm_model")
        prompt_version = body.prompt_version or settings.default_prompt_version
        judge_prompt_version = body.judge_prompt_version or settings.judge_prompt_version
        get_prompt(prompt_version)  # unknown version -> error
        get_prompt(judge_prompt_version, name="judge")
        values.update(
            llm_model=llm_model,
            prompt_version=prompt_version,
            temperature=settings.llm_temperature if body.temperature is None else body.temperature,
            max_completion_tokens=body.max_completion_tokens or settings.llm_max_completion_tokens,
            seed=body.seed,
            reasoning_effort=body.reasoning_effort or settings.groq_reasoning_effort or None,
            max_context_chars=settings.llm_max_context_chars,
            judge_model=body.judge_model or settings.judge_model,
            judge_prompt_version=judge_prompt_version,
            judge_temperature=0.0,
            judge_max_completion_tokens=settings.judge_max_completion_tokens,
            judge_reasoning_effort=settings.judge_reasoning_effort or None,
            use_cache=body.use_cache,
        )
    config = RunConfig(**values)
    select_questions(dataset, config)  # fails early if the selection is empty
    return config
