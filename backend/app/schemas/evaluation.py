from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.retrieval import ChunkingParams
from app.services.retrieval_service import MAX_CANDIDATE_K, MAX_TOP_K


class RetrievalConfigIn(ChunkingParams):
    document_ids: list[int] | None = Field(
        None, description="Default: the documents the dataset's evidence comes from"
    )
    embedding_model: str = "all-MiniLM-L6-v2"
    top_k: int = Field(5, ge=1, le=MAX_TOP_K)
    rerank: bool = False
    reranker_model: str | None = None
    candidate_k: int | None = Field(None, ge=1, le=MAX_CANDIDATE_K)


class RetrievalEvalRequest(RetrievalConfigIn):
    dataset_id: int
    verified_only: bool = False


class ScoresOut(BaseModel):
    precision_at_k: float | None
    recall_at_k: float | None
    evidence_recall_at_k: float | None
    reciprocal_rank: float | None


class QuestionRetrievalOut(BaseModel):
    question_id: int
    question_key: str
    question: str
    answerable: bool
    verified: bool
    retrieved_chunk_ids: list[str]
    relevant_chunk_ids: list[str]
    scores: ScoresOut
    pre_rerank_scores: ScoresOut | None
    retrieval_ms: float


class RetrievalEvalResponse(BaseModel):
    dataset_id: int
    dataset_version: int
    top_k: int
    averages: ScoresOut  # mean over questions with ground truth; reciprocal_rank mean = MRR
    pre_rerank_averages: ScoresOut | None
    labelled_questions: int
    unverified_questions: int
    mean_retrieval_ms: float | None
    questions: list[QuestionRetrievalOut]


class QuestionEvalRequest(RetrievalConfigIn):
    question_id: int
    llm_model: str | None = None
    prompt_version: str | None = Field(None, pattern=r"^v\d+$")
    judge_model: str | None = None
    judge_prompt_version: str | None = Field(None, pattern=r"^v\d+$")
    reasoning_effort: Literal["low", "medium", "high"] | None = None


class JudgeOut(BaseModel):
    faithfulness: float | None
    answer_relevance: float | None
    context_relevance: float | None
    answer_correctness: float | None
    claims: list[dict[str, Any]]
    context_judgements: list[dict[str, Any]]
    reasoning: str
    error: str | None
    model: str
    prompt_version: str
    latency_ms: float | None


class QuestionEvalResponse(BaseModel):
    question_key: str
    question: str
    reference_answer: str
    answerable: bool
    answer: str
    abstained: bool
    abstention_correct: bool
    retrieved_chunk_ids: list[str]
    retrieval_scores: ScoresOut
    judge: JudgeOut | None
    generation_model: str
    generation_latency_ms: float | None
    retrieval_ms: float
