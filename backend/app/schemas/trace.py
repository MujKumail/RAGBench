"""Request and response for POST /rag/trace: one question through every pipeline stage."""

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas.retrieval import ChunkingParams

# Smaller than the search limits: every chunk is shown on the page.
MAX_TRACE_TOP_K = 20
MAX_TRACE_CANDIDATES = 50


class TraceRequest(ChunkingParams):
    """Give a question, or the id of a dataset question (which also shows its answer key)."""

    question: str = Field("", max_length=2000)
    question_id: int | None = None
    reference_answer: str = Field("", max_length=5000)
    document_ids: list[int] = Field(default_factory=list, max_length=100)  # empty: all documents
    embedding_model: str = "all-MiniLM-L6-v2"
    top_k: int = Field(5, ge=1, le=MAX_TRACE_TOP_K)
    rerank: bool = True
    reranker_model: str | None = None
    candidate_k: int | None = Field(None, ge=1, le=MAX_TRACE_CANDIDATES)
    generate: bool = True
    grade: bool = False
    use_cache: bool = True
    llm_model: str | None = Field(None, max_length=200)
    prompt_version: str | None = Field(None, pattern=r"^v\d+$")
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    judge_model: str | None = Field(None, max_length=200)
    judge_prompt_version: str | None = Field(None, pattern=r"^v\d+$")

    @model_validator(mode="after")
    def question_given(self) -> "TraceRequest":
        if not self.question.strip() and self.question_id is None:
            raise ValueError("Give a question or a question_id")
        return self


class SplitOut(BaseModel):
    documents: list[dict[str, Any]]
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    indexes_built: int
    embedding_model: str
    dimensions: int


class TraceChunkOut(BaseModel):
    chunk_id: str
    document_id: int
    filename: str
    page_number: int
    content: str
    similarity: float
    search_rank: int
    rerank_score: float | None
    final_rank: int | None  # position among the chunks given to the model; None if left out
    relevant: bool | None  # answer evidence, when the question comes from a dataset


class SearchStageOut(BaseModel):
    embedding_model: str
    candidate_k: int
    top_k: int
    embed_ms: float
    search_ms: float
    candidates: list[TraceChunkOut]


class RerankStageOut(BaseModel):
    reranker_model: str
    rerank_ms: float | None


class AnswerKeyOut(BaseModel):
    question_id: int
    question_key: str
    answerable: bool
    verified: bool
    reference_answer: str
    evidence: list[dict[str, Any]]
    relevant_chunk_ids: list[str]
    scores: dict[str, float | None]


class PromptStageOut(BaseModel):
    version: str
    sha256: str
    messages: list[dict[str, str]]
    sources: list[dict[str, Any]]  # number, label, chunk_id, filename, page_number
    context_truncated: bool


class AnswerStageOut(BaseModel):
    llm_called: bool
    text: str
    insufficient_context: bool
    cited_numbers: list[int]
    invalid_citation_numbers: list[int]
    source_label: str  # e.g. "S{n}": how the answer cites sources
    model: str
    latency_ms: float | None
    cached: bool
    prompt_tokens: int | None
    completion_tokens: int | None


class GradeOut(BaseModel):
    faithfulness: float | None
    answer_relevance: float | None
    context_relevance: float | None
    answer_correctness: float | None
    claims: list[dict[str, Any]]
    context_judgements: list[dict[str, Any]]
    reasoning: str
    error: str | None
    model: str
    cached: bool


class TraceResponse(BaseModel):
    question: str
    split: SplitOut
    search: SearchStageOut
    rerank: RerankStageOut | None
    answer_key: AnswerKeyOut | None
    prompt: PromptStageOut | None
    answer: AnswerStageOut | None
    grade: GradeOut | None
    llm_requests: int
    notes: list[str]
    total_ms: float
