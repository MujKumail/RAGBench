from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.retrieval import SearchRequest


class AnswerRequest(SearchRequest):
    """Retrieval settings (inherited) plus generation settings. Omitted values use .env defaults."""

    llm_model: str | None = Field(None, max_length=200)
    prompt_version: str | None = Field(None, pattern=r"^v\d+$")  # default: DEFAULT_PROMPT_VERSION
    temperature: float | None = Field(None, ge=0.0, le=2.0)
    max_completion_tokens: int | None = Field(None, ge=16, le=8192)
    seed: int | None = None
    reasoning_effort: Literal["low", "medium", "high"] | None = None


class SourceOut(BaseModel):
    number: int
    chunk_id: str
    document_id: int
    filename: str
    page_number: int
    similarity: float
    rerank_score: float | None
    cited: bool
    content: str


class RetrievalSummary(BaseModel):
    embedding_model: str
    reranker_model: str | None
    top_k: int
    chunks_retrieved: int
    indexes_built: int
    embed_ms: float
    search_ms: float
    rerank_ms: float | None
    total_ms: float


class GenerationOut(BaseModel):
    llm_called: bool
    model: str
    model_returned: str | None
    system_fingerprint: str | None
    prompt_version: str
    prompt_sha256: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None
    latency_ms: float | None
    attempts: int


class AnswerResponse(BaseModel):
    question: str
    answer: str
    insufficient_context: bool
    sources: list[SourceOut]
    invalid_citation_numbers: list[int]
    context_truncated: bool
    retrieval: RetrievalSummary
    generation: GenerationOut
    total_ms: float


class PromptOut(BaseModel):
    version: str
    description: str
    sha256: str
    system: str
    user: str
