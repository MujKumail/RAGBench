from datetime import datetime

from pydantic import BaseModel, Field, model_validator

from app.ingestion.chunker import MAX_CHUNK_SIZE, MIN_CHUNK_SIZE
from app.services.retrieval_service import MAX_CANDIDATE_K, MAX_TOP_K


class EmbeddingModelOut(BaseModel):
    key: str
    hf_name: str
    revision: str
    dimension: int
    max_seq_length: int
    query_prefix: str


class RerankerModelOut(BaseModel):
    key: str
    hf_name: str
    revision: str


class ModelsOut(BaseModel):
    embedding_models: list[EmbeddingModelOut]
    reranker_models: list[RerankerModelOut]
    default_reranker_model: str


class ChunkingParams(BaseModel):
    chunk_size: int = Field(400, ge=MIN_CHUNK_SIZE, le=MAX_CHUNK_SIZE)
    chunk_overlap: int = Field(80, ge=0)

    @model_validator(mode="after")
    def overlap_smaller_than_size(self) -> "ChunkingParams":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class IndexCreate(ChunkingParams):
    document_id: int
    embedding_model: str


class IndexOut(BaseModel):
    id: int
    document_id: int
    chunk_set_id: int
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    model_revision: str
    dimension: int
    num_vectors: int
    build_seconds: float
    built_at: datetime
    built_now: bool = False


class SearchRequest(ChunkingParams):
    query: str = Field(min_length=1, max_length=2000)
    document_ids: list[int] = Field(min_length=1, max_length=100)
    embedding_model: str = "all-MiniLM-L6-v2"
    top_k: int = Field(5, ge=1, le=MAX_TOP_K)
    rerank: bool = False
    reranker_model: str | None = None  # default: DEFAULT_RERANKER_MODEL
    candidate_k: int | None = Field(None, ge=1, le=MAX_CANDIDATE_K)


class RetrievedChunkOut(BaseModel):
    rank: int
    chunk_id: str
    document_id: int
    filename: str
    page_number: int
    chunk_index: int
    start_char: int
    end_char: int
    content: str
    similarity: float
    rerank_score: float | None


class SearchResponse(BaseModel):
    query: str
    embedding_model: str
    reranker_model: str | None
    top_k: int
    candidate_k: int
    indexes_built: int
    results: list[RetrievedChunkOut]
    pre_rerank: list[RetrievedChunkOut] | None
    embed_ms: float
    search_ms: float
    rerank_ms: float | None
    total_ms: float
