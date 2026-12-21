"""End-to-end RAG: retrieve chunks for a question, then generate a grounded answer."""

import time
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.embeddings.service import EmbeddingProvider
from app.generation.generator import GenerationConfig, GenerationResult, generate_answer
from app.generation.llm_client import LLMClient
from app.ingestion.chunker import ChunkingConfig
from app.retrieval.reranker import RerankerProvider
from app.services import retrieval_service
from app.services.index_service import IndexStore
from app.services.retrieval_service import RetrievalResult


@dataclass(frozen=True)
class RagAnswer:
    question: str
    retrieval: RetrievalResult
    generation: GenerationResult
    indexes_built: int
    total_ms: float


def generation_config(
    settings: Settings,
    *,
    model: str | None = None,
    prompt_version: str | None = None,
    temperature: float | None = None,
    max_completion_tokens: int | None = None,
    seed: int | None = None,
    reasoning_effort: str | None = None,
) -> GenerationConfig:
    """Request values win; anything not given falls back to the configured defaults."""
    return GenerationConfig(
        model=model or settings.groq_model,
        prompt_version=prompt_version or settings.default_prompt_version,
        temperature=settings.llm_temperature if temperature is None else temperature,
        max_completion_tokens=max_completion_tokens or settings.llm_max_completion_tokens,
        seed=seed,
        reasoning_effort=reasoning_effort or settings.groq_reasoning_effort or None,
        max_context_chars=settings.llm_max_context_chars,
    )


def answer_question(
    db: Session,
    store: IndexStore,
    provider: EmbeddingProvider,
    reranker_provider: RerankerProvider,
    llm: LLMClient,
    *,
    question: str,
    document_ids: list[int],
    chunking: ChunkingConfig,
    embedding_model: str,
    top_k: int,
    rerank: bool,
    reranker_model: str | None,
    candidate_k: int | None,
    config: GenerationConfig,
) -> RagAnswer:
    started = time.perf_counter()
    collection = retrieval_service.prepare_collection(
        db, store, provider, document_ids, chunking, embedding_model
    )
    retrieval = retrieval_service.retrieve(
        db, provider, reranker_provider, collection, question,
        top_k=top_k, rerank=rerank, reranker_model=reranker_model, candidate_k=candidate_k,
    )
    generation = generate_answer(llm, retrieval.query, retrieval.results, config)
    return RagAnswer(
        question=retrieval.query,
        retrieval=retrieval,
        generation=generation,
        indexes_built=collection.indexes_built,
        total_ms=(time.perf_counter() - started) * 1000,
    )
