"""Question answering over uploaded documents, and the prompt template catalogue."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.embeddings.service import EmbeddingProvider, get_embedding_provider
from app.generation.llm_client import LLMClient, get_llm_client
from app.generation.prompts import get_prompt, list_versions
from app.retrieval.reranker import RerankerProvider, get_reranker_provider
from app.schemas.rag import (
    AnswerRequest,
    AnswerResponse,
    GenerationOut,
    PromptOut,
    RetrievalSummary,
    SourceOut,
)
from app.services import document_service, rag_service
from app.services.index_service import IndexStore, get_index_store

router = APIRouter(tags=["rag"])


@router.post("/rag/answer", response_model=AnswerResponse)
def answer(
    body: AnswerRequest,
    db: Session = Depends(get_db),
    store: IndexStore = Depends(get_index_store),
    provider: EmbeddingProvider = Depends(get_embedding_provider),
    reranker_provider: RerankerProvider = Depends(get_reranker_provider),
    llm: LLMClient = Depends(get_llm_client),
    settings: Settings = Depends(get_settings),
) -> AnswerResponse:
    """Retrieve relevant chunks, then ask the LLM to answer using only those chunks."""
    result = rag_service.answer_question(
        db, store, provider, reranker_provider, llm,
        question=body.query,
        document_ids=body.document_ids,
        chunking=document_service.make_chunking_config(body.chunk_size, body.chunk_overlap),
        embedding_model=body.embedding_model,
        top_k=body.top_k,
        rerank=body.rerank,
        reranker_model=body.reranker_model or settings.default_reranker_model,
        candidate_k=body.candidate_k,
        config=rag_service.generation_config(
            settings,
            model=body.llm_model,
            prompt_version=body.prompt_version,
            temperature=body.temperature,
            max_completion_tokens=body.max_completion_tokens,
            seed=body.seed,
            reasoning_effort=body.reasoning_effort,
        ),
    )
    gen, ret = result.generation, result.retrieval
    cited = set(gen.cited_numbers)
    return AnswerResponse(
        question=result.question,
        answer=gen.answer,
        insufficient_context=gen.insufficient_context,
        sources=[
            SourceOut(
                number=s.number,
                chunk_id=s.chunk.chunk_id,
                document_id=s.chunk.document_id,
                filename=s.chunk.filename,
                page_number=s.chunk.page_number,
                similarity=s.chunk.similarity,
                rerank_score=s.chunk.rerank_score,
                cited=s.number in cited,
                content=s.chunk.content,
            )
            for s in gen.sources
        ],
        invalid_citation_numbers=gen.invalid_citation_numbers,
        context_truncated=gen.context_truncated,
        retrieval=RetrievalSummary(
            embedding_model=ret.embedding_model,
            reranker_model=ret.reranker_model,
            top_k=ret.top_k,
            chunks_retrieved=len(ret.results),
            indexes_built=result.indexes_built,
            embed_ms=ret.embed_ms,
            search_ms=ret.search_ms,
            rerank_ms=ret.rerank_ms,
            total_ms=ret.total_ms,
        ),
        generation=GenerationOut(
            llm_called=gen.llm_called,
            model=gen.model,
            model_returned=gen.model_returned,
            system_fingerprint=gen.system_fingerprint,
            prompt_version=gen.prompt_version,
            prompt_sha256=gen.prompt_sha256,
            finish_reason=gen.finish_reason,
            prompt_tokens=gen.prompt_tokens,
            completion_tokens=gen.completion_tokens,
            reasoning_tokens=gen.reasoning_tokens,
            total_tokens=gen.total_tokens,
            latency_ms=gen.latency_ms,
            attempts=gen.attempts,
        ),
        total_ms=result.total_ms,
    )


@router.get("/prompts", response_model=list[PromptOut])
def list_prompts() -> list[PromptOut]:
    prompts = [get_prompt(v) for v in list_versions()]
    return [
        PromptOut(version=p.version, description=p.description, sha256=p.sha256,
                  system=p.system, user=p.user)
        for p in prompts
    ]
