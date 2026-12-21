"""Question answering over uploaded documents, and the prompt template catalogue."""

from dataclasses import asdict

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.embeddings.service import EmbeddingProvider, get_embedding_provider
from app.evaluation.judge import JudgeConfig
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
from app.schemas.trace import (
    AnswerKeyOut,
    AnswerStageOut,
    GradeOut,
    PromptStageOut,
    RerankStageOut,
    SearchStageOut,
    SplitOut,
    TraceChunkOut,
    TraceRequest,
    TraceResponse,
)
from app.services import document_service, rag_service, trace_service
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


@router.post("/rag/trace", response_model=TraceResponse)
def trace(
    body: TraceRequest,
    db: Session = Depends(get_db),
    store: IndexStore = Depends(get_index_store),
    provider: EmbeddingProvider = Depends(get_embedding_provider),
    reranker_provider: RerankerProvider = Depends(get_reranker_provider),
    llm: LLMClient = Depends(get_llm_client),
    settings: Settings = Depends(get_settings),
) -> TraceResponse:
    """Run one question through every stage and report each one: how the documents were
    split, every search candidate, how reranking reordered them, the exact prompt, the
    answer and (optionally) the judge's grading. Up to 2 LLM requests; cached ones are free."""
    t = trace_service.trace_question(
        db, store, provider, reranker_provider, llm, settings,
        trace_service.TraceOptions(
            question=body.question,
            question_id=body.question_id,
            reference_answer=body.reference_answer,
            document_ids=body.document_ids,
            chunking=document_service.make_chunking_config(body.chunk_size, body.chunk_overlap),
            embedding_model=body.embedding_model,
            top_k=body.top_k,
            rerank=body.rerank,
            reranker_model=(body.reranker_model or settings.default_reranker_model) if body.rerank else None,
            candidate_k=body.candidate_k,
            generate=body.generate,
            grade=body.grade,
            use_cache=body.use_cache,
            generation=rag_service.generation_config(
                settings, model=body.llm_model, prompt_version=body.prompt_version,
                reasoning_effort=body.reasoning_effort,
            ),
            judge=JudgeConfig(
                model=body.judge_model or settings.judge_model,
                prompt_version=body.judge_prompt_version or settings.judge_prompt_version,
                max_completion_tokens=settings.judge_max_completion_tokens,
                reasoning_effort=settings.judge_reasoning_effort or None,
            ),
        ),
    )
    r = t.retrieval
    final = {c.chunk_id: c.rank for c in r.results}
    relevant = set(t.answer_key.relevant_chunk_ids) if t.answer_key else None
    g, j = t.generation, t.judge
    prompt = get_prompt(g.prompt_version) if g else None
    return TraceResponse(
        question=t.question,
        split=SplitOut(**asdict(t.split)),
        search=SearchStageOut(
            embedding_model=r.embedding_model,
            candidate_k=r.candidate_k,
            top_k=r.top_k,
            embed_ms=r.embed_ms,
            search_ms=r.search_ms,
            candidates=[
                TraceChunkOut(
                    chunk_id=c.chunk_id, document_id=c.document_id, filename=c.filename,
                    page_number=c.page_number, content=c.content, similarity=c.similarity,
                    search_rank=c.rank, rerank_score=c.rerank_score,
                    final_rank=final.get(c.chunk_id),
                    relevant=None if relevant is None else c.chunk_id in relevant,
                )
                for c in r.candidates
            ],
        ),
        rerank=RerankStageOut(reranker_model=r.reranker_model, rerank_ms=r.rerank_ms)
        if r.reranker_model else None,
        answer_key=AnswerKeyOut(
            **{k: v for k, v in asdict(t.answer_key).items() if k != "scores"},
            scores=asdict(t.answer_key.scores),
        ) if t.answer_key else None,
        prompt=PromptStageOut(
            version=g.prompt_version,
            sha256=g.prompt_sha256,
            messages=t.prompt_messages,
            sources=[
                {"number": s.number, "label": prompt.label(s.number), "chunk_id": s.chunk.chunk_id,
                 "filename": s.chunk.filename, "page_number": s.chunk.page_number}
                for s in g.sources
            ],
            context_truncated=g.context_truncated,
        ) if g and t.prompt_messages else None,
        answer=AnswerStageOut(
            llm_called=g.llm_called,
            text=g.answer,
            insufficient_context=g.insufficient_context,
            cited_numbers=g.cited_numbers,
            invalid_citation_numbers=g.invalid_citation_numbers,
            source_label=prompt.source_label,
            model=g.model_returned or g.model,
            latency_ms=g.latency_ms,
            cached=g.cached,
            prompt_tokens=g.prompt_tokens,
            completion_tokens=g.completion_tokens,
        ) if g else None,
        grade=GradeOut(
            faithfulness=j.faithfulness, answer_relevance=j.answer_relevance,
            context_relevance=j.context_relevance, answer_correctness=j.answer_correctness,
            claims=j.claims, context_judgements=j.context_judgements, reasoning=j.reasoning,
            error=j.error, model=j.model, cached=j.cached,
        ) if j else None,
        llm_requests=t.llm_requests,
        notes=t.notes,
        total_ms=t.total_ms,
    )
