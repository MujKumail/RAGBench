"""Evaluation endpoints: dataset-wide retrieval metrics, and one question end to end."""

from dataclasses import asdict

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.embeddings.service import EmbeddingProvider, get_embedding_provider
from app.evaluation.judge import JudgeConfig
from app.generation.llm_client import LLMClient, get_llm_client
from app.retrieval.reranker import RerankerProvider, get_reranker_provider
from app.schemas.evaluation import (
    JudgeOut,
    QuestionEvalRequest,
    QuestionEvalResponse,
    QuestionRetrievalOut,
    RetrievalConfigIn,
    RetrievalEvalRequest,
    RetrievalEvalResponse,
    ScoresOut,
)
from app.services import document_service, evaluation_service, rag_service
from app.services.evaluation_service import RetrievalSettings
from app.services.index_service import IndexStore, get_index_store

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


def _settings(body: RetrievalConfigIn, settings: Settings) -> RetrievalSettings:
    return RetrievalSettings(
        document_ids=body.document_ids,
        chunking=document_service.make_chunking_config(body.chunk_size, body.chunk_overlap),
        embedding_model=body.embedding_model,
        top_k=body.top_k,
        rerank=body.rerank,
        reranker_model=body.reranker_model or settings.default_reranker_model,
        candidate_k=body.candidate_k,
    )


@router.post("/retrieval", response_model=RetrievalEvalResponse)
def evaluate_retrieval(
    body: RetrievalEvalRequest,
    db: Session = Depends(get_db),
    store: IndexStore = Depends(get_index_store),
    provider: EmbeddingProvider = Depends(get_embedding_provider),
    reranker_provider: RerankerProvider = Depends(get_reranker_provider),
    settings: Settings = Depends(get_settings),
) -> RetrievalEvalResponse:
    """Precision@K, Recall@K, evidence recall and MRR over a dataset. Uses no LLM calls."""
    result = evaluation_service.evaluate_retrieval(
        db, store, provider, reranker_provider, body.dataset_id, _settings(body, settings),
        verified_only=body.verified_only,
    )
    return RetrievalEvalResponse(
        dataset_id=result.dataset_id,
        dataset_version=result.dataset_version,
        top_k=body.top_k,
        averages=ScoresOut(**result.averages),
        pre_rerank_averages=(
            ScoresOut(**result.pre_rerank_averages) if result.pre_rerank_averages else None
        ),
        labelled_questions=result.labelled_questions,
        unverified_questions=result.unverified_questions,
        mean_retrieval_ms=result.mean_retrieval_ms,
        questions=[
            QuestionRetrievalOut(
                **{k: v for k, v in asdict(q).items() if k not in ("scores", "pre_rerank_scores")},
                scores=ScoresOut(**asdict(q.scores)),
                pre_rerank_scores=(
                    ScoresOut(**asdict(q.pre_rerank_scores)) if q.pre_rerank_scores else None
                ),
            )
            for q in result.questions
        ],
    )


@router.post("/question", response_model=QuestionEvalResponse)
def evaluate_question(
    body: QuestionEvalRequest,
    db: Session = Depends(get_db),
    store: IndexStore = Depends(get_index_store),
    provider: EmbeddingProvider = Depends(get_embedding_provider),
    reranker_provider: RerankerProvider = Depends(get_reranker_provider),
    llm: LLMClient = Depends(get_llm_client),
    settings: Settings = Depends(get_settings),
) -> QuestionEvalResponse:
    """Retrieve, generate and judge one dataset question. Uses 2 LLM calls (1 if it abstains)."""
    result = evaluation_service.evaluate_question(
        db, store, provider, reranker_provider, llm, body.question_id,
        _settings(body, settings),
        rag_service.generation_config(
            settings, model=body.llm_model, prompt_version=body.prompt_version,
            reasoning_effort=body.reasoning_effort,
        ),
        JudgeConfig(
            model=body.judge_model or settings.judge_model,
            prompt_version=body.judge_prompt_version or settings.judge_prompt_version,
            max_completion_tokens=settings.judge_max_completion_tokens,
            reasoning_effort=settings.judge_reasoning_effort or None,
        ),
    )
    j = result.judge
    return QuestionEvalResponse(
        question_key=result.question.question_key,
        question=result.question.question,
        reference_answer=result.question.reference_answer,
        answerable=result.question.answerable,
        answer=result.generation.answer,
        abstained=result.abstained,
        abstention_correct=result.abstention_correct,
        retrieved_chunk_ids=[c.chunk_id for c in result.retrieval.results],
        retrieval_scores=ScoresOut(**asdict(result.retrieval_scores)),
        judge=JudgeOut(**{k: v for k, v in asdict(j).items() if k not in (
            "prompt_sha256", "prompt_tokens", "completion_tokens")}) if j else None,
        generation_model=result.generation.model,
        generation_latency_ms=result.generation.latency_ms,
        retrieval_ms=result.retrieval.total_ms,
    )
