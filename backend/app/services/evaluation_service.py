"""Evaluate retrieval over a whole dataset (free: no LLM), and one question end to end.

These are the building blocks; persisted, background experiment runs over a whole
dataset live in app/experiments/runner.py and reuse them.
"""

from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.core.exceptions import InvalidInputError, NotFoundError
from app.embeddings.service import EmbeddingProvider
from app.evaluation.judge import JudgeConfig, JudgeResult, JudgeSource, judge_answer
from app.evaluation.retrieval_metrics import RetrievalScores, mean_or_none, score_question
from app.generation.generator import GenerationConfig, GenerationResult, generate_answer
from app.generation.llm_client import LLMClient
from app.generation.prompts import get_prompt
from app.ingestion.chunker import ChunkingConfig
from app.models import Dataset, Question
from app.retrieval.reranker import RerankerProvider
from app.services import dataset_service, retrieval_service
from app.services.index_service import IndexStore
from app.services.retrieval_service import PreparedCollection, RetrievalResult


@dataclass(frozen=True)
class RetrievalSettings:
    document_ids: list[int] | None  # None: the documents the dataset's evidence comes from
    chunking: ChunkingConfig
    embedding_model: str
    top_k: int
    rerank: bool
    reranker_model: str | None
    candidate_k: int | None


@dataclass
class QuestionRetrievalEval:
    question_id: int
    question_key: str
    question: str
    answerable: bool
    verified: bool
    retrieved_chunk_ids: list[str]
    relevant_chunk_ids: list[str]
    scores: RetrievalScores
    pre_rerank_scores: RetrievalScores | None
    retrieval_ms: float


@dataclass
class RetrievalEvaluation:
    dataset_id: int
    dataset_version: int
    questions: list[QuestionRetrievalEval]
    averages: dict[str, float | None] = field(default_factory=dict)
    pre_rerank_averages: dict[str, float | None] | None = None
    labelled_questions: int = 0  # questions with ground truth (included in averages)
    unverified_questions: int = 0
    mean_retrieval_ms: float | None = None


METRICS = ("precision_at_k", "recall_at_k", "evidence_recall_at_k", "reciprocal_rank")


def _averages(scores: list[RetrievalScores]) -> dict[str, float | None]:
    return {m: mean_or_none([getattr(s, m) for s in scores])[0] for m in METRICS}


def _select_questions(dataset: Dataset, verified_only: bool) -> list[Question]:
    questions = [q for q in dataset.questions if q.verified or not verified_only]
    if not questions:
        raise InvalidInputError(
            "No questions to evaluate" + (" (none are verified yet)" if verified_only else "")
        )
    return questions


def prepare(
    db: Session,
    store: IndexStore,
    provider: EmbeddingProvider,
    dataset: Dataset,
    settings: RetrievalSettings,
) -> PreparedCollection:
    evidence_docs = {e.document_id for q in dataset.questions for e in q.evidence}
    document_ids = settings.document_ids or sorted(evidence_docs)
    if not document_ids:
        raise InvalidInputError("Give document_ids: the dataset has no evidence passages")
    missing = evidence_docs - set(document_ids)
    if missing:
        raise InvalidInputError(
            f"Evidence comes from document(s) {sorted(missing)} that are not in document_ids; "
            "recall would be meaningless"
        )
    return retrieval_service.prepare_collection(
        db, store, provider, document_ids, settings.chunking, settings.embedding_model
    )


def evaluate_retrieval(
    db: Session,
    store: IndexStore,
    provider: EmbeddingProvider,
    reranker_provider: RerankerProvider,
    dataset_id: int,
    settings: RetrievalSettings,
    verified_only: bool = False,
) -> RetrievalEvaluation:
    dataset = dataset_service.get_dataset(db, dataset_id)
    questions = _select_questions(dataset, verified_only)
    collection = prepare(db, store, provider, dataset, settings)
    relevant = dataset_service.relevant_chunks_by_question(db, dataset, settings.chunking)

    results: list[QuestionRetrievalEval] = []
    for q in questions:
        r = retrieval_service.retrieve(
            db, provider, reranker_provider, collection, q.question,
            top_k=settings.top_k, rerank=settings.rerank,
            reranker_model=settings.reranker_model, candidate_k=settings.candidate_k,
        )
        by_passage = relevant[q.id]
        retrieved = [c.chunk_id for c in r.results]
        results.append(
            QuestionRetrievalEval(
                question_id=q.id,
                question_key=q.question_key,
                question=q.question,
                answerable=q.answerable,
                verified=q.verified,
                retrieved_chunk_ids=retrieved,
                relevant_chunk_ids=sorted(set().union(*by_passage)) if by_passage else [],
                scores=score_question(retrieved, by_passage, settings.top_k),
                pre_rerank_scores=(
                    score_question([c.chunk_id for c in r.pre_rerank], by_passage, settings.top_k)
                    if r.pre_rerank is not None else None
                ),
                retrieval_ms=r.total_ms,
            )
        )

    evaluation = RetrievalEvaluation(
        dataset_id=dataset.id,
        dataset_version=dataset.version,
        questions=results,
        averages=_averages([r.scores for r in results]),
        labelled_questions=sum(1 for r in results if r.scores.precision_at_k is not None),
        unverified_questions=sum(1 for r in results if not r.verified),
        mean_retrieval_ms=mean_or_none([r.retrieval_ms for r in results])[0],
    )
    if settings.rerank:
        evaluation.pre_rerank_averages = _averages(
            [r.pre_rerank_scores for r in results if r.pre_rerank_scores is not None]
        )
    return evaluation


@dataclass
class QuestionAnswerEval:
    question: Question
    retrieval: RetrievalResult
    retrieval_scores: RetrievalScores
    generation: GenerationResult
    abstained: bool
    abstention_correct: bool  # abstained on an unanswerable question, or answered an answerable one
    judge: JudgeResult | None  # None when the answer was an abstention (nothing to judge)


def evaluate_question(
    db: Session,
    store: IndexStore,
    provider: EmbeddingProvider,
    reranker_provider: RerankerProvider,
    llm: LLMClient,
    question_id: int,
    settings: RetrievalSettings,
    generation: GenerationConfig,
    judge: JudgeConfig,
    collection: PreparedCollection | None = None,
) -> QuestionAnswerEval:
    """Retrieve, generate and judge one question (2 LLM calls; 1 if the model abstains)."""
    question = db.get(Question, question_id)
    if question is None:
        raise NotFoundError(f"Question {question_id} not found")
    dataset = dataset_service.get_dataset(db, question.dataset_id)
    question = next(q for q in dataset.questions if q.id == question_id)
    collection = collection or prepare(db, store, provider, dataset, settings)
    by_passage = dataset_service.relevant_chunks_by_question(db, dataset, settings.chunking)[question.id]

    r = retrieval_service.retrieve(
        db, provider, reranker_provider, collection, question.question,
        top_k=settings.top_k, rerank=settings.rerank,
        reranker_model=settings.reranker_model, candidate_k=settings.candidate_k,
    )
    answer = evaluate_answer(llm, question, r, generation, judge)
    return QuestionAnswerEval(
        question=question,
        retrieval=r,
        retrieval_scores=score_question([c.chunk_id for c in r.results], by_passage, settings.top_k),
        generation=answer.generation,
        abstained=answer.abstained,
        abstention_correct=answer.abstention_correct,
        judge=answer.judge,
    )


@dataclass
class AnswerEval:
    generation: GenerationResult
    abstained: bool
    abstention_correct: bool
    judge: JudgeResult | None


def evaluate_answer(
    llm: LLMClient,
    question: Question,
    retrieval: RetrievalResult,
    generation: GenerationConfig,
    judge: JudgeConfig,
) -> AnswerEval:
    """Generate an answer from retrieved chunks, then judge it (skipped for abstentions).

    Abstention is scored deterministically: abstaining is correct exactly when the
    question is unanswerable. No judge call is spent on an abstention.
    """
    gen = generate_answer(llm, question.question, retrieval.results, generation)
    judged: JudgeResult | None = None
    if not gen.insufficient_context:
        label = get_prompt(generation.prompt_version).label
        judged = judge_answer(
            llm,
            question=question.question,
            answer=gen.answer,
            sources=[JudgeSource(label(s.number), s.chunk.content) for s in gen.sources],
            reference_answer=question.reference_answer,
            config=judge,
        )
    return AnswerEval(
        generation=gen,
        abstained=gen.insufficient_context,
        abstention_correct=gen.insufficient_context != question.answerable,
        judge=judged,
    )
