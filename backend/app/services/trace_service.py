"""One question through the whole pipeline, with what happened at every stage.

Powers the "Try a question" page: split -> search -> rerank -> prompt -> answer -> grade.
It reuses the same functions as experiments, so what it shows is what runs do; it only
records more along the way (all search candidates, the exact prompt, the judge's claims).

Generation and grading are optional, because each costs an LLM request. Identical
temperature-0 requests are answered from the LLM cache when use_cache is on, so replaying
a question from a finished run costs nothing.
"""

import time
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import InvalidInputError, NotFoundError
from app.embeddings.registry import get_embedding_spec
from app.embeddings.service import EmbeddingProvider
from app.evaluation.judge import JudgeConfig, JudgeResult, JudgeSource, judge_answer
from app.evaluation.retrieval_metrics import RetrievalScores, score_question
from app.generation.generator import GenerationConfig, GenerationResult, format_context, generate_answer
from app.generation.llm_cache import CachingLLMClient
from app.generation.llm_client import LLMClient
from app.generation.prompts import get_prompt
from app.ingestion.chunker import ChunkingConfig
from app.models import ChunkSet, Document, Question
from app.retrieval.reranker import RerankerProvider
from app.services import dataset_service, retrieval_service
from app.services.index_service import IndexStore
from app.services.retrieval_service import RetrievalResult


@dataclass(frozen=True)
class TraceOptions:
    question: str
    question_id: int | None
    reference_answer: str
    document_ids: list[int]  # empty: every document
    chunking: ChunkingConfig
    embedding_model: str
    top_k: int
    rerank: bool
    reranker_model: str | None
    candidate_k: int | None
    generate: bool
    grade: bool
    use_cache: bool
    generation: GenerationConfig
    judge: JudgeConfig


@dataclass
class SplitStage:
    documents: list[dict]  # id, filename, page_count, chunk_count
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    indexes_built: int
    embedding_model: str
    dimensions: int


@dataclass
class AnswerKey:
    question_id: int
    question_key: str
    answerable: bool
    verified: bool
    reference_answer: str
    evidence: list[dict]  # page_number, quote, relevant_chunk_ids
    relevant_chunk_ids: list[str]
    scores: RetrievalScores


@dataclass
class Trace:
    question: str
    split: SplitStage
    retrieval: RetrievalResult
    answer_key: AnswerKey | None = None
    prompt_messages: list[dict[str, str]] | None = None
    generation: GenerationResult | None = None
    judge: JudgeResult | None = None
    llm_requests: int = 0  # requests actually sent to the provider (cache hits excluded)
    notes: list[str] = field(default_factory=list)
    total_ms: float = 0.0


def _answer_key(
    db: Session, question_id: int, chunking: ChunkingConfig, retrieved: list[str], top_k: int
) -> AnswerKey:
    question = db.get(Question, question_id)
    if question is None:
        raise NotFoundError(f"Question {question_id} not found")
    dataset = dataset_service.get_dataset(db, question.dataset_id)
    question = next(q for q in dataset.questions if q.id == question_id)
    by_passage = dataset_service.relevant_chunks_by_question(db, dataset, chunking)[question.id]
    relevant = sorted(set().union(*by_passage)) if by_passage else []
    return AnswerKey(
        question_id=question.id,
        question_key=question.question_key,
        answerable=question.answerable,
        verified=question.verified,
        reference_answer=question.reference_answer,
        evidence=[
            {"page_number": e.page_number, "quote": e.quote, "relevant_chunk_ids": sorted(chunks)}
            for e, chunks in zip(question.evidence, by_passage, strict=True)
        ],
        relevant_chunk_ids=relevant,
        scores=score_question(retrieved, by_passage, top_k),
    )


def trace_question(
    db: Session,
    store: IndexStore,
    provider: EmbeddingProvider,
    reranker_provider: RerankerProvider,
    llm: LLMClient,
    settings: Settings,
    options: TraceOptions,
) -> Trace:
    started = time.perf_counter()
    question_text = options.question.strip()
    reference = options.reference_answer
    question_row: Question | None = None
    if options.question_id is not None:
        question_row = db.get(Question, options.question_id)
        if question_row is None:
            raise NotFoundError(f"Question {options.question_id} not found")
        question_text = question_text or question_row.question
        reference = reference or question_row.reference_answer
    if not question_text:
        raise InvalidInputError("Type a question, or pick one from a dataset")
    if options.grade and not options.generate:
        raise InvalidInputError("Grading needs an answer: turn on answer writing too")

    document_ids = options.document_ids or list(db.scalars(select(Document.id).order_by(Document.id)))
    if not document_ids:
        raise InvalidInputError("Upload a document first")

    # ① split (chunk sets are created if missing) and index
    collection = retrieval_service.prepare_collection(
        db, store, provider, document_ids, options.chunking, options.embedding_model
    )
    chunk_sets = {cs.id: cs for cs in db.scalars(
        select(ChunkSet).where(ChunkSet.id.in_([s.chunk_set_id for s in collection.shards])))}
    documents = {d.id: d for d in db.scalars(select(Document).where(Document.id.in_(document_ids)))}
    split = SplitStage(
        documents=[
            {"id": s.document_id, "filename": documents[s.document_id].filename,
             "page_count": documents[s.document_id].page_count,
             "chunk_count": chunk_sets[s.chunk_set_id].chunk_count}
            for s in collection.shards
        ],
        chunk_size=options.chunking.chunk_size,
        chunk_overlap=options.chunking.chunk_overlap,
        chunk_count=sum(cs.chunk_count for cs in chunk_sets.values()),
        indexes_built=collection.indexes_built,
        embedding_model=options.embedding_model,
        dimensions=get_embedding_spec(options.embedding_model).dimension,
    )

    # ② search and ③ rerank
    retrieval = retrieval_service.retrieve(
        db, provider, reranker_provider, collection, question_text,
        top_k=options.top_k, rerank=options.rerank,
        reranker_model=options.reranker_model, candidate_k=options.candidate_k,
    )
    trace = Trace(question=retrieval.query, split=split, retrieval=retrieval)

    if question_row is not None:
        trace.answer_key = _answer_key(
            db, question_row.id, options.chunking, [c.chunk_id for c in retrieval.results], options.top_k
        )

    # ④ prompt and ⑤ answer
    if options.generate:
        client: LLMClient = CachingLLMClient(llm, db) if options.use_cache else llm
        generation = generate_answer(client, retrieval.query, retrieval.results, options.generation)
        trace.generation = generation
        if generation.llm_called:
            # The exact messages the model received, rebuilt the way generate_answer builds them.
            prompt = get_prompt(generation.prompt_version)
            trace.prompt_messages = prompt.render(
                context=format_context(generation.sources, prompt.source_label), question=retrieval.query
            )
            trace.llm_requests += 0 if generation.cached else 1

        # ⑥ grade
        if options.grade:
            if generation.insufficient_context:
                trace.notes.append("Not graded: the model said the sources do not contain the answer.")
            else:
                label = get_prompt(generation.prompt_version).label
                trace.judge = judge_answer(
                    client,
                    question=retrieval.query,
                    answer=generation.answer,
                    sources=[JudgeSource(label(s.number), s.chunk.content) for s in generation.sources],
                    reference_answer=reference,
                    config=options.judge,
                )
                trace.llm_requests += 0 if trace.judge.cached else 1

    trace.total_ms = (time.perf_counter() - started) * 1000
    return trace
