"""Execute one experiment run: every selected question, one at a time, results persisted.

Flow for each question:
  retrieve -> retrieval metrics (ground truth)          [mode "retrieval" stops here]
  -> generate answer -> judge (skipped for abstentions)  [mode "full"]
  -> store RunResult and commit (progress survives a crash)

Failure policy:
* A problem with one question's answer (the LLM returned an empty or unusable reply) is
  recorded on that question's result; the run continues.
* Anything that would fail every following question too (rate limit / daily quota,
  missing API key, rejected model, provider outage, internal error) stops the run with
  status "failed". Finished questions are kept; resuming continues with the rest, and
  questions that had errors are retried.
* Cancellation and server shutdown are checked between questions.
"""

import logging
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import AppError
from app.embeddings.service import EmbeddingProvider
from app.evaluation.retrieval_metrics import score_question
from app.experiments import analysis
from app.experiments.config import RunConfig, select_questions
from app.generation.llm_cache import CachingLLMClient
from app.generation.llm_client import LLMClient, LLMError, LLMResponseError
from app.models import ExperimentRun, Question, RunResult
from app.models.experiment import (
    ACTIVE_STATUSES,
    CANCELLED,
    COMPLETED,
    FAILED,
    INTERRUPTED,
    QUEUED,
    RUNNING,
)
from app.retrieval.reranker import RerankerProvider
from app.services import dataset_service, evaluation_service, retrieval_service
from app.services.index_service import IndexStore
from app.services.retrieval_service import PreparedCollection

logger = logging.getLogger(__name__)


@dataclass
class RunnerDeps:
    """Everything a run needs. The API's real singletons in production, fakes in tests."""

    session_scope: Callable[[], AbstractContextManager[Session]]
    store: IndexStore
    embedding_provider: EmbeddingProvider
    reranker_provider: RerankerProvider
    llm: LLMClient
    settings: Settings


class RunStopped(Exception):
    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _now() -> datetime:
    return datetime.now(UTC)


def recover_interrupted_runs(db: Session) -> int:
    """At startup: runs left queued/running by a previous server process never finish.

    They are marked interrupted rather than restarted automatically, so a restart never
    spends LLM quota without the user asking for it (they can resume the run).
    """
    runs = db.scalars(select(ExperimentRun).where(ExperimentRun.status.in_(ACTIVE_STATUSES))).all()
    for run in runs:
        run.status = INTERRUPTED
        run.error = "The server stopped before this run finished; resume it to continue"
        run.finished_at = _now()
    db.commit()
    return len(runs)


def execute_run(
    run_id: int, deps: RunnerDeps, should_stop: Callable[[], bool] = lambda: False
) -> None:
    with deps.session_scope() as db:
        run = db.get(ExperimentRun, run_id)
        if run is None or run.status != QUEUED:
            return  # cancelled while queued, or already handled
        run.status = RUNNING
        run.started_at = run.started_at or _now()
        run.finished_at = None
        run.error = None
        db.commit()
        logger.info("Run %s started (%s questions)", run_id, run.total_questions)

        try:
            _process(db, run, deps, should_stop)
        except RunStopped as stop:
            db.rollback()
            run.status, run.error = stop.status, stop.message
        except LLMError as exc:  # quota, key, model, outage: would fail every question
            db.rollback()
            run.status = FAILED
            run.error = f"{exc.message}. Finished questions are kept; resume the run to continue."
        except AppError as exc:
            db.rollback()
            run.status, run.error = FAILED, exc.message
        except Exception:
            db.rollback()
            logger.exception("Run %s failed", run_id)
            run.status, run.error = FAILED, "Internal error; see the server log"
        else:
            run.status = COMPLETED

        results = db.scalars(select(RunResult).where(RunResult.run_id == run.id)).all()
        summary = analysis.summarize(results, run.mode)
        summary["partial"] = run.status != COMPLETED
        run.summary = summary
        run.finished_at = _now()
        db.commit()
        logger.info("Run %s finished: %s", run_id, run.status)


def _check_stop(db: Session, run: ExperimentRun, should_stop: Callable[[], bool]) -> None:
    if should_stop():
        raise RunStopped(INTERRUPTED, "The server stopped during this run; resume it to continue")
    # A column query reads the database, not the session's cached object, so it sees a
    # cancel request made by an API call in another session.
    if db.scalar(select(ExperimentRun.cancel_requested).where(ExperimentRun.id == run.id)):
        raise RunStopped(CANCELLED, "Cancelled by user")


def _process(
    db: Session, run: ExperimentRun, deps: RunnerDeps, should_stop: Callable[[], bool]
) -> None:
    config = RunConfig.model_validate(run.config)
    dataset = dataset_service.get_dataset(db, run.experiment.dataset_id)
    questions = select_questions(dataset, config)

    # Resume: keep successful results, retry questions that had errors.
    db.execute(delete(RunResult).where(RunResult.run_id == run.id, RunResult.error.is_not(None)))
    done = set(db.scalars(select(RunResult.question_id).where(RunResult.run_id == run.id)))
    run.completed_questions = len(done)
    db.commit()

    retrieval = config.retrieval_settings()
    collection = evaluation_service.prepare(
        db, deps.store, deps.embedding_provider, dataset, retrieval
    )
    relevant = dataset_service.relevant_chunks_by_question(db, dataset, retrieval.chunking)
    db.commit()  # chunk sets / indexes created on first use

    llm: LLMClient = deps.llm
    if config.mode == "full" and config.use_cache:
        llm = CachingLLMClient(deps.llm, db)

    for question in questions:
        if question.id in done:
            continue
        _check_stop(db, run, should_stop)
        result = _evaluate(db, question, config, deps, collection, relevant[question.id], llm)
        result.run_id = run.id
        db.add(result)
        run.completed_questions += 1
        db.commit()


def _evaluate(
    db: Session,
    question: Question,
    config: RunConfig,
    deps: RunnerDeps,
    collection: PreparedCollection,
    by_passage: list[set[str]],
    llm: LLMClient,
) -> RunResult:
    r = retrieval_service.retrieve(
        db, deps.embedding_provider, deps.reranker_provider, collection, question.question,
        top_k=config.top_k, rerank=config.rerank,
        reranker_model=config.reranker_model, candidate_k=config.candidate_k if config.rerank else None,
    )
    retrieved = [c.chunk_id for c in r.results]
    scores = score_question(retrieved, by_passage, config.top_k)
    result = RunResult(
        question_id=question.id,
        question_key=question.question_key,
        answerable=question.answerable,
        verified=question.verified,
        retrieved_chunk_ids=retrieved,
        relevant_chunk_ids=sorted(set().union(*by_passage)) if by_passage else [],
        **asdict(scores),
        pre_rerank_scores=(
            asdict(score_question([c.chunk_id for c in r.pre_rerank], by_passage, config.top_k))
            if r.pre_rerank is not None else None
        ),
        retrieval_ms=r.total_ms,
    )
    if config.mode != "full":
        return result

    try:
        a = evaluation_service.evaluate_answer(
            llm, question, r, config.generation_config(), config.judge_config()
        )
    except LLMResponseError as exc:  # this question's answer was unusable; others may be fine
        result.error = exc.message
        return result

    g = a.generation
    result.answer = g.answer
    result.abstained = a.abstained
    result.abstention_correct = a.abstention_correct
    result.generation = {
        "model": g.model,
        "model_returned": g.model_returned,
        "system_fingerprint": g.system_fingerprint,
        "prompt_version": g.prompt_version,
        "prompt_sha256": g.prompt_sha256,
        "llm_called": g.llm_called,
        "cached": g.cached,
        "finish_reason": g.finish_reason,
        "prompt_tokens": g.prompt_tokens,
        "completion_tokens": g.completion_tokens,
        "reasoning_tokens": g.reasoning_tokens,
        "latency_ms": g.latency_ms,
        "attempts": g.attempts,
        "source_chunk_ids": [s.chunk.chunk_id for s in g.sources],
        "cited_sources": g.cited_numbers,
        "invalid_citations": g.invalid_citation_numbers,
        "context_truncated": g.context_truncated,
    }
    if a.judge is not None:
        j = a.judge
        result.faithfulness = j.faithfulness
        result.answer_relevance = j.answer_relevance
        result.context_relevance = j.context_relevance
        result.answer_correctness = j.answer_correctness
        result.judge = {
            k: v for k, v in asdict(j).items()
            if k not in ("faithfulness", "answer_relevance", "context_relevance", "answer_correctness")
        }
    return result
