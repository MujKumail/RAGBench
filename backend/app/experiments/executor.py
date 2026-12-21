"""Runs experiment runs in the background, one at a time, inside the API process.

Why a single worker thread instead of a task queue (Celery, RQ): runs are CPU-bound
(embedding, reranking) and rate-limited (Groq), so running several at once would not be
faster; one thread keeps the system simple and needs no extra services. Progress lives in
PostgreSQL, so nothing is lost if the process stops: queued/running runs are marked
"interrupted" at the next startup and can be resumed.

Limitation: this assumes ONE API process. With several uvicorn workers each would have
its own queue; a shared task queue would then be needed.
"""

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Protocol

from app.core.config import get_settings
from app.core.database import SessionLocal
from app.embeddings.service import get_embedding_provider
from app.experiments.runner import RunnerDeps, execute_run, recover_interrupted_runs
from app.generation.llm_client import get_llm_client
from app.retrieval.reranker import get_reranker_provider
from app.services.index_service import get_index_store

logger = logging.getLogger(__name__)


class RunExecutor(Protocol):
    def start(self) -> None: ...
    def submit(self, run_id: int) -> None: ...
    def shutdown(self) -> None: ...


class ThreadRunExecutor:
    def __init__(self, deps: RunnerDeps) -> None:
        self._deps = deps
        self._pool: ThreadPoolExecutor | None = None
        self._stopping = threading.Event()
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._pool is not None:
                return
            self._stopping.clear()
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ragbench-run")
        try:
            with self._deps.session_scope() as db:
                count = recover_interrupted_runs(db)
            if count:
                logger.warning("Marked %s unfinished run(s) from a previous process as interrupted", count)
        except Exception:  # the database may be down at startup; the API still starts
            logger.exception("Could not check for interrupted runs")

    def submit(self, run_id: int) -> None:
        self.start()  # no-op when already started
        assert self._pool is not None
        self._pool.submit(self._work, run_id)

    def _work(self, run_id: int) -> None:
        try:
            execute_run(run_id, self._deps, self._stopping.is_set)
        except Exception:  # never let a run kill the worker thread
            logger.exception("Run %s crashed", run_id)

    def shutdown(self) -> None:
        """Stop after the current question; queued runs stay queued (-> interrupted)."""
        with self._lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            self._stopping.set()
            pool.shutdown(wait=True, cancel_futures=True)


@lru_cache
def get_run_executor() -> RunExecutor:
    """FastAPI dependency (overridden in tests with a synchronous executor)."""
    return ThreadRunExecutor(
        RunnerDeps(
            session_scope=SessionLocal,
            store=get_index_store(),
            embedding_provider=get_embedding_provider(),
            reranker_provider=get_reranker_provider(),
            llm=get_llm_client(),
            settings=get_settings(),
        )
    )
