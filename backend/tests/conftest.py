"""Shared pytest fixtures.

All database tests use the separate test database (POSTGRES_TEST_DB), which is migrated to
the latest schema once per test session. Each test runs inside a transaction that is rolled
back afterwards, so tests are isolated and leave no data behind. Uploaded files go to a
per-test temporary folder.
"""

import hashlib
import re
from argparse import Namespace
from collections.abc import Callable, Iterator, Sequence
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from alembic import command
from alembic.config import Config
from app.core.config import get_settings
from app.core.database import build_engine, get_db
from app.embeddings.registry import (
    EmbeddingModelSpec,
    RerankerModelSpec,
    get_embedding_spec,
    get_reranker_spec,
)
from app.embeddings.service import get_embedding_provider
from app.experiments.executor import ThreadRunExecutor, get_run_executor
from app.experiments.runner import RunnerDeps, execute_run
from app.generation.llm_client import LLMCompletion, get_llm_client
from app.retrieval.reranker import get_reranker_provider
from app.services.index_service import IndexStore, get_index_store, index_cache
from app.services.storage import DocumentStorage, get_storage

BACKEND_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def test_engine() -> Iterator[Engine]:
    settings = get_settings()
    if settings.postgres_test_db == settings.postgres_db:
        pytest.exit("POSTGRES_TEST_DB must differ from POSTGRES_DB; refusing to run tests.")

    alembic_cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    alembic_cfg.cmd_opts = Namespace(x=["db=test"])  # same as: alembic -x db=test upgrade head
    command.upgrade(alembic_cfg, "head")

    engine = build_engine(settings.database_url(settings.postgres_test_db))
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(test_engine: Engine) -> Iterator[Session]:
    """A session whose work is rolled back at the end of the test, even if it commits."""
    connection = test_engine.connect()
    transaction = connection.begin()
    # create_savepoint: session.commit()/rollback() act on a savepoint inside the outer transaction.
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


@pytest.fixture
def storage(tmp_path: Path) -> DocumentStorage:
    return DocumentStorage(tmp_path / "documents")


class FakeEmbedder:
    """Deterministic stand-in for a real model: hashed bag-of-words, L2-normalised.

    Texts sharing words get similar vectors, so retrieval behaves sensibly in tests
    without downloading or running a neural model.
    """

    def __init__(self, spec: EmbeddingModelSpec) -> None:
        self.spec = spec
        self.documents_embedded = 0

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.spec.dimension, dtype=np.float32)
        for word in re.findall(r"[a-z]+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.spec.dimension] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.documents_embedded += len(texts)
        if not texts:
            return np.empty((0, self.spec.dimension), dtype=np.float32)
        return np.stack([self._vector(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


class FakeEmbeddingProvider:
    def __init__(self) -> None:
        self.embedders: dict[str, FakeEmbedder] = {}

    def get(self, key: str) -> FakeEmbedder:
        spec = get_embedding_spec(key)
        return self.embedders.setdefault(key, FakeEmbedder(spec))


class FakeReranker:
    """Scores a text by how often it contains the word 'database' (easy to reason about)."""

    def __init__(self, spec: RerankerModelSpec) -> None:
        self.spec = spec

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(t.lower().count("database")) for t in texts]


class FakeRerankerProvider:
    def get(self, key: str) -> FakeReranker:
        return FakeReranker(get_reranker_spec(key))


class FakeLLMClient:
    """Records each call and returns a scripted answer (default cites source [S1])."""

    def __init__(self) -> None:
        self.answer = "RAG uses a DPR retriever [S1]."
        self.queue: list[str | Exception] = []  # taken first; an Exception is raised
        self.error: Exception | None = None
        self.calls: list[dict] = []

    def complete(self, messages, **kwargs) -> LLMCompletion:
        self.calls.append({"messages": messages, **kwargs})
        if self.error is not None:
            raise self.error
        text = self.queue.pop(0) if self.queue else self.answer
        if isinstance(text, Exception):  # lets a test fail one specific call
            raise text
        return LLMCompletion(
            text=text, finish_reason="stop", model=kwargs["model"],
            system_fingerprint="fp_test", prompt_tokens=100, completion_tokens=10,
            reasoning_tokens=None, total_tokens=110, latency_ms=5.0, attempts=1,
        )


@pytest.fixture
def llm() -> FakeLLMClient:
    return FakeLLMClient()


@pytest.fixture
def index_store(tmp_path: Path) -> IndexStore:
    index_cache.clear()
    return IndexStore(tmp_path / "vector_store")


@pytest.fixture
def embedding_provider() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider()


class InlineRunExecutor:
    """Runs experiment runs synchronously inside the request, in the test transaction.

    With auto=False runs are only recorded (they stay queued), e.g. to test cancelling."""

    def __init__(self, deps: RunnerDeps) -> None:
        self.deps = deps
        self.auto = True
        self.submitted: list[int] = []
        self.started = False

    def start(self) -> None:
        self.started = True

    def submit(self, run_id: int) -> None:
        self.submitted.append(run_id)
        if self.auto:
            execute_run(run_id, self.deps)

    def shutdown(self) -> None:
        pass


class NullRunExecutor:
    """For tests that start the app without the usual fixtures: accepts nothing, runs nothing."""

    def start(self) -> None:
        pass

    def submit(self, run_id: int) -> None:
        raise AssertionError("this test client cannot execute runs")

    def shutdown(self) -> None:
        pass


@pytest.fixture(autouse=True)
def forbid_real_run_executor(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real executor works on the development database, so tests must never start it."""

    def refuse(*_args, **_kwargs):
        raise AssertionError("Tests must override get_run_executor (see NullRunExecutor)")

    monkeypatch.setattr(ThreadRunExecutor, "start", refuse)
    monkeypatch.setattr(ThreadRunExecutor, "submit", refuse)


@pytest.fixture
def test_settings():
    """Fixed LLM settings, independent of the developer's .env."""
    return get_settings().model_copy(update={"groq_model": "test-model", "groq_reasoning_effort": ""})


@pytest.fixture
def run_executor(
    db_session: Session,
    index_store: IndexStore,
    embedding_provider: "FakeEmbeddingProvider",
    llm: "FakeLLMClient",
    test_settings,
) -> InlineRunExecutor:
    return InlineRunExecutor(RunnerDeps(
        session_scope=lambda: nullcontext(db_session),  # the test session; never closed here
        store=index_store,
        embedding_provider=embedding_provider,
        reranker_provider=FakeRerankerProvider(),
        llm=llm,
        settings=test_settings,
    ))


@pytest.fixture
def client(
    db_session: Session,
    storage: DocumentStorage,
    index_store: IndexStore,
    embedding_provider: FakeEmbeddingProvider,
    llm: FakeLLMClient,
    test_settings,
    run_executor: InlineRunExecutor,
) -> Iterator[TestClient]:
    # Imported here so pure unit tests (chunker, cleaner) do not need the whole app.
    from app.main import app

    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_index_store] = lambda: index_store
    app.dependency_overrides[get_embedding_provider] = lambda: embedding_provider
    app.dependency_overrides[get_reranker_provider] = FakeRerankerProvider
    app.dependency_overrides[get_llm_client] = lambda: llm
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_run_executor] = lambda: run_executor
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def make_pdf() -> Callable[..., bytes]:
    """Build a real PDF in memory. Each string becomes one page; '' makes a blank page."""
    import pymupdf

    def _make(*pages: str) -> bytes:
        doc = pymupdf.open()
        for text in pages:
            page = doc.new_page()
            if text:
                overflow = page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontsize=10)
                assert overflow >= 0, "test text does not fit on one page"
        data = doc.tobytes()
        doc.close()
        return data

    return _make
