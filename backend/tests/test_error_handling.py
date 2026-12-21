"""Unexpected failures must reach the browser as the usual JSON error, with no internals."""

from collections.abc import Callable, Iterator

import pytest
from fastapi.testclient import TestClient

from app.core.database import get_db
from app.embeddings.service import ModelLoadError, get_embedding_provider
from app.experiments.executor import get_run_executor
from app.main import app
from tests.conftest import NullRunExecutor

FRONTEND = "http://localhost:5173"


@pytest.fixture
def failing_client() -> Iterator[TestClient]:
    """A client that returns 500 responses instead of re-raising server errors."""
    app.dependency_overrides[get_run_executor] = NullRunExecutor
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c
    app.dependency_overrides.clear()


def _explode():
    raise RuntimeError("boom: password=hunter2 at C:\\secret\\path.py")


def test_unhandled_error_returns_generic_json_500(failing_client: TestClient) -> None:
    app.dependency_overrides[get_db] = _explode
    response = failing_client.get("/api/documents")
    assert response.status_code == 500
    assert response.json() == {"error": {"code": "internal_error", "message": "An internal error occurred"}}
    assert "hunter2" not in response.text
    assert "Traceback" not in response.text


def test_unhandled_error_keeps_cors_headers(failing_client: TestClient) -> None:
    """Without CORS headers the browser hides the 500 and the UI says the API is unreachable."""
    app.dependency_overrides[get_db] = _explode
    response = failing_client.get("/api/documents", headers={"Origin": FRONTEND})
    assert response.status_code == 500
    assert response.headers.get("access-control-allow-origin") == FRONTEND


def test_model_load_failure_returns_503(client: TestClient, make_pdf: Callable[..., bytes]) -> None:
    pdf = make_pdf("FAISS performs vector similarity search over embeddings. " * 5)
    doc = client.post("/api/documents/upload", files={"file": ("d.pdf", pdf, "application/pdf")})
    assert doc.status_code == 201, doc.text

    class BrokenProvider:
        def get(self, key: str):
            raise ModelLoadError(f"Could not load embedding model '{key}'")

    app.dependency_overrides[get_embedding_provider] = BrokenProvider
    response = client.post("/api/retrieval/search", json={"query": "anything", "document_ids": [doc.json()["id"]]})
    assert response.status_code == 503
    body = response.json()["error"]
    assert body["code"] == "model_unavailable"
    assert "Could not load" in body["message"]
