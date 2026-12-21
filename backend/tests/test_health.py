from collections.abc import Iterator

from fastapi.testclient import TestClient
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session

from app.core.database import build_engine, get_db
from app.experiments.executor import get_run_executor
from app.main import app
from tests.conftest import NullRunExecutor


def test_health_ok(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"


def test_health_reports_unavailable_database() -> None:
    """PostgreSQL connection failure: 503 with a generic message, no internal details."""
    # Nothing listens on port 1, so connecting fails fast.
    bad_url = URL.create("postgresql+psycopg", username="x", password="secret-pw",
                         host="127.0.0.1", port=1, database="x")
    engine = build_engine(bad_url, connect_timeout=1)

    def broken_db() -> Iterator[Session]:
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_db] = broken_db
    app.dependency_overrides[get_run_executor] = NullRunExecutor
    try:
        with TestClient(app) as c:
            response = c.get("/api/health")
    finally:
        app.dependency_overrides.clear()
        engine.dispose()

    assert response.status_code == 503
    assert response.json()["database"] == "unavailable"
    assert "secret-pw" not in response.text
    assert "127.0.0.1" not in response.text


def test_unknown_route_uses_consistent_error_shape(client: TestClient) -> None:
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    assert response.json() == {"error": {"code": "http_error", "message": "Not Found"}}


def test_json_responses_declare_utf8_charset(client: TestClient) -> None:
    """Without it, PowerShell 5.1 decodes JSON as Latin-1 and corrupts non-ASCII text."""
    assert client.get("/api/health").headers["content-type"] == "application/json; charset=utf-8"
    assert client.get("/api/nope").headers["content-type"] == "application/json; charset=utf-8"


def test_cors_allows_frontend_origin(client: TestClient) -> None:
    response = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_cors_rejects_unknown_origin(client: TestClient) -> None:
    response = client.get("/api/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in response.headers
