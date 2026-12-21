"""End-to-end /api/rag/answer tests: real DB and FAISS, fake embedder and fake LLM."""

from collections.abc import Callable

from fastapi.testclient import TestClient

from app.generation.llm_client import LLMNotConfiguredError, LLMRateLimitError
from tests.conftest import FakeLLMClient

FAISS_PAGE = "FAISS performs vector similarity search over embeddings. " * 5
SQL_PAGE = "PostgreSQL is a relational database that stores tables and rows. " * 5


def setup_doc(client: TestClient, make_pdf: Callable[..., bytes]) -> int:
    response = client.post(
        "/api/documents/upload",
        files={"file": ("doc.pdf", make_pdf(FAISS_PAGE, SQL_PAGE), "application/pdf")},
    )
    return response.json()["id"]


def ask(client: TestClient, doc_id: int, **extra):
    body = {"query": "What does FAISS do?", "document_ids": [doc_id], "top_k": 2, **extra}
    return client.post("/api/rag/answer", json=body)


def test_answer_with_sources_citations_and_metadata(
    client: TestClient, make_pdf: Callable[..., bytes], llm: FakeLLMClient
) -> None:
    doc_id = setup_doc(client, make_pdf)
    response = ask(client, doc_id)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"] == "RAG uses a DPR retriever [S1]."
    assert body["insufficient_context"] is False
    assert [s["number"] for s in body["sources"]] == [1, 2]
    assert body["sources"][0]["cited"] is True and body["sources"][1]["cited"] is False
    assert body["sources"][0]["page_number"] == 1  # the FAISS page ranks first
    gen = body["generation"]
    assert gen["llm_called"] and gen["model"] == "test-model"
    assert gen["prompt_version"] == "v2" and len(gen["prompt_sha256"]) == 64
    assert gen["prompt_tokens"] == 100 and gen["latency_ms"] == 5.0
    assert body["retrieval"]["chunks_retrieved"] == 2
    # The question and the retrieved text were actually sent to the LLM.
    user_message = llm.calls[0]["messages"][1]["content"]
    assert "What does FAISS do?" in user_message and "FAISS performs vector" in user_message


def test_request_overrides_generation_settings(
    client: TestClient, make_pdf: Callable[..., bytes], llm: FakeLLMClient
) -> None:
    doc_id = setup_doc(client, make_pdf)
    ask(client, doc_id, llm_model="other-model", temperature=0.5, seed=42,
        reasoning_effort="high", max_completion_tokens=256)
    call = llm.calls[0]
    assert (call["model"], call["temperature"], call["seed"]) == ("other-model", 0.5, 42)
    assert (call["reasoning_effort"], call["max_completion_tokens"]) == ("high", 256)


def test_rate_limit_returns_429_with_retry_after(
    client: TestClient, make_pdf: Callable[..., bytes], llm: FakeLLMClient
) -> None:
    doc_id = setup_doc(client, make_pdf)
    llm.error = LLMRateLimitError("Groq rate limit reached", retry_after=120)
    response = ask(client, doc_id)
    assert response.status_code == 429
    assert response.json()["error"] == {
        "code": "llm_rate_limited",
        "message": "Groq rate limit reached",
        "details": {"retry_after_seconds": 120},
    }


def test_missing_api_key_returns_503(
    client: TestClient, make_pdf: Callable[..., bytes], llm: FakeLLMClient
) -> None:
    doc_id = setup_doc(client, make_pdf)
    llm.error = LLMNotConfiguredError("GROQ_API_KEY is not set in the backend environment")
    response = ask(client, doc_id)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "llm_not_configured"


def test_empty_llm_answer_returns_502(
    client: TestClient, make_pdf: Callable[..., bytes], llm: FakeLLMClient
) -> None:
    doc_id = setup_doc(client, make_pdf)
    llm.answer = ""
    response = ask(client, doc_id)
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "llm_invalid_response"


def test_invalid_generation_parameters(client: TestClient, make_pdf: Callable[..., bytes]) -> None:
    doc_id = setup_doc(client, make_pdf)
    assert ask(client, doc_id, temperature=3).status_code == 422
    assert ask(client, doc_id, reasoning_effort="extreme").status_code == 422
    assert ask(client, doc_id, prompt_version="latest").status_code == 422
    unknown = ask(client, doc_id, prompt_version="v99")
    assert unknown.status_code == 422 and "Unknown prompt version" in unknown.text


def test_prompts_endpoint(client: TestClient) -> None:
    prompts = client.get("/api/prompts").json()
    assert prompts[0]["version"] == "v1"
    assert "{context}" in prompts[0]["user"] and "{question}" in prompts[0]["user"]
