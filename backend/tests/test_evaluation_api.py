"""Evaluation endpoints with real DB/FAISS, fake embedder, fake LLM (generator + judge)."""

import json
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from tests.conftest import FakeLLMClient

# Every sentence is unique, so quotes match exactly once.
FAISS_PAGE = " ".join(
    f"FAISS performs vector similarity search over dense embeddings, note {i}." for i in range(4))
SQL_PAGE = " ".join(
    f"PostgreSQL is a relational database that stores tables and rows, note {i}." for i in range(4))


@pytest.fixture
def dataset(client: TestClient, make_pdf: Callable[..., bytes]) -> dict:
    doc = client.post("/api/documents/upload", files={
        "file": ("doc.pdf", make_pdf(FAISS_PAGE, SQL_PAGE), "application/pdf")}).json()
    ds = client.post("/api/datasets", json={"name": "eval"}).json()["id"]
    url = f"/api/datasets/{ds}/questions"
    q1 = client.post(url, json={
        "question_key": "q1", "question": "What does FAISS do with vector similarity search?",
        "reference_answer": "Vector similarity search.", "verified": True,
        "evidence": [{"document_id": doc["id"], "page_number": 1,
                      "quote": "FAISS performs vector similarity search over dense embeddings, note 0."}],
    })
    q2 = client.post(url, json={
        "question_key": "q2", "question": "Which relational database stores tables?",
        "evidence": [{"document_id": doc["id"], "page_number": 2,
                      "quote": "PostgreSQL is a relational database that stores tables and rows, note 0."}],
    })
    q3 = client.post(url, json={
        "question_key": "q3", "question": "What did the training cost?", "answerable": False,
    })
    for r in (q1, q2, q3):
        assert r.status_code == 201, r.text
    return {"id": ds, "doc": doc["id"], "q1": q1.json()["id"], "q2": q2.json()["id"],
            "q3": q3.json()["id"]}


def evaluate(client: TestClient, ds: int, **extra):
    body = {"dataset_id": ds, "chunk_size": 200, "chunk_overlap": 40, "top_k": 3, **extra}
    return client.post("/api/evaluation/retrieval", json=body)


def test_retrieval_evaluation_scores_every_question(client: TestClient, dataset: dict) -> None:
    response = evaluate(client, dataset["id"])
    assert response.status_code == 200, response.text
    body = response.json()

    by_key = {q["question_key"]: q for q in body["questions"]}
    assert by_key["q1"]["scores"]["reciprocal_rank"] == 1.0
    assert by_key["q2"]["scores"]["reciprocal_rank"] > 0  # found in the top 3
    assert by_key["q3"]["scores"]["precision_at_k"] is None  # unanswerable: no ground truth
    assert body["labelled_questions"] == 2
    assert body["unverified_questions"] == 2
    # MRR averages q1 and q2 only (q3 has no ground truth).
    expected = (by_key["q1"]["scores"]["reciprocal_rank"] + by_key["q2"]["scores"]["reciprocal_rank"]) / 2
    assert body["averages"]["reciprocal_rank"] == pytest.approx(expected)
    for key in ("q1", "q2"):
        q = by_key[key]
        assert set(q["relevant_chunk_ids"]) & set(q["retrieved_chunk_ids"])


def test_retrieval_evaluation_with_rerank_reports_both_rankings(
    client: TestClient, dataset: dict
) -> None:
    plain = evaluate(client, dataset["id"]).json()
    body = evaluate(client, dataset["id"], rerank=True).json()
    # Pre-rerank ranking with reranking on equals the ranking without reranking.
    assert body["pre_rerank_averages"] == plain["averages"]
    # The fake reranker promotes chunks containing "database", hurting q1.
    q1 = next(q for q in body["questions"] if q["question_key"] == "q1")
    assert q1["pre_rerank_scores"]["reciprocal_rank"] == 1.0
    assert q1["scores"]["reciprocal_rank"] < 1.0


def test_verified_only_filters_questions(client: TestClient, dataset: dict) -> None:
    body = evaluate(client, dataset["id"], verified_only=True).json()
    assert [q["question_key"] for q in body["questions"]] == ["q1"]


def test_documents_must_include_evidence_sources(client: TestClient, dataset: dict) -> None:
    response = evaluate(client, dataset["id"], document_ids=[999999])
    assert response.status_code == 422
    assert "not in document_ids" in response.json()["error"]["message"]


def judge_json() -> str:
    return json.dumps({
        "claims": [{"claim": "FAISS does vector search", "supported": True, "sources": ["S1"]}],
        "answer_relevance": 5,
        "context": [{"source": "S1", "relevant": True}],
        "correctness": 5,
        "reasoning": "Correct and grounded.",
    })


def test_question_evaluation_generates_then_judges(
    client: TestClient, dataset: dict, llm: FakeLLMClient
) -> None:
    llm.queue = ["FAISS performs vector similarity search [S1].", judge_json()]
    response = client.post("/api/evaluation/question", json={
        "question_id": dataset["q1"], "chunk_size": 200, "chunk_overlap": 40, "top_k": 1})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["abstained"] is False and body["abstention_correct"] is True
    assert body["retrieval_scores"]["reciprocal_rank"] == 1.0
    j = body["judge"]
    scores = (j["faithfulness"], j["answer_relevance"], j["context_relevance"], j["answer_correctness"])
    assert scores == (1.0, 1.0, 1.0, 1.0)
    # Generator and judge are separate calls, with separate models.
    assert [c["model"] for c in llm.calls] == ["test-model", "openai/gpt-oss-120b"]
    assert llm.calls[1]["response_format"]["type"] == "json_schema"


def test_abstention_on_unanswerable_question_is_correct_and_not_judged(
    client: TestClient, dataset: dict, llm: FakeLLMClient
) -> None:
    llm.answer = "INSUFFICIENT_CONTEXT: the cost is not mentioned."
    body = client.post("/api/evaluation/question", json={
        "question_id": dataset["q3"], "chunk_size": 200, "chunk_overlap": 40}).json()
    assert body["abstained"] is True and body["abstention_correct"] is True
    assert body["judge"] is None
    assert len(llm.calls) == 1  # no judge call spent on an abstention


def test_answering_an_unanswerable_question_is_flagged(
    client: TestClient, dataset: dict, llm: FakeLLMClient
) -> None:
    llm.queue = ["It cost one million dollars [S1].", judge_json()]
    body = client.post("/api/evaluation/question", json={
        "question_id": dataset["q3"], "chunk_size": 200, "chunk_overlap": 40}).json()
    assert body["abstained"] is False and body["abstention_correct"] is False


def test_invalid_judge_output_does_not_fail_the_request(
    client: TestClient, dataset: dict, llm: FakeLLMClient
) -> None:
    llm.queue = ["FAISS does search [S1].", "{not json"]
    body = client.post("/api/evaluation/question", json={
        "question_id": dataset["q1"], "chunk_size": 200, "chunk_overlap": 40}).json()
    assert body["judge"]["error"].startswith("Invalid judge response")
    assert body["judge"]["faithfulness"] is None
