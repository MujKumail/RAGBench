"""POST /api/rag/trace: one question through every pipeline stage (fake embedder, reranker, LLM)."""

from fastapi.testclient import TestClient

from tests.conftest import FakeLLMClient
from tests.test_evaluation_api import dataset, judge_json  # noqa: F401  (dataset is a fixture)

SETTINGS = {"chunk_size": 200, "chunk_overlap": 40, "top_k": 2}


def trace(client: TestClient, **body):
    return client.post("/api/rag/trace", json={**SETTINGS, **body})


def test_every_stage_is_reported(client: TestClient, dataset: dict, llm: FakeLLMClient) -> None:  # noqa: F811
    llm.answer = "FAISS performs vector similarity search [S1]."
    response = trace(client, question="What does FAISS do?", candidate_k=4)
    assert response.status_code == 200, response.text
    body = response.json()

    split = body["split"]
    assert split["chunk_count"] > 2 and split["documents"][0]["chunk_count"] == split["chunk_count"]
    assert split["dimensions"] > 0 and split["chunk_size"] == 200

    candidates = body["search"]["candidates"]
    assert split["chunk_count"] == 4  # every chunk is a candidate here
    assert [c["search_rank"] for c in candidates] == [1, 2, 3, 4]
    assert all(c["rerank_score"] is not None for c in candidates)
    assert all(c["relevant"] is None for c in candidates)  # a typed question has no answer key
    kept = sorted((c for c in candidates if c["final_rank"]), key=lambda c: c["final_rank"])
    assert [c["final_rank"] for c in kept] == [1, 2]
    # The final order follows the reranker scores.
    assert kept[0]["rerank_score"] >= kept[1]["rerank_score"]
    assert body["rerank"]["reranker_model"]
    assert body["answer_key"] is None

    prompt = body["prompt"]
    assert prompt["version"] == "v2" and len(prompt["sha256"]) == 64
    assert [s["label"] for s in prompt["sources"]] == ["S1", "S2"]
    assert prompt["sources"][0]["chunk_id"] == kept[0]["chunk_id"]
    # The prompt shown is exactly what the model received.
    assert prompt["messages"] == llm.calls[0]["messages"]

    answer = body["answer"]
    assert answer["text"] == "FAISS performs vector similarity search [S1]."
    assert answer["cited_numbers"] == [1] and answer["source_label"] == "S{n}"
    assert answer["cached"] is False and answer["llm_called"] is True
    assert body["grade"] is None and body["llm_requests"] == 1


def test_without_rerank_there_is_no_rerank_stage(client: TestClient, dataset: dict) -> None:  # noqa: F811
    body = trace(client, question="What does FAISS do?", rerank=False, generate=False).json()
    assert body["rerank"] is None
    candidates = body["search"]["candidates"]
    assert [c["final_rank"] for c in candidates] == [1, 2]
    assert all(c["rerank_score"] is None for c in candidates)


def test_dataset_question_shows_the_answer_key(client: TestClient, dataset: dict) -> None:  # noqa: F811
    body = trace(client, question_id=dataset["q1"], rerank=False, generate=False).json()
    assert body["question"] == "What does FAISS do with vector similarity search?"
    key = body["answer_key"]
    assert key["question_key"] == "q1" and key["verified"] is True
    assert key["reference_answer"] == "Vector similarity search."
    assert key["evidence"][0]["page_number"] == 1 and key["evidence"][0]["relevant_chunk_ids"]
    assert key["scores"]["reciprocal_rank"] == 1.0
    relevant = {c["chunk_id"] for c in body["search"]["candidates"] if c["relevant"]}
    assert relevant and relevant <= set(key["relevant_chunk_ids"])
    assert all(c["relevant"] is not None for c in body["search"]["candidates"])


def test_search_only_makes_no_llm_request(
    client: TestClient, dataset: dict, llm: FakeLLMClient  # noqa: F811
) -> None:
    body = trace(client, question="What does FAISS do?", generate=False).json()
    assert body["prompt"] is None and body["answer"] is None and body["grade"] is None
    assert body["llm_requests"] == 0 and llm.calls == []


def test_grading_runs_the_judge(client: TestClient, dataset: dict, llm: FakeLLMClient) -> None:  # noqa: F811
    llm.queue = ["FAISS performs vector similarity search [S1].", judge_json()]
    body = trace(client, question_id=dataset["q1"], top_k=1, grade=True).json()
    grade = body["grade"]
    assert grade["faithfulness"] == 1.0 and grade["answer_correctness"] == 1.0
    assert grade["claims"][0]["supported"] is True
    assert body["llm_requests"] == 2
    assert [c["model"] for c in llm.calls] == ["test-model", "openai/gpt-oss-120b"]


def test_second_trace_reuses_saved_answers(
    client: TestClient, dataset: dict, llm: FakeLLMClient  # noqa: F811
) -> None:
    llm.queue = ["FAISS performs vector similarity search [S1].", judge_json()]
    first = trace(client, question_id=dataset["q1"], grade=True).json()
    second = trace(client, question_id=dataset["q1"], grade=True).json()
    assert first["llm_requests"] == 2 and second["llm_requests"] == 0
    assert second["answer"]["cached"] is True and second["grade"]["cached"] is True
    assert second["answer"]["text"] == first["answer"]["text"]
    assert len(llm.calls) == 2

    # Turning the cache off asks the model again.
    third = trace(client, question_id=dataset["q1"], use_cache=False).json()
    assert third["llm_requests"] == 1 and len(llm.calls) == 3


def test_abstention_is_not_graded(client: TestClient, dataset: dict, llm: FakeLLMClient) -> None:  # noqa: F811
    llm.answer = "INSUFFICIENT_CONTEXT: the cost is not mentioned."
    body = trace(client, question_id=dataset["q3"], grade=True).json()
    assert body["answer"]["insufficient_context"] is True
    assert body["grade"] is None and body["notes"]
    assert body["answer_key"]["answerable"] is False
    assert len(llm.calls) == 1


def test_invalid_requests(client: TestClient, dataset: dict) -> None:  # noqa: F811
    assert trace(client).status_code == 422  # neither a question nor a question_id
    response = trace(client, question="x", generate=False, grade=True)
    assert response.status_code == 422
    assert "answer writing" in response.json()["error"]["message"]
    assert trace(client, question_id=999999).status_code == 404
    assert trace(client, question="x", top_k=21).status_code == 422


def test_needs_a_document(client: TestClient) -> None:
    response = trace(client, question="What does FAISS do?")
    assert response.status_code == 422
    assert response.json()["error"]["message"] == "Upload a document first"


def test_search_response_does_not_carry_candidates(client: TestClient, dataset: dict) -> None:  # noqa: F811
    body = client.post("/api/retrieval/search", json={
        "query": "FAISS", "document_ids": [dataset["doc"]], **SETTINGS, "rerank": True}).json()
    assert "candidates" not in body


def test_run_settings_are_passed_to_the_models(
    client: TestClient, dataset: dict, llm: FakeLLMClient  # noqa: F811
) -> None:
    llm.queue = ["FAISS performs vector similarity search [S1].", judge_json()]
    body = trace(client, question_id=dataset["q1"], grade=True, llm_model="answer-model",
                 reasoning_effort="high", judge_model="judge-model").json()
    assert body["answer"]["model"] == "answer-model" and body["grade"]["model"] == "judge-model"
    assert [c["model"] for c in llm.calls] == ["answer-model", "judge-model"]
    assert llm.calls[0]["reasoning_effort"] == "high"
