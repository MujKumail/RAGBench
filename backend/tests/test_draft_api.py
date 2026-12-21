"""POST /api/datasets/{id}/draft-questions: LLM-drafted questions, checked and saved unverified."""

import json

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.services import dataset_service
from tests.conftest import FakeLLMClient
from tests.test_evaluation_api import FAISS_PAGE, dataset  # noqa: F401  (dataset is a fixture)

GOOD_QUOTE = "FAISS performs vector similarity search over dense embeddings, note 2."


def drafts(*items: tuple[str, str]) -> str:
    return json.dumps({"questions": [
        {"question": q, "reference_answer": "Vector similarity search.", "quote": quote, "category": "single_fact"}
        for q, quote in items
    ]})


def draft(client: TestClient, ds: dict, **extra):
    body = {"document_id": ds["doc"], "page_number": 1, "count": 3, **extra}
    return client.post(f"/api/datasets/{ds['id']}/draft-questions", json=body)


def test_drafts_are_checked_and_saved_unverified(
    client: TestClient, dataset: dict, llm: FakeLLMClient  # noqa: F811
) -> None:
    llm.answer = drafts(
        ("What kind of search does FAISS perform?", GOOD_QUOTE),
        ("What does FAISS index?", "FAISS indexes the whole web."),  # not on the page
        ("What does FAISS do with vector similarity search?", GOOD_QUOTE),  # already in the dataset
    )
    response = draft(client, dataset)
    assert response.status_code == 200, response.text
    body = response.json()

    assert [q["question"] for q in body["added"]] == ["What kind of search does FAISS perform?"]
    added = body["added"][0]
    assert added["question_key"] == "ai_p1_1" and added["verified"] is False
    assert added["category"] == "single_fact" and added["reference_answer"] == "Vector similarity search."
    assert "Drafted by test-model from page 1" in added["notes"]
    assert added["evidence"][0]["quote"] == GOOD_QUOTE and added["evidence"][0]["page_number"] == 1

    reasons = {r["question"]: r["reason"] for r in body["rejected"]}
    assert "Quote not found on this page" in reasons["What does FAISS index?"]
    assert reasons["What does FAISS do with vector similarity search?"] == "Already in the dataset"
    assert body["model"] == "test-model" and body["cached"] is False

    # One request, with a strict JSON schema, the page text and the existing questions.
    assert len(llm.calls) == 1
    call = llm.calls[0]
    assert call["response_format"]["json_schema"]["name"] == "question_drafts"
    prompt = call["messages"][1]["content"]
    assert FAISS_PAGE[:40] in prompt and "- Which relational database stores tables?" in prompt

    stored = client.get(f"/api/datasets/{dataset['id']}").json()
    assert len(stored["questions"]) == 4 and stored["verified_count"] == 1


def test_keys_do_not_collide_and_count_is_respected(
    client: TestClient, dataset: dict, llm: FakeLLMClient  # noqa: F811
) -> None:
    llm.queue = [
        drafts(("Which index does FAISS search?", GOOD_QUOTE)),
        drafts(
            ("What does FAISS search over?", "FAISS performs vector similarity search over dense embeddings, note 1."),
            ("What is note 3 about?", "FAISS performs vector similarity search over dense embeddings, note 3."),
        ),
    ]
    first = draft(client, dataset).json()
    second = draft(client, dataset, count=1).json()
    assert [q["question_key"] for q in first["added"]] == ["ai_p1_1"]
    assert [q["question_key"] for q in second["added"]] == ["ai_p1_2"]  # only `count` kept
    # The second prompt lists the question the first call added.
    assert "- Which index does FAISS search?" in llm.calls[1]["messages"][1]["content"]


def test_unreadable_reply_saves_nothing(client: TestClient, dataset: dict, llm: FakeLLMClient) -> None:  # noqa: F811
    llm.answer = "{not json"
    response = draft(client, dataset)
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "llm_invalid_response"
    assert len(client.get(f"/api/datasets/{dataset['id']}").json()["questions"]) == 3


def test_invalid_requests(
    client: TestClient, dataset: dict, llm: FakeLLMClient, db_session: Session  # noqa: F811
) -> None:
    assert draft(client, dataset, page_number=9).status_code == 422  # no such page
    assert draft(client, dataset, document_id=999999).status_code == 404
    assert draft(client, dataset, count=6).status_code == 422
    assert llm.calls == []

    dataset_service.lock_dataset(db_session, dataset["id"])
    response = draft(client, dataset)
    assert response.status_code == 409 and "locked" in response.json()["error"]["message"]


def test_needs_an_llm_model(client: TestClient, dataset: dict, test_settings) -> None:  # noqa: F811
    client.app.dependency_overrides[get_settings] = lambda: test_settings.model_copy(update={"groq_model": ""})
    response = draft(client, dataset)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "llm_not_configured"
