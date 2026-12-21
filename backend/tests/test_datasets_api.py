"""Dataset management API: questions with evidence, locking, versions, import/export."""

from collections.abc import Callable

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.services import dataset_service

PAGE_1 = "RAG uses DPR as its retriever. " * 3 + "The document index is built with FAISS."
PAGE_2 = "RAG was evaluated on Natural Questions and TriviaQA. " * 2


def upload(client: TestClient, make_pdf: Callable[..., bytes]) -> dict:
    response = client.post("/api/documents/upload",
                           files={"file": ("paper.pdf", make_pdf(PAGE_1, PAGE_2), "application/pdf")})
    assert response.status_code == 201
    return response.json()


def make_dataset(client: TestClient, name: str = "rag-eval") -> int:
    response = client.post("/api/datasets", json={"name": name, "description": "test"})
    assert response.status_code == 201
    return response.json()["id"]


def question(doc_id: int, key: str = "q1", **overrides) -> dict:
    body = {
        "question_key": key,
        "question": "How is the document index built?",
        "reference_answer": "With FAISS.",
        "evidence": [{"document_id": doc_id, "page_number": 1,
                      "quote": "The document index is built\nwith FAISS."}],
    }
    body.update(overrides)
    return body


def test_add_question_resolves_quote_to_exact_span(
    client: TestClient, make_pdf: Callable[..., bytes]
) -> None:
    doc = upload(client, make_pdf)
    ds = make_dataset(client)
    response = client.post(f"/api/datasets/{ds}/questions", json=question(doc["id"]))

    assert response.status_code == 201, response.text
    [ev] = response.json()["evidence"]
    pages = client.get(f"/api/documents/{doc['id']}/pages").json()
    assert pages[0]["text"][ev["start_char"]:ev["end_char"]] == ev["quote"]
    assert ev["quote"] == "The document index is built with FAISS."  # canonical page text
    assert response.json()["verified"] is False


def test_invalid_evidence_is_rejected_with_a_clear_message(
    client: TestClient, make_pdf: Callable[..., bytes]
) -> None:
    doc = upload(client, make_pdf)
    ds = make_dataset(client)
    cases = [
        ({"quote": "not in the paper"}, "not found"),
        ({"quote": "RAG uses DPR"}, "more than once"),
        ({"page_number": 9}, "no page 9"),
    ]
    for override, message in cases:
        ev = {"document_id": doc["id"], "page_number": 1, "quote": "built with FAISS", **override}
        response = client.post(f"/api/datasets/{ds}/questions", json=question(doc["id"], evidence=[ev]))
        assert response.status_code == 422, override
        assert message in response.json()["error"]["message"]


def test_question_validation(client: TestClient, make_pdf: Callable[..., bytes]) -> None:
    doc = upload(client, make_pdf)
    ds = make_dataset(client)
    url = f"/api/datasets/{ds}/questions"
    # Unanswerable questions cannot have evidence.
    assert client.post(url, json=question(doc["id"], answerable=False)).status_code == 422
    assert client.post(url, json=question(doc["id"], question_key="bad key!")).status_code == 422
    # Duplicate key -> 409.
    assert client.post(url, json=question(doc["id"])).status_code == 201
    assert client.post(url, json=question(doc["id"])).status_code == 409
    # Unanswerable question without evidence is fine (missing ground-truth labels allowed).
    unanswerable = question(doc["id"], question_key="q2", answerable=False, evidence=[],
                            reference_answer="")
    assert client.post(url, json=unanswerable).status_code == 201


def test_update_verify_and_delete_question(client: TestClient, make_pdf: Callable[..., bytes]) -> None:
    doc = upload(client, make_pdf)
    ds = make_dataset(client)
    qid = client.post(f"/api/datasets/{ds}/questions", json=question(doc["id"])).json()["id"]

    updated = client.put(f"/api/questions/{qid}", json=question(doc["id"], verified=True))
    assert updated.status_code == 200 and updated.json()["verified"] is True
    summary = client.get("/api/datasets").json()[0]
    assert (summary["question_count"], summary["verified_count"]) == (1, 1)

    assert client.delete(f"/api/questions/{qid}").status_code == 204
    assert client.get(f"/api/datasets/{ds}").json()["questions"] == []


def test_locked_dataset_is_read_only_and_new_version_is_editable(
    client: TestClient, make_pdf: Callable[..., bytes], db_session: Session
) -> None:
    doc = upload(client, make_pdf)
    ds = make_dataset(client)
    qid = client.post(f"/api/datasets/{ds}/questions", json=question(doc["id"])).json()["id"]
    dataset_service.lock_dataset(db_session, ds)

    assert client.post(f"/api/datasets/{ds}/questions", json=question(doc["id"], "q2")).status_code == 409
    assert client.put(f"/api/questions/{qid}", json=question(doc["id"])).status_code == 409
    assert client.delete(f"/api/questions/{qid}").status_code == 409

    v2 = client.post(f"/api/datasets/{ds}/versions").json()
    assert (v2["version"], v2["locked"], len(v2["questions"])) == (2, False, 1)
    assert client.post(f"/api/datasets/{v2['id']}/questions", json=question(doc["id"], "q2")).status_code == 201


def test_export_then_import_round_trip(client: TestClient, make_pdf: Callable[..., bytes]) -> None:
    doc = upload(client, make_pdf)
    ds = make_dataset(client)
    client.post(f"/api/datasets/{ds}/questions", json=question(doc["id"]))

    exported = client.get(f"/api/datasets/{ds}/export").json()
    ev = exported["questions"][0]["evidence"][0]
    assert ev["filename"] == "paper.pdf" and len(ev["document_sha256"]) == 64
    assert "document_id" not in ev  # portable: no local database ids

    imported = client.post("/api/datasets/import", json=exported)
    assert imported.status_code == 201, imported.text
    body = imported.json()
    assert (body["name"], body["version"]) == ("rag-eval", 2)  # same name -> next version
    assert body["questions"][0]["evidence"][0]["quote"] == ev["quote"]


def test_import_is_all_or_nothing(client: TestClient, make_pdf: Callable[..., bytes]) -> None:
    upload(client, make_pdf)
    bad = {
        "name": "broken", "description": "",
        "questions": [{"question_key": "q1", "question": "?", "evidence": [
            {"document_sha256": "0" * 64, "page_number": 1, "quote": "x"}]}],
    }
    response = client.post("/api/datasets/import", json=bad)
    assert response.status_code == 422
    assert "Upload that PDF first" in response.json()["error"]["message"]
    assert client.get("/api/datasets").json() == []


def test_relevant_chunks_depend_on_chunking(client: TestClient, make_pdf: Callable[..., bytes]) -> None:
    doc = upload(client, make_pdf)
    ds = make_dataset(client)
    client.post(f"/api/datasets/{ds}/questions", json=question(doc["id"]))

    small = client.get(f"/api/datasets/{ds}/relevant-chunks",
                       params={"chunk_size": 50, "chunk_overlap": 10}).json()[0]
    large = client.get(f"/api/datasets/{ds}/relevant-chunks").json()[0]
    assert all(c.startswith(f"document_{doc['id']}_s50_o10_") for c in small["relevant_chunk_ids"])
    assert large["relevant_chunk_ids"] == [f"document_{doc['id']}_s400_o80_chunk_0"]


def test_document_used_as_evidence_cannot_be_deleted(
    client: TestClient, make_pdf: Callable[..., bytes]
) -> None:
    doc = upload(client, make_pdf)
    ds = make_dataset(client)
    client.post(f"/api/datasets/{ds}/questions", json=question(doc["id"]))
    response = client.delete(f"/api/documents/{doc['id']}")
    assert response.status_code == 409
    assert response.json()["error"]["details"] == {"dataset_ids": [ds]}


def test_duplicate_dataset_name_is_rejected(client: TestClient) -> None:
    make_dataset(client, "same")
    assert client.post("/api/datasets", json={"name": "same"}).status_code == 409
