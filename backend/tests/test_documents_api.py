"""Integration tests for the document ingestion API (real PostgreSQL test DB, temp storage)."""

from collections.abc import Callable

from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.services.storage import DocumentStorage

PAGE_1 = " ".join(f"Sentence {i} explains retrieval augmented generation." for i in range(30))
PAGE_2 = " ".join(f"Line {i} describes vector search with FAISS." for i in range(20))


def upload(client: TestClient, data: bytes, name: str = "paper.pdf",
           content_type: str = "application/pdf", **params):
    return client.post(
        "/api/documents/upload", files={"file": (name, data, content_type)}, params=params
    )


def test_upload_pdf_creates_document_pages_and_default_chunks(
    client: TestClient, storage: DocumentStorage, make_pdf: Callable[..., bytes]
) -> None:
    response = upload(client, make_pdf(PAGE_1, PAGE_2))

    assert response.status_code == 201, response.text
    doc = response.json()
    assert doc["filename"] == "paper.pdf"
    assert doc["page_count"] == 2
    assert doc["empty_page_count"] == 0
    [chunk_set] = doc["chunk_sets"]
    assert (chunk_set["chunk_size"], chunk_set["chunk_overlap"]) == (400, 80)
    assert chunk_set["chunk_count"] > 2
    assert len(list(storage.root.glob("*.pdf"))) == 1


def test_chunks_preserve_metadata_and_exact_offsets(
    client: TestClient, make_pdf: Callable[..., bytes]
) -> None:
    doc_id = upload(client, make_pdf(PAGE_1, PAGE_2)).json()["id"]
    pages = {p["page_number"]: p["text"] for p in client.get(f"/api/documents/{doc_id}/pages").json()}

    body = client.get(f"/api/documents/{doc_id}/chunks", params={"limit": 500}).json()
    assert body["total"] == len(body["items"])
    for i, chunk in enumerate(body["items"]):
        assert chunk["chunk_id"] == f"document_{doc_id}_s400_o80_chunk_{i}"
        assert chunk["document_id"] == doc_id
        assert chunk["chunk_index"] == i
        assert chunk["metadata"]["filename"] == "paper.pdf"
        assert pages[chunk["page_number"]][chunk["start_char"]:chunk["end_char"]] == chunk["content"]
    assert {c["page_number"] for c in body["items"]} == {1, 2}


def test_chunk_pagination(client: TestClient, make_pdf: Callable[..., bytes]) -> None:
    doc_id = upload(client, make_pdf(PAGE_1, PAGE_2)).json()["id"]
    body = client.get(f"/api/documents/{doc_id}/chunks", params={"limit": 2, "offset": 1}).json()
    assert [c["chunk_index"] for c in body["items"]] == [1, 2]
    assert body["total"] > 2


def test_custom_chunking_at_upload(client: TestClient, make_pdf: Callable[..., bytes]) -> None:
    response = upload(client, make_pdf(PAGE_1), chunk_size=200, chunk_overlap=40)
    assert response.status_code == 201
    assert response.json()["chunk_sets"][0]["chunk_size"] == 200


def test_invalid_chunking_is_rejected(client: TestClient, make_pdf: Callable[..., bytes]) -> None:
    response = upload(client, make_pdf(PAGE_1), chunk_size=200, chunk_overlap=200)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_input"


def test_duplicate_upload_returns_409_with_existing_id(
    client: TestClient, make_pdf: Callable[..., bytes]
) -> None:
    data = make_pdf(PAGE_1)
    first_id = upload(client, data).json()["id"]
    response = upload(client, data, name="renamed.pdf")
    assert response.status_code == 409
    assert response.json()["error"]["details"] == {"document_id": first_id}


def test_rejects_wrong_extension_and_content_type(
    client: TestClient, make_pdf: Callable[..., bytes]
) -> None:
    assert upload(client, make_pdf(PAGE_1), name="paper.txt").status_code == 415
    assert upload(client, make_pdf(PAGE_1), content_type="text/plain").status_code == 415


def test_rejects_non_pdf_content_disguised_as_pdf(client: TestClient) -> None:
    response = upload(client, b"hello, I am a text file")
    assert response.status_code == 422
    assert "not a PDF" in response.json()["error"]["message"]


def test_rejects_corrupted_pdf_and_stores_nothing(
    client: TestClient, storage: DocumentStorage
) -> None:
    response = upload(client, b"%PDF-1.7\n" + b"\x00\xff garbage " * 50)
    assert response.status_code == 422
    assert list(storage.root.iterdir()) == []
    assert client.get("/api/documents").json() == []


def test_rejects_empty_file(client: TestClient) -> None:
    response = upload(client, b"")
    assert response.status_code == 422


def test_rejects_pdf_without_extractable_text(
    client: TestClient, make_pdf: Callable[..., bytes]
) -> None:
    response = upload(client, make_pdf("", ""))
    assert response.status_code == 422
    assert "no extractable text" in response.json()["error"]["message"]


def test_blank_pages_are_counted_but_not_chunked(
    client: TestClient, make_pdf: Callable[..., bytes]
) -> None:
    doc = upload(client, make_pdf(PAGE_1, "", PAGE_2)).json()
    assert doc["page_count"] == 3
    assert doc["empty_page_count"] == 1
    chunks = client.get(f"/api/documents/{doc['id']}/chunks", params={"limit": 500}).json()["items"]
    assert 2 not in {c["page_number"] for c in chunks}


def test_rejects_files_over_the_size_limit(client: TestClient) -> None:
    from app.main import app

    app.dependency_overrides[get_settings] = lambda: get_settings().model_copy(
        update={"max_upload_mb": 1}
    )
    response = upload(client, b"%PDF-1.7\n" + b"0" * (1024 * 1024))
    assert response.status_code == 413


def test_path_traversal_filename_is_neutralised(
    client: TestClient, storage: DocumentStorage, make_pdf: Callable[..., bytes]
) -> None:
    response = upload(client, make_pdf(PAGE_1), name="..\\..\\..\\evil.pdf")
    assert response.status_code == 201
    assert response.json()["filename"] == "evil.pdf"
    [stored] = list(storage.root.iterdir())
    assert stored.parent == storage.root
    assert stored.name != "evil.pdf"  # stored under its hash


def test_add_second_chunk_set_is_idempotent(
    client: TestClient, make_pdf: Callable[..., bytes]
) -> None:
    doc_id = upload(client, make_pdf(PAGE_1, PAGE_2)).json()["id"]
    url = f"/api/documents/{doc_id}/chunk-sets"

    first = client.post(url, json={"chunk_size": 200, "chunk_overlap": 40})
    again = client.post(url, json={"chunk_size": 200, "chunk_overlap": 40})
    assert first.status_code == 201
    assert again.status_code == 200
    assert again.json()["id"] == first.json()["id"]

    small = client.get(f"/api/documents/{doc_id}/chunks",
                       params={"chunk_size": 200, "chunk_overlap": 40, "limit": 500}).json()
    default = client.get(f"/api/documents/{doc_id}/chunks", params={"limit": 500}).json()
    assert small["total"] > default["total"]  # smaller chunks -> more of them
    assert small["items"][0]["chunk_id"] == f"document_{doc_id}_s200_o40_chunk_0"
    assert len(client.get(f"/api/documents/{doc_id}").json()["chunk_sets"]) == 2


def test_chunk_set_validation_and_unknown_chunk_set(
    client: TestClient, make_pdf: Callable[..., bytes]
) -> None:
    doc_id = upload(client, make_pdf(PAGE_1)).json()["id"]
    bad = client.post(f"/api/documents/{doc_id}/chunk-sets",
                      json={"chunk_size": 100, "chunk_overlap": 150})
    assert bad.status_code == 422
    missing = client.get(f"/api/documents/{doc_id}/chunks",
                         params={"chunk_size": 999, "chunk_overlap": 1})
    assert missing.status_code == 404


def test_list_and_get_documents(client: TestClient, make_pdf: Callable[..., bytes]) -> None:
    doc_id = upload(client, make_pdf(PAGE_1)).json()["id"]
    assert [d["id"] for d in client.get("/api/documents").json()] == [doc_id]
    assert client.get(f"/api/documents/{doc_id}").json()["id"] == doc_id


def test_delete_removes_rows_and_file(
    client: TestClient, storage: DocumentStorage, make_pdf: Callable[..., bytes]
) -> None:
    doc_id = upload(client, make_pdf(PAGE_1)).json()["id"]

    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert client.get(f"/api/documents/{doc_id}").status_code == 404
    assert client.get(f"/api/documents/{doc_id}/chunks").status_code == 404
    assert list(storage.root.glob("*.pdf")) == []
    assert client.delete(f"/api/documents/{doc_id}").status_code == 404


def test_unknown_document_returns_consistent_404(client: TestClient) -> None:
    response = client.get("/api/documents/999999")
    assert response.status_code == 404
    assert response.json() == {
        "error": {"code": "not_found", "message": "Document 999999 not found"}
    }
