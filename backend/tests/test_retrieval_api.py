"""Integration tests for indexing and semantic search (fake embedder and reranker)."""

from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from app.services.index_service import IndexStore, index_cache

FAISS_PAGE = "FAISS performs vector similarity search over embeddings. " * 5
GROQ_PAGE = "Groq hosts a language model that generates the final answer text. " * 5
SQL_PAGE = "PostgreSQL is a relational database that stores tables and rows. " * 5


def upload(client: TestClient, pdf: bytes, name: str = "doc.pdf") -> int:
    response = client.post("/api/documents/upload", files={"file": (name, pdf, "application/pdf")})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def search(client: TestClient, doc_ids: list[int], query: str, **extra):
    body = {"query": query, "document_ids": doc_ids, "chunk_size": 200, "chunk_overlap": 40,
            "embedding_model": "all-MiniLM-L6-v2", "top_k": 3, **extra}
    return client.post("/api/retrieval/search", json=body)


def test_models_endpoint_lists_both_embedding_models(client: TestClient) -> None:
    body = client.get("/api/models").json()
    keys = {m["key"] for m in body["embedding_models"]}
    assert keys == {"all-MiniLM-L6-v2", "bge-small-en-v1.5"}
    assert all(m["dimension"] == 384 for m in body["embedding_models"])
    assert body["default_reranker_model"] in {m["key"] for m in body["reranker_models"]}


def test_search_returns_most_similar_chunks_with_metadata(
    client: TestClient, make_pdf: Callable[..., bytes]
) -> None:
    doc_id = upload(client, make_pdf(FAISS_PAGE, GROQ_PAGE, SQL_PAGE))
    response = search(client, [doc_id], "vector similarity search with FAISS")

    assert response.status_code == 200, response.text
    body = response.json()
    results = body["results"]
    assert len(results) == 3
    assert [r["rank"] for r in results] == [1, 2, 3]
    assert results[0]["page_number"] == 1
    assert results[0]["filename"] == "doc.pdf"
    assert results[0]["chunk_id"].startswith(f"document_{doc_id}_s200_o40_chunk_")
    sims = [r["similarity"] for r in results]
    assert sims == sorted(sims, reverse=True)
    assert body["pre_rerank"] is None and body["rerank_ms"] is None
    assert body["indexes_built"] == 1
    assert body["embed_ms"] >= 0 and body["search_ms"] >= 0


def test_index_is_built_once_then_reused(
    client: TestClient, make_pdf: Callable[..., bytes], embedding_provider
) -> None:
    doc_id = upload(client, make_pdf(FAISS_PAGE, GROQ_PAGE))
    search(client, [doc_id], "vector search")
    embedded = embedding_provider.get("all-MiniLM-L6-v2").documents_embedded
    assert embedded > 0

    second = search(client, [doc_id], "language model")
    assert second.json()["indexes_built"] == 0
    assert embedding_provider.get("all-MiniLM-L6-v2").documents_embedded == embedded


def test_index_survives_restart_and_is_reloaded_from_disk(
    client: TestClient, make_pdf: Callable[..., bytes], embedding_provider
) -> None:
    doc_id = upload(client, make_pdf(FAISS_PAGE, GROQ_PAGE))
    first = search(client, [doc_id], "vector search").json()
    embedded = embedding_provider.get("all-MiniLM-L6-v2").documents_embedded

    index_cache.clear()  # simulate a process restart: nothing loaded in memory
    second = search(client, [doc_id], "vector search").json()
    assert second["indexes_built"] == 0
    assert embedding_provider.get("all-MiniLM-L6-v2").documents_embedded == embedded
    assert [r["chunk_id"] for r in second["results"]] == [r["chunk_id"] for r in first["results"]]


def test_corrupted_index_file_is_detected_and_rebuilt(
    client: TestClient, make_pdf: Callable[..., bytes], index_store: IndexStore
) -> None:
    doc_id = upload(client, make_pdf(FAISS_PAGE))
    search(client, [doc_id], "vector search")
    [faiss_file] = list(index_store.root.rglob("*.faiss"))
    faiss_file.write_bytes(b"garbage")
    index_cache.clear()

    response = search(client, [doc_id], "vector search")
    assert response.status_code == 200
    assert response.json()["indexes_built"] == 1


def test_each_embedding_model_gets_its_own_index(
    client: TestClient, make_pdf: Callable[..., bytes]
) -> None:
    doc_id = upload(client, make_pdf(FAISS_PAGE))
    search(client, [doc_id], "vector search", embedding_model="all-MiniLM-L6-v2")
    search(client, [doc_id], "vector search", embedding_model="bge-small-en-v1.5")
    models = {i["embedding_model"] for i in client.get("/api/indexes").json()}
    assert models == {"all-MiniLM-L6-v2", "bge-small-en-v1.5"}


def test_search_across_two_documents_merges_results(
    client: TestClient, make_pdf: Callable[..., bytes]
) -> None:
    faiss_doc = upload(client, make_pdf(FAISS_PAGE), "faiss.pdf")
    sql_doc = upload(client, make_pdf(SQL_PAGE), "sql.pdf")
    results = search(client, [faiss_doc, sql_doc], "relational database tables").json()["results"]
    assert results[0]["document_id"] == sql_doc
    sims = [r["similarity"] for r in results]
    assert sims == sorted(sims, reverse=True)


def test_reranking_reorders_candidates_and_keeps_pre_rerank_list(
    client: TestClient, make_pdf: Callable[..., bytes]
) -> None:
    doc_id = upload(client, make_pdf(FAISS_PAGE, GROQ_PAGE, SQL_PAGE))
    body = search(client, [doc_id], "vector similarity search with FAISS", rerank=True).json()

    # FAISS ranks the FAISS page first; the fake reranker prefers chunks saying "database".
    assert body["pre_rerank"][0]["page_number"] == 1
    assert body["results"][0]["page_number"] == 3
    assert body["results"][0]["rerank_score"] > 0
    assert [r["rank"] for r in body["results"]] == [1, 2, 3]
    assert body["reranker_model"] == "ms-marco-MiniLM-L6-v2"
    assert body["candidate_k"] >= body["top_k"]
    assert body["rerank_ms"] is not None


def test_build_index_endpoint_is_idempotent(
    client: TestClient, make_pdf: Callable[..., bytes]
) -> None:
    doc_id = upload(client, make_pdf(FAISS_PAGE))
    body = {"document_id": doc_id, "chunk_size": 400, "chunk_overlap": 80,
            "embedding_model": "bge-small-en-v1.5"}
    first = client.post("/api/indexes", json=body)
    second = client.post("/api/indexes", json=body)
    assert first.status_code == 201 and first.json()["built_now"] is True
    assert second.status_code == 200 and second.json()["built_now"] is False
    assert first.json()["dimension"] == 384
    assert first.json()["num_vectors"] > 0
    assert second.json()["id"] == first.json()["id"]


def test_invalid_search_requests(client: TestClient, make_pdf: Callable[..., bytes]) -> None:
    doc_id = upload(client, make_pdf(FAISS_PAGE))
    assert search(client, [doc_id], "q", top_k=0).status_code == 422
    assert search(client, [doc_id], "q", top_k=51).status_code == 422
    assert search(client, [doc_id], "").status_code == 422
    assert search(client, [doc_id], "   ").status_code == 422
    assert search(client, [], "q").status_code == 422
    assert search(client, [doc_id], "q", rerank=True, top_k=5, candidate_k=3).status_code == 422
    unknown = search(client, [doc_id], "q", embedding_model="no-such-model")
    assert unknown.status_code == 422
    assert "Unknown embedding model" in unknown.json()["error"]["message"]
    assert search(client, [999999], "q").status_code == 404


def test_deleting_document_removes_its_index_files(
    client: TestClient, make_pdf: Callable[..., bytes], index_store: IndexStore
) -> None:
    doc_id = upload(client, make_pdf(FAISS_PAGE))
    search(client, [doc_id], "vector search")
    assert list(index_store.root.rglob("*.faiss"))

    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert list(index_store.root.rglob("*.faiss")) == []
    assert list(index_store.root.rglob("*.json")) == []
    assert client.get("/api/indexes", params={"document_id": doc_id}).json() == []


def test_index_files_stay_inside_the_vector_store(index_store: IndexStore) -> None:
    with pytest.raises(ValueError):
        index_store.stem_path("../../outside")
