"""The dashboard's step guide (workflow status) and the one-step sample project."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.api.workflow import get_sample_fetcher
from app.core.config import get_settings
from app.services import sample_service
from tests.test_experiments_api import experiment, start_run  # noqa: F401  (fixture)

PAGE = "RAG uses DPR as its retriever. The document index is built with FAISS."


def override(client: TestClient, dependency, value) -> None:
    client.app.dependency_overrides[dependency] = lambda: value


# ---- workflow status ---------------------------------------------------------------


def test_empty_installation_starts_at_the_first_step(client: TestClient, test_settings) -> None:
    override(client, get_settings, test_settings.model_copy(update={"groq_api_key": SecretStr("")}))
    status = client.get("/api/workflow").json()

    assert status == {
        "documents": 0, "pages": 0, "datasets": 0, "questions": 0, "verified_questions": 0,
        "experiments": 0, "runs": 0, "active_runs": 0, "completed_runs": 0,
        "latest_experiment_id": None, "compare_experiment_id": None, "compare_run_ids": [],
        "llm_configured": False, "sample_loaded": False,
    }


def test_status_counts_progress_and_finds_runs_to_compare(
    client: TestClient, experiment: dict, test_settings  # noqa: F811
) -> None:
    override(client, get_settings,
             test_settings.model_copy(update={"groq_api_key": SecretStr("gsk_test")}))
    first = client.get("/api/workflow").json()
    assert (first["documents"], first["pages"]) == (1, 2)
    assert (first["datasets"], first["questions"], first["verified_questions"]) == (1, 3, 3)
    assert first["experiments"] == 1 and first["latest_experiment_id"] == experiment["id"]
    assert first["runs"] == 0 and first["compare_experiment_id"] is None
    assert first["llm_configured"] is True  # a boolean only; the key is never returned
    assert "gsk_test" not in json.dumps(first)

    a = start_run(client, experiment, "a", top_k=1).json()
    one = client.get("/api/workflow").json()
    assert (one["runs"], one["completed_runs"], one["compare_experiment_id"]) == (1, 1, None)

    b = start_run(client, experiment, "b", top_k=2).json()
    two = client.get("/api/workflow").json()
    assert (two["completed_runs"], two["active_runs"]) == (2, 0)
    assert two["compare_experiment_id"] == experiment["id"]
    assert two["compare_run_ids"] == [a["id"], b["id"]]  # oldest first: the natural baseline

    # A new version of the (now locked) set replaces the old one in the counts.
    v2 = client.post(f"/api/datasets/{experiment['dataset_id']}/versions")
    assert v2.status_code == 201, v2.text
    q = v2.json()["questions"][0]
    assert client.put(f"/api/questions/{q['id']}", json={
        "question_key": q["question_key"], "question": q["question"], "answerable": True,
        "verified": False, "evidence": [{"document_id": e["document_id"], "page_number": e["page_number"],
                                         "quote": e["quote"]} for e in q["evidence"]]}).status_code == 200
    three = client.get("/api/workflow").json()
    assert (three["datasets"], three["questions"], three["verified_questions"]) == (1, 3, 2)


# ---- sample project ----------------------------------------------------------------


@pytest.fixture
def sample(tmp_path: Path, make_pdf: Callable[..., bytes], client: TestClient, test_settings,
           monkeypatch: pytest.MonkeyPatch) -> dict:
    """A stand-in sample: a small PDF, its question set on disk, and a fake downloader."""
    pdf = make_pdf(PAGE)
    sha = hashlib.sha256(pdf).hexdigest()
    monkeypatch.setattr(sample_service, "SAMPLE", sample_service.SampleProject(
        title="Test paper", pdf_url="https://example.invalid/paper.pdf", pdf_sha256=sha,
        pdf_filename="paper.pdf", dataset_file="sample.json"))
    (tmp_path / "sample.json").write_text(json.dumps({
        "format_version": 1, "name": "sample-set", "description": "checked",
        "questions": [
            {"question_key": "q1", "question": "What retriever does RAG use?",
             "reference_answer": "DPR.", "verified": True,
             "evidence": [{"document_sha256": sha, "page_number": 1,
                           "quote": "RAG uses DPR as its retriever."}]},
            {"question_key": "u1", "question": "What did training cost?", "answerable": False,
             "verified": True},
        ],
    }), encoding="utf-8")
    override(client, get_settings, test_settings.model_copy(update={"datasets_dir": tmp_path}))
    calls: list[str] = []

    def fetch(url: str, max_bytes: int) -> bytes:
        calls.append(url)
        return state["pdf"]

    state = {"pdf": pdf, "calls": calls}
    override(client, get_sample_fetcher, fetch)
    return state


def test_sample_loads_the_paper_and_its_checked_questions(client: TestClient, sample: dict) -> None:
    response = client.post("/api/sample")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["title"] == "Test paper"
    assert body["document_created"] is True and body["dataset_created"] is True
    assert sample["calls"] == ["https://example.invalid/paper.pdf"]

    dataset = client.get(f"/api/datasets/{body['dataset_id']}").json()
    assert (dataset["name"], dataset["question_count"], dataset["verified_count"]) == ("sample-set", 2, 2)
    [evidence] = dataset["questions"][0]["evidence"]
    assert evidence["document_id"] == body["document_id"]
    assert client.get("/api/workflow").json()["sample_loaded"] is True


def test_loading_the_sample_again_reuses_what_exists(client: TestClient, sample: dict) -> None:
    first = client.post("/api/sample").json()
    second = client.post("/api/sample").json()

    assert (second["document_id"], second["dataset_id"]) == (first["document_id"], first["dataset_id"])
    assert second["document_created"] is False and second["dataset_created"] is False
    assert len(sample["calls"]) == 1  # the paper is not downloaded again
    assert len(client.get("/api/datasets").json()) == 1


def test_an_edited_copy_of_the_questions_is_not_mistaken_for_the_sample(
    client: TestClient, sample: dict
) -> None:
    first = client.post("/api/sample").json()
    q = client.get(f"/api/datasets/{first['dataset_id']}").json()["questions"][1]
    assert client.put(f"/api/questions/{q['id']}", json={
        "question_key": "u1", "question": "Changed?", "answerable": False}).status_code == 200

    second = client.post("/api/sample").json()
    assert second["dataset_created"] is True and second["dataset_id"] != first["dataset_id"]


def test_a_different_paper_is_refused_and_nothing_is_saved(
    client: TestClient, sample: dict, make_pdf: Callable[..., bytes]
) -> None:
    sample["pdf"] = make_pdf("Some other paper entirely.")
    response = client.post("/api/sample")

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "sample_unavailable"
    assert client.get("/api/documents").json() == []
    assert client.get("/api/datasets").json() == []


def test_a_download_failure_gives_a_readable_error(client: TestClient, sample: dict) -> None:
    def offline(url: str, max_bytes: int) -> bytes:
        raise sample_service.SampleUnavailableError("Could not download the sample paper from arXiv.")

    override(client, get_sample_fetcher, offline)
    response = client.post("/api/sample")

    assert response.status_code == 502
    assert "Could not download" in response.json()["error"]["message"]


def test_download_refuses_oversized_files(monkeypatch: pytest.MonkeyPatch) -> None:
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, n: int) -> bytes:
            return b"x" * n

    monkeypatch.setattr(sample_service.urllib.request, "urlopen", lambda *a, **k: Response())
    with pytest.raises(sample_service.SampleUnavailableError, match="larger than"):
        sample_service.download("https://example.invalid/p.pdf", 10)


def test_download_turns_network_errors_into_a_readable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_a, **_k):
        raise sample_service.urllib.error.URLError("no route to host")

    monkeypatch.setattr(sample_service.urllib.request, "urlopen", fail)
    with pytest.raises(sample_service.SampleUnavailableError, match="Could not download"):
        sample_service.download("https://example.invalid/p.pdf", 10)
