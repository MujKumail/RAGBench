"""Experiment management end to end: real DB and FAISS; fake embedder, reranker and LLM.

Runs execute synchronously here (InlineRunExecutor), so a 202 response already contains
the finished run.
"""

import csv
import io
import json
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.experiments.runner import execute_run, recover_interrupted_runs
from app.generation.llm_client import LLMRateLimitError, LLMResponseError
from app.models import ExperimentRun
from app.services.index_service import index_cache
from tests.conftest import FakeLLMClient, InlineRunExecutor

FAISS_PAGE = " ".join(
    f"FAISS performs vector similarity search over dense embeddings, note {i}." for i in range(4))
SQL_PAGE = " ".join(
    f"PostgreSQL is a relational database that stores tables and rows, note {i}." for i in range(4))
CHUNKING = {"chunk_size": 200, "chunk_overlap": 40}


def judge_json(correctness: int = 5) -> str:
    return json.dumps({
        "claims": [{"claim": "c", "supported": True, "sources": ["S1"]}],
        "answer_relevance": 5,
        "context": [{"source": "S1", "relevant": True}],
        "correctness": correctness,
        "reasoning": "ok",
    })


@pytest.fixture
def experiment(client: TestClient, make_pdf: Callable[..., bytes]) -> dict:
    doc = client.post("/api/documents/upload", files={
        "file": ("doc.pdf", make_pdf(FAISS_PAGE, SQL_PAGE), "application/pdf")}).json()
    ds = client.post("/api/datasets", json={"name": "exp-ds"}).json()["id"]
    url = f"/api/datasets/{ds}/questions"
    for body in (
        {"question_key": "q1", "question": "What does FAISS do with vector similarity search?",
         "reference_answer": "Vector similarity search.", "verified": True,
         "evidence": [{"document_id": doc["id"], "page_number": 1,
                       "quote": "FAISS performs vector similarity search over dense embeddings, note 0."}]},
        {"question_key": "q2", "question": "Which relational database stores tables?",
         "reference_answer": "PostgreSQL.", "verified": True,
         "evidence": [{"document_id": doc["id"], "page_number": 2,
                       "quote": "PostgreSQL is a relational database that stores tables and rows, note 0."}]},
        {"question_key": "u1", "question": "What did the training cost?", "answerable": False,
         "verified": True},
    ):
        assert client.post(url, json=body).status_code == 201
    e = client.post("/api/experiments", json={"name": "study", "dataset_id": ds})
    assert e.status_code == 201, e.text
    return {"id": e.json()["id"], "dataset_id": ds, "doc": doc["id"]}


def start_run(client: TestClient, exp: dict, label: str = "", **config):
    return client.post(f"/api/experiments/{exp['id']}/runs",
                       json={"label": label, "config": {**CHUNKING, **config}})


# ---- retrieval runs ----------------------------------------------------------------


def test_retrieval_run_stores_resolved_config_results_and_summary(
    client: TestClient, experiment: dict, llm: FakeLLMClient
) -> None:
    response = start_run(client, experiment, "baseline", top_k=3)
    assert response.status_code == 202, response.text
    run = response.json()

    assert run["status"] == "completed" and run["error"] is None
    assert (run["total_questions"], run["completed_questions"]) == (3, 3)
    # Every value is explicit in the stored config; LLM settings are None in retrieval mode.
    cfg = run["config"]
    assert cfg["document_ids"] == [experiment["doc"]] and cfg["candidate_k"] == 3
    assert cfg["reranker_model"] is None and cfg["llm_model"] is None
    assert len(run["config_hash"]) == 64
    env = run["environment"]
    assert env["embedding_model"]["revision"] and env["dataset"]["version"] == 1
    assert env["estimated_max_llm_calls"] == 0 and env["warnings"] == []
    assert run["summary"]["metrics"]["reciprocal_rank"]["n"] == 2  # u1 has no ground truth
    assert run["summary"]["partial"] is False
    assert llm.calls == []  # retrieval mode never calls the LLM

    results = client.get(f"/api/runs/{run['id']}/results").json()
    assert [r["question_key"] for r in results] == ["q1", "q2", "u1"]
    assert results[0]["relevant_chunk_ids"] and results[0]["answer"] is None
    # Using the dataset in a run locks it.
    assert client.get(f"/api/datasets/{experiment['dataset_id']}").json()["locked"] is True


def test_invalid_run_configs_are_rejected_before_queueing(
    client: TestClient, experiment: dict, run_executor: InlineRunExecutor
) -> None:
    assert start_run(client, experiment, embedding_model="no-such-model").status_code == 422
    bad_keys = start_run(client, experiment, question_keys=["q1", "zz"])
    assert bad_keys.status_code == 422 and "zz" in bad_keys.json()["error"]["message"]
    assert start_run(client, experiment, document_ids=[999999]).status_code == 422
    assert run_executor.submitted == []


def test_identical_configs_get_identical_hashes(client: TestClient, experiment: dict) -> None:
    a = start_run(client, experiment).json()
    b = start_run(client, experiment, top_k=5, rerank=False).json()  # explicit defaults
    c = start_run(client, experiment, top_k=3).json()
    assert a["config_hash"] == b["config_hash"] != c["config_hash"]


def _comparable(results: list[dict]) -> list[tuple]:
    keys = ("question_key", "retrieved_chunk_ids", "relevant_chunk_ids", "precision_at_k",
            "recall_at_k", "evidence_recall_at_k", "reciprocal_rank", "pre_rerank_scores",
            "answer", "abstained", "faithfulness", "answer_relevance", "context_relevance",
            "answer_correctness")
    return [tuple(json.dumps(r[k], sort_keys=True) for k in keys) for r in results]


def test_repeating_a_retrieval_config_reproduces_every_result(
    client: TestClient, experiment: dict
) -> None:
    """Same config -> same chunks in the same order and the same scores, even after the
    in-memory index cache is dropped (as after a server restart)."""
    first = start_run(client, experiment, top_k=3, rerank=True, candidate_k=6).json()
    index_cache.clear()
    second = start_run(client, experiment, top_k=3, rerank=True, candidate_k=6).json()
    assert first["config_hash"] == second["config_hash"]
    assert first["summary"]["metrics"] == second["summary"]["metrics"]
    results = [client.get(f"/api/runs/{r['id']}/results").json() for r in (first, second)]
    assert _comparable(results[0]) == _comparable(results[1])


def test_repeating_a_full_run_replays_cached_llm_responses(
    client: TestClient, experiment: dict, llm: FakeLLMClient
) -> None:
    """Hosted LLMs are not bit-for-bit deterministic even at temperature 0, so exact
    reproduction of a full run relies on the response cache: no new calls, same scores."""
    llm.queue = ["FAISS [S1].", judge_json(4), "PostgreSQL [S1].", judge_json(2),
                 "INSUFFICIENT_CONTEXT: not stated."]
    first = start_run(client, experiment, mode="full", top_k=2).json()
    calls = len(llm.calls)
    llm.answer = "a different answer that must not be used"
    second = start_run(client, experiment, mode="full", top_k=2).json()
    assert len(llm.calls) == calls
    assert second["summary"]["llm"]["cache_hits"] == 5
    assert first["summary"]["metrics"] == second["summary"]["metrics"]
    results = [client.get(f"/api/runs/{r['id']}/results").json() for r in (first, second)]
    assert _comparable(results[0]) == _comparable(results[1])


# ---- full runs (generation + judge) ------------------------------------------------


def test_full_run_generates_judges_and_scores_abstention(
    client: TestClient, experiment: dict, llm: FakeLLMClient
) -> None:
    llm.queue = [
        "FAISS performs vector similarity search [S1].", judge_json(5),   # q1
        "PostgreSQL [S1].", judge_json(3),                                  # q2
        "INSUFFICIENT_CONTEXT: not stated.",                                # u1: no judge call
    ]
    run = start_run(client, experiment, mode="full", top_k=2).json()
    assert run["status"] == "completed", run["error"]
    assert run["config"]["llm_model"] == "test-model"
    assert run["config"]["judge_model"] == "openai/gpt-oss-120b"
    assert run["environment"]["prompts"]["rag_answer"]["sha256"]
    assert len(llm.calls) == 5

    s = run["summary"]
    assert s["metrics"]["answer_correctness"]["mean"] == pytest.approx((1.0 + 0.5) / 2)
    assert s["metrics"]["abstention_accuracy"] == {"mean": 1.0, "n": 3}
    assert s["llm"]["generation_calls"] == 3 and s["llm"]["judge_calls"] == 2

    results = {r["question_key"]: r for r in client.get(f"/api/runs/{run['id']}/results").json()}
    assert results["u1"]["abstained"] is True and results["u1"]["judge"] is None
    assert results["q1"]["generation"]["source_chunk_ids"]
    assert results["q1"]["judge"]["reasoning"] == "ok"


def test_unusable_answer_is_recorded_and_the_run_continues(
    client: TestClient, experiment: dict, llm: FakeLLMClient
) -> None:
    llm.queue = [LLMResponseError("The model returned an empty answer"),
                 "PostgreSQL [S1].", judge_json()]
    run = start_run(client, experiment, mode="full", question_keys=["q1", "q2"]).json()
    assert run["status"] == "completed"
    assert run["summary"]["errors"] == 1
    results = {r["question_key"]: r for r in client.get(f"/api/runs/{run['id']}/results").json()}
    assert results["q1"]["error"] == "The model returned an empty answer"
    assert results["q2"]["error"] is None


def test_rate_limit_stops_the_run_and_resume_reuses_cached_answers(
    client: TestClient, experiment: dict, llm: FakeLLMClient
) -> None:
    llm.queue = [
        "FAISS [S1].", judge_json(),                                   # q1 complete
        "PostgreSQL [S1].", LLMRateLimitError("Groq rate limit reached", retry_after=3600),
    ]
    run = start_run(client, experiment, mode="full", question_keys=["q1", "q2"]).json()
    assert run["status"] == "failed"
    assert "rate limit" in run["error"] and "resume" in run["error"]
    assert run["completed_questions"] == 1
    assert run["summary"]["partial"] is True
    calls_before = len(llm.calls)  # 4

    llm.queue = [judge_json()]  # only q2's judge should be needed
    resumed = client.post(f"/api/runs/{run['id']}/resume")
    assert resumed.status_code == 202
    assert resumed.json()["status"] == "completed"
    assert resumed.json()["completed_questions"] == 2
    # q1 was not redone; q2's answer came from the cache; only the judge was called.
    assert len(llm.calls) - calls_before == 1
    q2 = client.get(f"/api/runs/{run['id']}/results").json()[1]
    assert q2["generation"]["cached"] is True and q2["judge"]["cached"] is False


# ---- lifecycle ---------------------------------------------------------------------


def test_queued_run_can_be_cancelled_then_resumed(
    client: TestClient, experiment: dict, run_executor: InlineRunExecutor
) -> None:
    run_executor.auto = False
    run = start_run(client, experiment).json()
    assert run["status"] == "queued"

    cancelled = client.post(f"/api/runs/{run['id']}/cancel").json()
    assert cancelled["status"] == "cancelled"
    assert client.post(f"/api/runs/{run['id']}/cancel").status_code == 409

    run_executor.auto = True
    assert client.post(f"/api/runs/{run['id']}/resume").json()["status"] == "completed"
    assert client.post(f"/api/runs/{run['id']}/resume").status_code == 409


def test_cancel_request_stops_a_running_run_between_questions(
    client: TestClient, experiment: dict, run_executor: InlineRunExecutor, db_session: Session
) -> None:
    run_executor.auto = False
    run_id = start_run(client, experiment).json()["id"]
    run = db_session.get(ExperimentRun, run_id)
    run.status = "running"  # as if the worker had started it
    db_session.commit()
    client.post(f"/api/runs/{run_id}/cancel")
    run.status = "queued"
    db_session.commit()

    execute_run(run_id, run_executor.deps)
    db_session.refresh(run)
    assert (run.status, run.completed_questions) == ("cancelled", 0)


def test_server_shutdown_interrupts_and_startup_recovers(
    client: TestClient, experiment: dict, run_executor: InlineRunExecutor, db_session: Session
) -> None:
    assert run_executor.started  # the app's lifespan started the executor
    run_executor.auto = False
    first = start_run(client, experiment).json()["id"]
    execute_run(first, run_executor.deps, should_stop=lambda: True)
    assert db_session.get(ExperimentRun, first).status == "interrupted"

    second = start_run(client, experiment).json()["id"]  # left queued, e.g. by a crash
    assert recover_interrupted_runs(db_session) == 1
    assert db_session.get(ExperimentRun, second).status == "interrupted"


def test_experiment_with_active_runs_cannot_be_deleted(
    client: TestClient, experiment: dict, run_executor: InlineRunExecutor
) -> None:
    run_executor.auto = False
    run_id = start_run(client, experiment).json()["id"]
    assert client.delete(f"/api/experiments/{experiment['id']}").status_code == 409
    client.post(f"/api/runs/{run_id}/cancel")
    assert client.delete(f"/api/experiments/{experiment['id']}").status_code == 204


def test_experiment_listing_and_duplicate_name(client: TestClient, experiment: dict) -> None:
    start_run(client, experiment)
    [summary] = client.get("/api/experiments").json()
    assert (summary["name"], summary["run_count"], summary["dataset_version"]) == ("study", 1, 1)
    detail = client.get(f"/api/experiments/{experiment['id']}").json()
    assert len(detail["runs"]) == 1
    dup = client.post("/api/experiments", json={"name": "study", "dataset_id": experiment["dataset_id"]})
    assert dup.status_code == 409


# ---- sweeps and comparison ---------------------------------------------------------


def test_sweep_creates_one_run_per_combination(client: TestClient, experiment: dict) -> None:
    response = client.post(f"/api/experiments/{experiment['id']}/sweep", json={
        "base": {"top_k": 3},
        "factors": [
            {"name": "chunking", "levels": [{"chunk_size": 200, "chunk_overlap": 40},
                                            {"chunk_size": 400, "chunk_overlap": 80}]},
            {"name": "reranking", "levels": [{"rerank": False}, {"rerank": True}]},
        ],
    })
    assert response.status_code == 202, response.text
    runs = response.json()
    assert len(runs) == 4 and all(r["status"] == "completed" for r in runs)
    assert runs[0]["label"] == "chunk_size=200, chunk_overlap=40 | rerank=False"
    assert {(r["config"]["chunk_size"], r["config"]["rerank"], r["config"]["top_k"]) for r in runs} == {
        (200, False, 3), (200, True, 3), (400, False, 3), (400, True, 3)}


@pytest.mark.parametrize(("factors", "message"), [
    ([{"name": "a", "levels": [{"no_such_setting": 1}]}], "unknown setting"),
    ([{"name": "a", "levels": [{"top_k": 1}]}, {"name": "b", "levels": [{"top_k": 2}]}],
     "changed by both"),
    ([{"name": "a", "levels": [{"top_k": i} for i in range(1, 6)]},
      {"name": "b", "levels": [{"chunk_size": s} for s in (200, 300, 400, 500, 600)]}],
     "maximum"),
    ([{"name": "a", "levels": [{"chunk_size": 200, "chunk_overlap": 400}]}], "Run 'chunk_size=200"),
])
def test_invalid_sweeps_create_nothing(
    client: TestClient, experiment: dict, factors: list, message: str
) -> None:
    response = client.post(f"/api/experiments/{experiment['id']}/sweep", json={"factors": factors})
    assert response.status_code == 422, response.text
    assert message in response.json()["error"]["message"]
    assert client.get(f"/api/experiments/{experiment['id']}").json()["runs"] == []


def test_compare_reports_paired_differences_and_varied_settings(
    client: TestClient, experiment: dict
) -> None:
    a = start_run(client, experiment, "no rerank", top_k=3).json()
    b = start_run(client, experiment, "rerank", top_k=3, rerank=True).json()
    response = client.get("/api/runs/compare", params={"run_ids": [a["id"], b["id"]]})
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["baseline_run_id"] == a["id"]
    assert body["varied_settings"]["rerank"] == [False, True]
    # rerank, reranker_model and candidate_k changed together: still one factor.
    assert not any("more than one factor" in w for w in body["warnings"])
    rr = next(m for m in body["metrics"] if m["metric"] == "reciprocal_rank")
    assert [s["run_id"] for s in rr["runs"]] == [a["id"], b["id"]]
    [paired] = rr["vs_baseline"]
    assert paired["n_pairs"] == 2 and paired["wins"] + paired["losses"] + paired["ties"] == 2
    expected = rr["runs"][1]["mean"] - rr["runs"][0]["mean"]
    assert paired["mean_difference"] == pytest.approx(expected)
    assert {q["question_key"] for q in body["questions"]} == {"q1", "q2", "u1"}


def test_compare_warns_about_confounded_and_identical_runs(
    client: TestClient, experiment: dict
) -> None:
    a = start_run(client, experiment, top_k=3).json()
    b = start_run(client, experiment, top_k=5, rerank=True).json()
    c = start_run(client, experiment, top_k=3).json()
    confounded = client.get("/api/runs/compare", params={"run_ids": [a["id"], b["id"]]}).json()
    assert any("more than one factor" in w for w in confounded["warnings"])
    same = client.get("/api/runs/compare", params={"run_ids": [a["id"], c["id"]]}).json()
    assert any("identical" in w for w in same["warnings"])


def test_compare_rejects_unfinished_duplicate_or_single_runs(
    client: TestClient, experiment: dict, run_executor: InlineRunExecutor
) -> None:
    done = start_run(client, experiment).json()["id"]
    run_executor.auto = False
    queued = start_run(client, experiment).json()["id"]
    url = "/api/runs/compare"
    assert client.get(url, params={"run_ids": [done, queued]}).status_code == 409
    assert client.get(url, params={"run_ids": [done, done]}).status_code == 422
    assert client.get(url, params={"run_ids": [done]}).status_code == 422


# ---- CSV export --------------------------------------------------------------------


def test_csv_export_is_excel_friendly_and_neutralises_formulas(
    client: TestClient, experiment: dict, llm: FakeLLMClient
) -> None:
    llm.queue = ["=HYPERLINK(\"http://evil\") [S1]", judge_json()]
    run = start_run(client, experiment, mode="full", question_keys=["q1"]).json()
    response = client.get(f"/api/runs/{run['id']}/results.csv")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert "attachment" in response.headers["content-disposition"]
    assert response.content.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for Excel
    rows = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
    assert len(rows) == 1 and rows[0]["question_key"] == "q1"
    assert rows[0]["answer"].startswith("'=HYPERLINK")
    assert rows[0]["reciprocal_rank"] == "1.0"


# ---- Markdown report ---------------------------------------------------------------


def test_report_is_built_from_stored_results(
    client: TestClient, experiment: dict, db_session: Session
) -> None:
    from app.reports.experiment_report import build_report

    base = start_run(client, experiment, "base", top_k=3).json()
    other = start_run(client, experiment, "deeper", top_k=5).json()
    report = build_report(db_session, experiment["id"])

    assert report.startswith("# Experiment report: study")
    assert f"| #{base['id']} (baseline) | base |" in report
    assert f"## Paired differences against #{base['id']}" in report
    mrr = other["summary"]["metrics"]["reciprocal_rank"]
    assert f"{mrr['mean']:.3f} ({mrr['n']})" in report  # the stored mean, not a recomputation
    assert "LLM usage" not in report  # retrieval-only runs make no LLM calls


def test_report_rejects_unknown_baseline(client: TestClient, experiment: dict, db_session: Session) -> None:
    from app.reports.experiment_report import build_report

    start_run(client, experiment)
    with pytest.raises(SystemExit):
        build_report(db_session, experiment["id"], baseline_id=999999)


def test_dataset_can_be_deleted_once_no_experiment_uses_it(
    client: TestClient, experiment: dict
) -> None:
    start_run(client, experiment)  # locks the dataset
    ds = experiment["dataset_id"]
    blocked = client.delete(f"/api/datasets/{ds}")
    assert blocked.status_code == 409
    assert blocked.json()["error"]["details"] == {"experiment_ids": [experiment["id"]]}

    assert client.delete(f"/api/experiments/{experiment['id']}").status_code == 204
    assert client.delete(f"/api/datasets/{ds}").status_code == 204
    # ...and with the dataset gone, its evidence document can be deleted too.
    assert client.delete(f"/api/documents/{experiment['doc']}").status_code == 204
