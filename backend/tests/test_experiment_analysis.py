"""Run summaries and paired comparison statistics (pure functions)."""

from dataclasses import dataclass, field
from typing import Any

import pytest

from app.experiments.analysis import (
    bootstrap_ci,
    compare_paired,
    metric_value,
    summarize,
    varied_settings,
)


@dataclass
class R:
    question_id: int = 1
    question_key: str = "q1"
    answerable: bool = True
    verified: bool = True
    error: str | None = None
    precision_at_k: float | None = None
    recall_at_k: float | None = None
    evidence_recall_at_k: float | None = None
    reciprocal_rank: float | None = None
    pre_rerank_scores: dict[str, Any] | None = None
    retrieval_ms: float | None = 10.0
    abstained: bool | None = None
    abstention_correct: bool | None = None
    faithfulness: float | None = None
    answer_relevance: float | None = None
    context_relevance: float | None = None
    answer_correctness: float | None = None
    generation: dict[str, Any] | None = None
    judge: dict[str, Any] | None = field(default=None)


def test_metric_value_skips_failed_questions_and_converts_abstention() -> None:
    assert metric_value(R(reciprocal_rank=0.5), "reciprocal_rank") == 0.5
    assert metric_value(R(reciprocal_rank=0.5, error="boom"), "reciprocal_rank") is None
    assert metric_value(R(abstention_correct=False), "abstention_accuracy") == 0.0
    assert metric_value(R(), "abstention_accuracy") is None


def test_retrieval_summary_averages_only_labelled_questions() -> None:
    results = [
        R(1, reciprocal_rank=1.0, precision_at_k=0.2),
        R(2, reciprocal_rank=0.5, precision_at_k=0.4, verified=False),
        R(3, answerable=False),  # no ground truth: excluded from means
        R(4, reciprocal_rank=0.0, error="failed"),  # excluded too
    ]
    s = summarize(results, "retrieval")
    assert s["metrics"]["reciprocal_rank"] == {"mean": 0.75, "n": 2}
    assert s["metrics"]["precision_at_k"]["mean"] == pytest.approx(0.3)
    assert (s["questions"], s["errors"], s["unverified_questions"]) == (4, 1, 1)
    assert "faithfulness" not in s["metrics"] and "llm" not in s
    assert "pre_rerank_metrics" not in s


def test_full_summary_counts_abstention_cache_and_tokens() -> None:
    gen = {"llm_called": True, "cached": False, "prompt_tokens": 100, "completion_tokens": 10,
           "latency_ms": 50.0}
    results = [
        R(1, abstained=False, abstention_correct=True, faithfulness=1.0, generation=gen,
          judge={"cached": True, "prompt_tokens": 200, "completion_tokens": 20}),
        R(2, abstained=True, abstention_correct=False, generation={**gen, "cached": True}),
        R(3, answerable=False, abstained=True, abstention_correct=True, generation=gen),
    ]
    s = summarize(results, "full")
    assert s["metrics"]["abstention_accuracy"]["mean"] == pytest.approx(2 / 3)
    assert s["metrics"]["faithfulness"] == {"mean": 1.0, "n": 1}
    assert s["abstention"]["answered_when_answerable"] == {"mean": 0.5, "n": 2}
    assert s["abstention"]["abstained_when_unanswerable"] == {"mean": 1.0, "n": 1}
    assert s["llm"]["generation_calls"] == 2  # one generation was cached
    assert s["llm"]["judge_calls"] == 0
    assert s["llm"]["cache_hits"] == 2
    # Only calls actually sent count: 2 fresh generations; the cached ones are free.
    assert s["llm"]["prompt_tokens"] == 100 * 2


def test_compare_paired_counts_wins_and_uses_shared_questions_only() -> None:
    baseline = {1: 0.0, 2: 0.5, 3: 1.0, 4: None, 5: 0.2}
    other = {1: 1.0, 2: 0.5, 3: 0.5, 4: 1.0}  # q4: baseline None; q5: missing in other
    p = compare_paired(baseline, other)
    assert (p.n_pairs, p.wins, p.losses, p.ties) == (3, 1, 1, 1)
    assert p.mean_difference == pytest.approx((1.0 + 0.0 - 0.5) / 3)
    assert p.ci_low is not None and p.ci_low <= p.mean_difference <= p.ci_high


def test_bootstrap_ci_is_deterministic_and_needs_two_pairs() -> None:
    diffs = [0.1, 0.3, -0.2, 0.5, 0.0, 0.25]
    assert bootstrap_ci(diffs) == bootstrap_ci(diffs)
    assert bootstrap_ci([0.4]) is None
    low, high = bootstrap_ci([0.2] * 10)
    assert low == pytest.approx(0.2) and high == pytest.approx(0.2)  # no variation, no width


def test_varied_settings_lists_only_differing_keys() -> None:
    configs = [
        {"chunk_size": 200, "rerank": False, "document_ids": [1]},
        {"chunk_size": 400, "rerank": False, "document_ids": [1]},
    ]
    assert varied_settings(configs) == {"chunk_size": [200, 400]}
