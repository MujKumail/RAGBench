"""Retrieval metrics on hand-computed examples."""

import pytest

from app.evaluation.retrieval_metrics import (
    evidence_recall_at_k,
    mean_or_none,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    score_question,
)

RETRIEVED = ["a", "b", "c", "d", "e"]


def test_precision_at_k() -> None:
    assert precision_at_k(RETRIEVED, {"b", "d", "x"}, k=5) == pytest.approx(2 / 5)
    assert precision_at_k(RETRIEVED, {"b", "d", "x"}, k=2) == pytest.approx(1 / 2)
    assert precision_at_k(RETRIEVED, {"z"}, k=5) == 0.0


def test_precision_counts_missing_results_as_non_relevant() -> None:
    assert precision_at_k(["a"], {"a"}, k=5) == pytest.approx(1 / 5)


def test_recall_at_k() -> None:
    assert recall_at_k(RETRIEVED, {"b", "d", "x", "y"}, k=5) == pytest.approx(2 / 4)
    assert recall_at_k(RETRIEVED, {"b", "d", "x", "y"}, k=1) == 0.0
    assert recall_at_k(RETRIEVED, {"a"}, k=1) == 1.0


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(RETRIEVED, {"a"}, k=5) == 1.0
    assert reciprocal_rank(RETRIEVED, {"c", "e"}, k=5) == pytest.approx(1 / 3)
    assert reciprocal_rank(RETRIEVED, {"e"}, k=4) == 0.0  # outside the top K
    assert reciprocal_rank(RETRIEVED, {"z"}, k=5) == 0.0


def test_mrr_over_questions() -> None:
    rrs = [reciprocal_rank(RETRIEVED, rel, k=5) for rel in ({"a"}, {"c"}, {"z"})]
    assert mean_or_none(rrs) == (pytest.approx((1 + 1 / 3 + 0) / 3), 3)


def test_evidence_recall_counts_passages_not_chunks() -> None:
    # Passage 1 was split into 3 chunks, only one retrieved; passage 2 not found.
    passages = [{"a", "p", "q"}, {"z"}]
    assert evidence_recall_at_k(RETRIEVED, passages, k=5) == pytest.approx(1 / 2)
    # Chunk-level recall is lower, because it wants all of a, p, q.
    assert recall_at_k(RETRIEVED, {"a", "p", "q", "z"}, k=5) == pytest.approx(1 / 4)


def test_empty_retrieval_scores_zero() -> None:
    scores = score_question([], [{"a"}], k=5)
    assert (scores.precision_at_k, scores.recall_at_k, scores.reciprocal_rank) == (0.0, 0.0, 0.0)
    assert scores.evidence_recall_at_k == 0.0


def test_question_without_ground_truth_gets_none() -> None:
    scores = score_question(RETRIEVED, [], k=5)
    assert scores.precision_at_k is None and scores.recall_at_k is None
    assert scores.reciprocal_rank is None and scores.evidence_recall_at_k is None


def test_passage_that_maps_to_no_chunk_still_counts_as_missed() -> None:
    scores = score_question(RETRIEVED, [{"a"}, set()], k=5)
    assert scores.evidence_recall_at_k == pytest.approx(1 / 2)
    assert scores.recall_at_k == 1.0


@pytest.mark.parametrize("k", [0, -1])
def test_invalid_k_is_rejected(k: int) -> None:
    with pytest.raises(ValueError):
        precision_at_k(RETRIEVED, {"a"}, k=k)


def test_duplicate_retrieved_ids_are_rejected() -> None:
    with pytest.raises(ValueError):
        recall_at_k(["a", "a"], {"a"}, k=2)


def test_mean_ignores_none() -> None:
    assert mean_or_none([1.0, None, 0.0]) == (0.5, 2)
    assert mean_or_none([None]) == (None, 0)
