"""Retrieval metrics computed against human-labelled ground truth (no LLM involved).

Definitions (K = number of results the system was asked for):

* Precision@K = |relevant ∩ top-K| / K
  Missing slots (fewer than K results returned) count as non-relevant, so a system cannot
  score higher by returning less.
* Recall@K = |relevant ∩ top-K| / |relevant|
  Chunk-level: every relevant chunk counts. With overlapping or small chunks one evidence
  passage maps to several chunks, so this penalises such configurations even when the
  information was found. Use evidence recall to compare different chunk sizes.
* Evidence recall@K = evidence passages covered by >= 1 retrieved chunk / all passages
  Passage-level: "did we find each piece of information at least once?" Independent of how
  many chunks a passage is split into.
* Reciprocal rank = 1 / rank of the first relevant chunk (0 if none in the top K).
  MRR is its mean over questions.

Questions without ground truth (e.g. unanswerable ones) get None for every metric and are
excluded from averages; averages report how many questions they cover.
"""

from collections.abc import Sequence, Set
from dataclasses import dataclass

import numpy as np


def _check(retrieved: Sequence[str], k: int) -> list[str]:
    if k < 1:
        raise ValueError("k must be at least 1")
    if len(set(retrieved)) != len(retrieved):
        raise ValueError("retrieved contains duplicate ids")
    return list(retrieved[:k])


def precision_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float | None:
    top = _check(retrieved, k)
    if not relevant:
        return None
    return sum(1 for r in top if r in relevant) / k


def recall_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float | None:
    top = _check(retrieved, k)
    if not relevant:
        return None
    return sum(1 for r in top if r in relevant) / len(relevant)


def reciprocal_rank(retrieved: Sequence[str], relevant: Set[str], k: int) -> float | None:
    top = _check(retrieved, k)
    if not relevant:
        return None
    for rank, item in enumerate(top, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def evidence_recall_at_k(
    retrieved: Sequence[str], relevant_by_passage: Sequence[Set[str]], k: int
) -> float | None:
    """Fraction of evidence passages with at least one relevant chunk in the top K."""
    top = set(_check(retrieved, k))
    if not relevant_by_passage:
        return None
    return sum(1 for chunks in relevant_by_passage if chunks & top) / len(relevant_by_passage)


@dataclass(frozen=True)
class RetrievalScores:
    precision_at_k: float | None
    recall_at_k: float | None
    evidence_recall_at_k: float | None
    reciprocal_rank: float | None


def score_question(
    retrieved: Sequence[str], relevant_by_passage: Sequence[Set[str]], k: int
) -> RetrievalScores:
    """All metrics for one question. relevant_by_passage: relevant chunk ids per passage."""
    relevant = set().union(*relevant_by_passage) if relevant_by_passage else set()
    return RetrievalScores(
        precision_at_k=precision_at_k(retrieved, relevant, k),
        recall_at_k=recall_at_k(retrieved, relevant, k),
        evidence_recall_at_k=evidence_recall_at_k(retrieved, relevant_by_passage, k)
        if relevant
        else None,
        reciprocal_rank=reciprocal_rank(retrieved, relevant, k),
    )


def mean_or_none(values: Sequence[float | None]) -> tuple[float | None, int]:
    """Mean of the non-None values, and how many there were."""
    present = [v for v in values if v is not None]
    return (float(np.mean(present)) if present else None), len(present)
