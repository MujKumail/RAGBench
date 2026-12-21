"""Run summaries and paired comparisons between runs. Pure functions, no database access.

Comparing two configurations on the same questions is a *paired* comparison: question
difficulty varies far more than the effect of a setting, so we compare each question with
itself (run B minus run A) instead of comparing two averages.

For each metric we report:
* wins / losses / ties: on how many questions B scored higher / lower / the same as A;
* mean difference with a 95% bootstrap confidence interval (resampling questions).

How to read the interval: if it includes 0, this dataset cannot tell the two runs apart
for that metric. With small datasets (tens of questions) intervals are wide; that is the
honest answer, not a bug. A bootstrap interval is a rough guide, not a significance test,
and comparing many metrics and runs at once makes some "differences" appear by chance.
"""

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

RETRIEVAL_METRICS = ("precision_at_k", "recall_at_k", "evidence_recall_at_k", "reciprocal_rank")
ANSWER_METRICS = ("faithfulness", "answer_relevance", "context_relevance", "answer_correctness")
ABSTENTION_METRIC = "abstention_accuracy"
ALL_METRICS = (*RETRIEVAL_METRICS, *ANSWER_METRICS, ABSTENTION_METRIC)

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0  # fixed, so the same results always give the same interval
TIE_TOLERANCE = 1e-9


class ResultLike(Protocol):
    """The RunResult fields the analysis reads (lets tests use simple objects)."""

    question_id: int
    question_key: str
    answerable: bool
    verified: bool
    error: str | None
    abstained: bool | None
    abstention_correct: bool | None
    pre_rerank_scores: dict[str, Any] | None
    retrieval_ms: float | None
    generation: dict[str, Any] | None
    judge: dict[str, Any] | None


def metric_value(result: ResultLike, metric: str) -> float | None:
    """One question's value for a metric; None when not applicable or the question failed."""
    if result.error is not None:
        return None
    if metric == ABSTENTION_METRIC:
        return None if result.abstention_correct is None else float(result.abstention_correct)
    value = getattr(result, metric)
    return None if value is None else float(value)


def _stats(values: Iterable[float | None]) -> dict[str, Any]:
    present = [v for v in values if v is not None]
    return {"mean": float(np.mean(present)) if present else None, "n": len(present)}


def _rate(flags: list[bool]) -> dict[str, Any]:
    return {"mean": sum(flags) / len(flags) if flags else None, "n": len(flags)}


def summarize(results: Sequence[ResultLike], mode: str) -> dict[str, Any]:
    """Aggregate a run's per-question results. Metric means skip not-applicable values
    (e.g. retrieval metrics of unanswerable questions) and report how many were averaged."""
    ok = [r for r in results if r.error is None]
    metrics = RETRIEVAL_METRICS + (ANSWER_METRICS + (ABSTENTION_METRIC,) if mode == "full" else ())
    summary: dict[str, Any] = {
        "questions": len(results),
        "errors": len(results) - len(ok),
        "unverified_questions": sum(1 for r in results if not r.verified),
        "metrics": {m: _stats(metric_value(r, m) for r in results) for m in metrics},
        "mean_retrieval_ms": _stats(r.retrieval_ms for r in ok)["mean"],
    }
    if any(r.pre_rerank_scores for r in ok):
        summary["pre_rerank_metrics"] = {
            m: _stats((r.pre_rerank_scores or {}).get(m) for r in ok) for m in RETRIEVAL_METRICS
        }
    if mode == "full":
        answerable = [r for r in ok if r.answerable and r.abstained is not None]
        unanswerable = [r for r in ok if not r.answerable and r.abstained is not None]
        gens = [r.generation for r in ok if r.generation]
        judges = [r.judge for r in ok if r.judge]
        # Tokens actually sent to the provider by this run (cache hits cost nothing).
        fresh = [g for g in gens if g.get("llm_called") and not g.get("cached")]
        fresh += [j for j in judges if not j.get("cached")]
        summary["abstention"] = {
            "answered_when_answerable": _rate([not r.abstained for r in answerable]),
            "abstained_when_unanswerable": _rate([bool(r.abstained) for r in unanswerable]),
        }
        summary["judge_errors"] = sum(1 for j in judges if j.get("error"))
        summary["llm"] = {
            "generation_calls": sum(1 for g in gens if g.get("llm_called") and not g.get("cached")),
            "judge_calls": sum(1 for j in judges if not j.get("cached")),
            "cache_hits": sum(1 for g in gens if g.get("cached"))
            + sum(1 for j in judges if j.get("cached")),
            "prompt_tokens": sum(c.get("prompt_tokens") or 0 for c in fresh),
            "completion_tokens": sum(c.get("completion_tokens") or 0 for c in fresh),
            "mean_generation_latency_ms": _stats(
                g.get("latency_ms") for g in gens if not g.get("cached")
            )["mean"],
        }
    return summary


@dataclass(frozen=True)
class PairedComparison:
    n_pairs: int
    mean_difference: float | None  # other - baseline
    ci_low: float | None
    ci_high: float | None
    wins: int  # other > baseline
    losses: int
    ties: int


def bootstrap_ci(
    differences: Sequence[float],
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    level: float = 0.95,
) -> tuple[float, float] | None:
    """Percentile bootstrap interval for the mean difference (None with < 2 pairs)."""
    if len(differences) < 2:
        return None
    diffs = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(resamples, len(diffs)))
    means = diffs[idx].mean(axis=1)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(low), float(high)


def compare_paired(
    baseline: dict[int, float | None], other: dict[int, float | None]
) -> PairedComparison:
    """Compare per-question values (keyed by question id) present in both runs."""
    pairs = [
        (baseline[q], other[q])
        for q in sorted(baseline.keys() & other.keys())
        if baseline[q] is not None and other[q] is not None
    ]
    diffs = [o - b for b, o in pairs]
    ci = bootstrap_ci(diffs)
    return PairedComparison(
        n_pairs=len(diffs),
        mean_difference=float(np.mean(diffs)) if diffs else None,
        ci_low=ci[0] if ci else None,
        ci_high=ci[1] if ci else None,
        wins=sum(1 for d in diffs if d > TIE_TOLERANCE),
        losses=sum(1 for d in diffs if d < -TIE_TOLERANCE),
        ties=sum(1 for d in diffs if abs(d) <= TIE_TOLERANCE),
    )


def varied_settings(configs: Sequence[dict[str, Any]]) -> dict[str, list[Any]]:
    """Settings whose values differ between runs, with each run's value (in run order)."""
    keys = sorted(set().union(*(c.keys() for c in configs)))
    return {
        key: [c.get(key) for c in configs]
        for key in keys
        if len({json_key(c.get(key)) for c in configs}) > 1
    }


def json_key(value: Any) -> str:
    """Hashable, order-stable form of a JSON value (lists and dicts are not hashable)."""
    return json.dumps(value, sort_keys=True)
