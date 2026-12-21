"""Experiments and runs: create, sweep (controlled experiments), cancel, resume, compare, export.

Execution itself happens in app/experiments/runner.py; this module only prepares runs
(validated, fully resolved configuration + environment snapshot) and reads results.
"""

import csv
import io
import itertools
import platform
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import ConflictError, InvalidInputError, NotFoundError
from app.embeddings.registry import get_embedding_spec, get_reranker_spec
from app.experiments import analysis
from app.experiments.config import RunConfig, RunConfigIn, resolve, select_questions
from app.generation.prompts import get_prompt
from app.models import Dataset, Experiment, ExperimentRun, RunResult
from app.models.experiment import ACTIVE_STATUSES, CANCELLED, COMPLETED, QUEUED, RESUMABLE_STATUSES
from app.schemas.experiment import SweepFactor
from app.services import dataset_service

MAX_SWEEP_RUNS = 24
MAX_COMPARE_RUNS = 10
PACKAGES = (
    "fastapi", "sqlalchemy", "numpy", "torch", "sentence-transformers", "faiss-cpu",
    "pymupdf", "groq",
)
# Settings that change together count as one factor when checking that a comparison is
# controlled. candidate_k is left out: by default it follows top_k and rerank.
FACTOR_GROUPS = {
    "chunk_size": "chunking", "chunk_overlap": "chunking", "chunking_strategy": "chunking",
    "rerank": "reranking", "reranker_model": "reranking",
    "llm_model": "generator", "reasoning_effort": "generator",
    "judge_model": "judge", "judge_reasoning_effort": "judge",
}
IGNORED_FOR_FACTORS = {"candidate_k"}


# ---- experiments -------------------------------------------------------------------


def create_experiment(db: Session, name: str, description: str, dataset_id: int) -> Experiment:
    dataset_service.get_dataset(db, dataset_id)  # 404 if missing
    experiment = Experiment(name=name.strip(), description=description, dataset_id=dataset_id)
    db.add(experiment)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError(f"An experiment named '{name}' already exists") from exc
    return experiment


def list_experiments(db: Session) -> list[tuple[Experiment, Dataset, int]]:
    counts = (
        select(ExperimentRun.experiment_id, func.count().label("n"))
        .group_by(ExperimentRun.experiment_id)
        .subquery()
    )
    rows = db.execute(
        select(Experiment, Dataset, counts.c.n)
        .join(Dataset, Dataset.id == Experiment.dataset_id)
        .outerjoin(counts, counts.c.experiment_id == Experiment.id)
        .order_by(Experiment.created_at.desc())
    ).all()
    return [(e, d, n or 0) for e, d, n in rows]


def get_experiment(db: Session, experiment_id: int) -> Experiment:
    experiment = db.get(Experiment, experiment_id)
    if experiment is None:
        raise NotFoundError(f"Experiment {experiment_id} not found")
    return experiment


def delete_experiment(db: Session, experiment_id: int) -> None:
    experiment = get_experiment(db, experiment_id)
    if any(r.status in ACTIVE_STATUSES for r in experiment.runs):
        raise ConflictError("The experiment has queued or running runs; cancel them first")
    db.delete(experiment)
    db.commit()


# ---- creating runs -----------------------------------------------------------------


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def _environment(config: RunConfig, dataset: Dataset, n_questions: int, unverified: int) -> dict[str, Any]:
    """Everything outside the config that determines results, recorded for reproducibility."""
    embedding = get_embedding_spec(config.embedding_model)
    env: dict[str, Any] = {
        "dataset": {"id": dataset.id, "name": dataset.name, "version": dataset.version},
        "embedding_model": {"hf_name": embedding.hf_name, "revision": embedding.revision},
        "reranker_model": None,
        "prompts": None,
        "python": platform.python_version(),
        "packages": _package_versions(),
        "estimated_max_llm_calls": 2 * n_questions if config.mode == "full" else 0,
        "warnings": [],
    }
    if config.reranker_model:
        reranker = get_reranker_spec(config.reranker_model)
        env["reranker_model"] = {"hf_name": reranker.hf_name, "revision": reranker.revision}
    if config.mode == "full":
        assert config.prompt_version and config.judge_prompt_version
        rag = get_prompt(config.prompt_version)
        judge = get_prompt(config.judge_prompt_version, name="judge")
        env["prompts"] = {
            "rag_answer": {"version": rag.version, "sha256": rag.sha256},
            "judge": {"version": judge.version, "sha256": judge.sha256},
        }
    if unverified:
        env["warnings"].append(
            f"{unverified} of {n_questions} questions are not verified by a human; "
            "treat the scores as provisional"
        )
    return env


def _new_run(
    db: Session, settings: Settings, experiment: Experiment, body: RunConfigIn, label: str
) -> ExperimentRun:
    dataset = dataset_service.get_dataset(db, experiment.dataset_id)
    config = resolve(body, settings, dataset)
    questions = select_questions(dataset, config)
    unverified = sum(1 for q in questions if not q.verified)
    return ExperimentRun(
        experiment_id=experiment.id,
        label=label.strip(),
        mode=config.mode,
        config=config.model_dump(),
        config_hash=config.hash(),
        environment=_environment(config, dataset, len(questions), unverified),
        status=QUEUED,
        cancel_requested=False,
        total_questions=len(questions),
        completed_questions=0,
    )


def _lock_dataset(db: Session, experiment: Experiment) -> None:
    """Ground truth must not change under stored results: lock the dataset on first use."""
    dataset = dataset_service.get_dataset(db, experiment.dataset_id)
    dataset.locked = True


def create_run(
    db: Session, settings: Settings, experiment_id: int, body: RunConfigIn, label: str = ""
) -> ExperimentRun:
    experiment = get_experiment(db, experiment_id)
    run = _new_run(db, settings, experiment, body, label)
    _lock_dataset(db, experiment)
    db.add(run)
    db.commit()
    return run


def _describe(level: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in level.items())


def create_sweep(
    db: Session,
    settings: Settings,
    experiment_id: int,
    base: RunConfigIn,
    factors: list[SweepFactor],
) -> list[ExperimentRun]:
    """A controlled experiment: one run per combination of factor levels (all or nothing)."""
    experiment = get_experiment(db, experiment_id)
    allowed = set(RunConfigIn.model_fields)
    seen: dict[str, str] = {}
    for factor in factors:
        for level in factor.levels:
            unknown = sorted(set(level) - allowed)
            if unknown:
                raise InvalidInputError(f"Factor '{factor.name}': unknown setting(s) {unknown}")
            for key in level:
                if seen.setdefault(key, factor.name) != factor.name:
                    raise InvalidInputError(
                        f"Setting '{key}' is changed by both '{seen[key]}' and '{factor.name}'"
                    )
    total = 1
    for factor in factors:
        total *= len(factor.levels)
    if total > MAX_SWEEP_RUNS:
        raise InvalidInputError(f"The sweep would create {total} runs (maximum {MAX_SWEEP_RUNS})")

    runs: list[ExperimentRun] = []
    base_values = base.model_dump(exclude_unset=True)
    for combination in itertools.product(*(f.levels for f in factors)):
        overrides: dict[str, Any] = {}
        for level in combination:
            overrides.update(level)
        label = " | ".join(_describe(level) for level in combination)
        try:
            body = RunConfigIn.model_validate({**base_values, **overrides})
        except ValidationError as exc:
            first = exc.errors()[0]
            raise InvalidInputError(
                f"Run '{label}': {'.'.join(map(str, first['loc']))}: {first['msg']}"
            ) from exc
        try:
            runs.append(_new_run(db, settings, experiment, body, label))
        except InvalidInputError as exc:
            raise InvalidInputError(f"Run '{label}': {exc.message}") from exc
    _lock_dataset(db, experiment)
    db.add_all(runs)
    db.commit()
    return runs


# ---- run lifecycle -----------------------------------------------------------------


def get_run(db: Session, run_id: int) -> ExperimentRun:
    run = db.get(ExperimentRun, run_id)
    if run is None:
        raise NotFoundError(f"Run {run_id} not found")
    return run


def cancel_run(db: Session, run_id: int) -> ExperimentRun:
    """A queued run is cancelled at once; a running one stops after its current question."""
    run = get_run(db, run_id)
    if run.status == QUEUED:
        run.status, run.error = CANCELLED, "Cancelled by user"
    elif run.status in ACTIVE_STATUSES:
        run.cancel_requested = True
    else:
        raise ConflictError(f"Run {run_id} is {run.status}; only queued or running runs can be cancelled")
    db.commit()
    return run


def resume_run(db: Session, run_id: int) -> ExperimentRun:
    """Queue a failed/cancelled/interrupted run again; finished questions are not redone.

    The stored configuration is reused unchanged. The environment snapshot is the one
    from creation; if models or packages changed since, start a new run instead.
    """
    run = get_run(db, run_id)
    if run.status not in RESUMABLE_STATUSES:
        raise ConflictError(f"Run {run_id} is {run.status}; only {', '.join(RESUMABLE_STATUSES)} runs can be resumed")
    run.status, run.error, run.cancel_requested, run.finished_at = QUEUED, None, False, None
    db.commit()
    return run


def list_results(db: Session, run_id: int) -> list[RunResult]:
    get_run(db, run_id)
    return list(db.scalars(
        select(RunResult).where(RunResult.run_id == run_id).order_by(RunResult.question_id)
    ))


# ---- comparison --------------------------------------------------------------------


def compare_runs(db: Session, run_ids: list[int]) -> dict[str, Any]:
    """Compare completed runs on the same dataset; the first run is the baseline."""
    if len(run_ids) != len(set(run_ids)):
        raise InvalidInputError("Each run can appear only once")
    if not 2 <= len(run_ids) <= MAX_COMPARE_RUNS:
        raise InvalidInputError(f"Compare between 2 and {MAX_COMPARE_RUNS} runs")
    runs = [get_run(db, i) for i in run_ids]
    if len({r.experiment.dataset_id for r in runs}) > 1:
        raise InvalidInputError("Runs use different datasets (or dataset versions); they cannot be compared")
    unfinished = [r.id for r in runs if r.status != COMPLETED]
    if unfinished:
        raise ConflictError(f"Only completed runs can be compared; not completed: {unfinished}")

    results = {r.id: {res.question_id: res for res in r.results} for r in runs}
    baseline = runs[0]
    varied = analysis.varied_settings([r.config for r in runs])
    factors = {FACTOR_GROUPS.get(k, k) for k in varied if k not in IGNORED_FOR_FACTORS}

    warnings: list[str] = []
    if not varied:
        warnings.append("The configurations are identical: differences show run-to-run variation only")
    elif len(factors) > 1:
        warnings.append(
            f"Runs differ in more than one factor ({', '.join(sorted(factors))}); a difference "
            "cannot be attributed to any single one of them"
        )
    question_sets = {frozenset(res) for res in results.values()}
    if len(question_sets) > 1:
        warnings.append("Runs evaluated different questions; paired statistics use shared questions only")
    unverified = max((r.summary or {}).get("unverified_questions", 0) for r in runs)
    if unverified:
        warnings.append(f"{unverified} questions are not verified by a human; results are provisional")

    metric_names = [
        m for m in analysis.ALL_METRICS if any(m in (r.summary or {}).get("metrics", {}) for r in runs)
    ]

    def values(run: ExperimentRun, metric: str) -> dict[int, float | None]:
        return {q: analysis.metric_value(res, metric) for q, res in results[run.id].items()}

    metrics = []
    for m in metric_names:
        has = [r for r in runs if m in (r.summary or {}).get("metrics", {})]
        stats = [{"run_id": r.id, **r.summary["metrics"][m]} for r in has]
        vs = []
        if baseline in has:  # paired differences need the metric in the baseline too
            for other in (r for r in has if r is not baseline):
                p = analysis.compare_paired(values(baseline, m), values(other, m))
                vs.append({"run_id": other.id, **asdict(p)})
        metrics.append({"metric": m, "runs": stats, "vs_baseline": vs})

    all_questions = sorted({q for res in results.values() for q in res})
    keys = {q: res.question_key for per_run in results.values() for q, res in per_run.items()}
    questions = [
        {
            "question_id": q,
            "question_key": keys[q],
            "values": {
                str(r.id): {m: analysis.metric_value(results[r.id][q], m) for m in metric_names}
                for r in runs if q in results[r.id]
            },
        }
        for q in all_questions
    ]
    return {
        "baseline_run_id": baseline.id,
        "runs": [{"id": r.id, "label": r.label, "mode": r.mode, "config": r.config} for r in runs],
        "varied_settings": varied,
        "warnings": warnings,
        "metrics": metrics,
        "questions": questions,
    }


# ---- CSV export --------------------------------------------------------------------

CSV_COLUMNS = (
    "question_key", "answerable", "verified", *analysis.RETRIEVAL_METRICS, "retrieval_ms",
    "abstained", "abstention_correct", *analysis.ANSWER_METRICS, "answer",
    "retrieved_chunk_ids", "relevant_chunk_ids", "generation_model", "generation_cached",
    "prompt_tokens", "completion_tokens", "judge_error", "error",
)
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _safe_text(value: str | None) -> str:
    """Neutralise spreadsheet formula injection: answers and quotes come from LLMs and
    documents, and a cell starting with '=' would be executed by Excel."""
    if not value:
        return ""
    return "'" + value if value.startswith(_FORMULA_PREFIXES) else value


def results_csv(db: Session, run_id: int) -> str:
    rows = list_results(db, run_id)
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(CSV_COLUMNS)
    for r in rows:
        g, j = r.generation or {}, r.judge or {}
        writer.writerow([
            _safe_text(r.question_key), r.answerable, r.verified,
            *(getattr(r, m) for m in analysis.RETRIEVAL_METRICS), r.retrieval_ms,
            r.abstained, r.abstention_correct, *(getattr(r, m) for m in analysis.ANSWER_METRICS),
            _safe_text(r.answer), " ".join(r.retrieved_chunk_ids), " ".join(r.relevant_chunk_ids),
            g.get("model"), g.get("cached"), g.get("prompt_tokens"), g.get("completion_tokens"),
            _safe_text(j.get("error")), _safe_text(r.error),
        ])
    return out.getvalue()
