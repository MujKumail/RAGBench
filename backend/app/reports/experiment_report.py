"""Write a Markdown report for one experiment, straight from the stored results.

Every number comes from the database (run summaries and the same paired comparison the API
serves), so a report can always be regenerated and checked; nothing is typed in by hand.

    python -m app.reports.experiment_report 3                  # print to the console
    python -m app.reports.experiment_report 3 --baseline 27 --out ../experiments/reports/exp3.md
"""

import argparse
import sys
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.experiments import analysis
from app.models.dataset import Dataset
from app.models.experiment import COMPLETED, Experiment, ExperimentRun
from app.services import experiment_service

METRIC_LABELS = {
    "precision_at_k": "Precision@K",
    "recall_at_k": "Recall@K",
    "evidence_recall_at_k": "Evidence recall@K",
    "reciprocal_rank": "MRR",
    "faithfulness": "Faithfulness",
    "answer_relevance": "Answer relevance",
    "context_relevance": "Context relevance",
    "answer_correctness": "Answer correctness",
    "abstention_accuracy": "Abstention accuracy",
}


def describe_config(config: dict[str, Any]) -> str:
    parts = [
        config["embedding_model"],
        f"chunks {config['chunk_size']}/{config['chunk_overlap']}",
        f"top {config['top_k']}",
        f"rerank {config['reranker_model']}" if config.get("rerank") else "no rerank",
    ]
    if config.get("mode") == "full":
        parts.append(f"LLM {config['llm_model']}, judge {config['judge_model']}")
    return ", ".join(parts)


def _round(value: float, digits: int = 3) -> str:
    """Round halves away from zero, like the dashboard (JavaScript toFixed): 0.0625 -> 0.063.
    Python's own formatting rounds halves to even (0.062), which would disagree with the UI."""
    return str(Decimal(repr(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def _num(value: float | None, digits: int = 3) -> str:
    return "–" if value is None else _round(value, digits)


def _signed(value: float | None) -> str:
    if value is None:
        return "–"
    return f"{'+' if value > 0 else '−' if value < 0 else '±'}{_round(abs(value))}"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_report(
    experiment: Experiment, dataset: Dataset, runs: list[ExperimentRun], comparisons: dict[int, dict[str, Any]],
    baseline: ExperimentRun, generated_at: datetime,
) -> str:
    """Pure function (no database access), so it can be tested with plain objects."""
    lines: list[str] = [
        f"# Experiment report: {experiment.name}",
        "",
        f"Generated {generated_at:%Y-%m-%d %H:%M} UTC from the RAGBench database "
        "(`python -m app.reports.experiment_report`). Do not edit the numbers by hand; regenerate.",
        "",
    ]
    if experiment.description:
        lines += [f"**Purpose:** {experiment.description}", ""]
    verified = sum(1 for q in dataset.questions if q.verified)
    lines += [
        f"**Dataset:** {dataset.name} v{dataset.version}: {len(dataset.questions)} questions, "
        f"{verified} marked verified.",
        "",
    ]
    if dataset.description:
        lines += [f"> Dataset provenance: {dataset.description}", ""]

    # Collect every warning once (confounding, unverified questions, ...).
    warnings = sorted({w for c in comparisons.values() for w in c["warnings"]})
    if warnings:
        lines += ["## Warnings", ""] + [f"- {w}" for w in warnings] + [""]

    lines += [
        "## Runs",
        "",
        "| Run | Label | Configuration | Questions | Errors | Finished |",
        "|---|---|---|---:|---:|---|",
    ]
    for r in runs:
        s = r.summary or {}
        marker = " (baseline)" if r.id == baseline.id else ""
        finished = f"{r.finished_at:%Y-%m-%d %H:%M}" if r.finished_at else "–"
        lines.append(
            f"| #{r.id}{marker} | {_cell(r.label)} | {_cell(describe_config(r.config))} | "
            f"{s.get('questions', r.total_questions)} | {s.get('errors', 0)} | {finished} |"
        )
    lines.append("")

    metrics = [m for m in analysis.ALL_METRICS if any(m in (r.summary or {}).get("metrics", {}) for r in runs)]
    lines += [
        "## Mean scores",
        "",
        "Mean over the questions each metric applies to (n in brackets). Retrieval metrics "
        "need ground-truth evidence, so unanswerable questions are not counted in them.",
        "",
        "| Run | " + " | ".join(METRIC_LABELS.get(m, m) for m in metrics) + " |",
        "|---|" + "---:|" * len(metrics),
    ]
    for r in runs:
        stats = (r.summary or {}).get("metrics", {})
        cells = [
            f"{_num(stats[m]['mean'])} ({stats[m]['n']})" if stats.get(m) else "–" for m in metrics
        ]
        lines.append(f"| #{r.id} | " + " | ".join(cells) + " |")
    lines.append("")

    if comparisons:
        lines += [
            f"## Paired differences against #{baseline.id}",
            "",
            "Per-question difference (run minus baseline), averaged; 95% bootstrap interval "
            "(2,000 resamples, seed 0). **Bold**: the interval excludes zero. Better / worse / "
            "tied counts questions. With many metrics and runs, some intervals exclude zero by "
            "chance alone, so treat single results as leads, not proof.",
            "",
            "| Metric | Run | Baseline | Run mean | Difference | 95% interval | Better / worse / tied |",
            "|---|---|---:|---:|---:|---|---:|",
        ]
        for m in metrics:
            for run_id, comparison in comparisons.items():
                entry = next((x for x in comparison["metrics"] if x["metric"] == m), None)
                if not entry or not entry["vs_baseline"]:
                    continue
                p = entry["vs_baseline"][0]
                means = {s["run_id"]: s["mean"] for s in entry["runs"]}
                excludes_zero = p["ci_low"] is not None and (p["ci_low"] > 0 or p["ci_high"] < 0)
                diff = _signed(p["mean_difference"])
                lines.append(
                    f"| {METRIC_LABELS.get(m, m)} | #{run_id} | {_num(means.get(baseline.id))} | "
                    f"{_num(means.get(run_id))} | {f'**{diff}**' if excludes_zero else diff} | "
                    f"{_signed(p['ci_low'])} to {_signed(p['ci_high'])} | "
                    f"{p['wins']} / {p['losses']} / {p['ties']} |"
                )
        lines.append("")

    llm_runs = [r for r in runs if (r.summary or {}).get("llm")]
    if llm_runs:
        lines += [
            "## LLM usage",
            "",
            "Tokens count fresh requests only; cached responses cost nothing.",
            "",
            "| Run | Generation calls | Judge calls | Cache hits | Prompt tokens | Completion tokens |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for r in llm_runs:
            u = r.summary["llm"]
            lines.append(
                f"| #{r.id} | {u.get('generation_calls', 0)} | {u.get('judge_calls', 0)} | "
                f"{u.get('cache_hits', 0)} | {u.get('prompt_tokens', 0):,} | {u.get('completion_tokens', 0):,} |"
            )
        lines.append("")

    env = baseline.environment or {}
    lines += ["## Environment (baseline run)", ""]
    for key in ("embedding_model", "reranker_model"):
        spec = env.get(key)
        if spec:
            lines.append(f"- {key.replace('_', ' ').capitalize()}: {spec.get('hf_name', spec)} @ {str(spec.get('revision', ''))[:12]}")
    if env.get("python"):
        lines.append(f"- Python {env['python']}")
    packages = env.get("packages") or {}
    if packages:
        lines.append("- Packages: " + ", ".join(f"{k} {v}" for k, v in sorted(packages.items()) if v))
    lines += [f"- Config hash: `{baseline.config_hash}`", ""]
    return "\n".join(lines)


def build_report(db: Session, experiment_id: int, baseline_id: int | None = None) -> str:
    experiment = experiment_service.get_experiment(db, experiment_id)
    runs = sorted((r for r in experiment.runs if r.status == COMPLETED), key=lambda r: r.id)
    if not runs:
        raise SystemExit(f"Experiment {experiment_id} has no completed runs")
    baseline = next((r for r in runs if r.id == baseline_id), None) if baseline_id else runs[0]
    if baseline is None:
        raise SystemExit(f"Run {baseline_id} is not a completed run of experiment {experiment_id}")
    # One comparison per run against the baseline (the API limits a single comparison to
    # 10 runs; pairwise also keeps each confounding warning specific to its pair).
    comparisons = {
        r.id: experiment_service.compare_runs(db, [baseline.id, r.id]) for r in runs if r is not baseline
    }
    dataset = db.get(Dataset, experiment.dataset_id)
    assert dataset is not None  # the foreign key guarantees it
    return render_report(experiment, dataset, runs, comparisons, baseline, datetime.now(UTC))


def main(argv: list[str] | None = None) -> None:
    from app.core.database import SessionLocal

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment_id", type=int)
    parser.add_argument("--baseline", type=int, help="run id to compare against (default: first run)")
    parser.add_argument("--out", type=Path, help="write to this file instead of the console")
    args = parser.parse_args(argv)

    with SessionLocal() as db:
        report = build_report(db, args.experiment_id, args.baseline)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + "\n", encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(report)


if __name__ == "__main__":
    main()
