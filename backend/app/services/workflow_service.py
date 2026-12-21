"""Where the user stands in the evaluation workflow, in one cheap query set.

The dashboard's step guide (add a document, write questions, set up a test, run it, read the
result) is derived from these counts, so every page can show the next step without loading
every experiment.
"""

from dataclasses import dataclass, field

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models import Dataset, Document, Experiment, ExperimentRun, Question
from app.models.experiment import ACTIVE_STATUSES, COMPLETED
from app.services import sample_service


@dataclass(frozen=True)
class WorkflowStatus:
    """datasets, questions and verified_questions cover the newest version of each set."""

    documents: int
    pages: int
    datasets: int
    questions: int
    verified_questions: int
    experiments: int
    runs: int
    active_runs: int
    completed_runs: int
    latest_experiment_id: int | None
    # The most recent experiment with at least two completed runs, and those runs (oldest
    # first, so the first is the natural baseline). Empty when nothing can be compared yet.
    compare_experiment_id: int | None
    compare_run_ids: list[int] = field(default_factory=list)
    llm_configured: bool = False
    sample_loaded: bool = False


def get_status(db: Session, settings: Settings) -> WorkflowStatus:
    documents, pages = db.execute(
        select(func.count(Document.id), func.coalesce(func.sum(Document.page_count), 0))
    ).one()
    # Only the newest version of each question set counts: older versions are history
    # (kept so old scores stay meaningful), not work still to do.
    newest = (
        select(Dataset.name, func.max(Dataset.version).label("version"))
        .group_by(Dataset.name)
        .subquery()
    )
    current_ids = select(Dataset.id).join(
        newest, (Dataset.name == newest.c.name) & (Dataset.version == newest.c.version)
    )
    datasets = db.scalar(select(func.count()).select_from(newest)) or 0
    questions, verified = db.execute(
        select(
            func.count(Question.id),
            func.count(Question.id).filter(Question.verified.is_(True)),
        ).where(Question.dataset_id.in_(current_ids))
    ).one()
    experiments = db.scalar(select(func.count(Experiment.id))) or 0
    runs, active, completed = db.execute(
        select(
            func.count(ExperimentRun.id),
            func.count(ExperimentRun.id).filter(ExperimentRun.status.in_(ACTIVE_STATUSES)),
            func.count(ExperimentRun.id).filter(ExperimentRun.status == COMPLETED),
        )
    ).one()
    latest_experiment_id = db.scalar(select(Experiment.id).order_by(Experiment.id.desc()).limit(1))

    compare_experiment_id = db.scalar(
        select(ExperimentRun.experiment_id)
        .where(ExperimentRun.status == COMPLETED)
        .group_by(ExperimentRun.experiment_id)
        .having(func.count(ExperimentRun.id) >= 2)
        .order_by(func.max(ExperimentRun.finished_at).desc())
        .limit(1)
    )
    compare_run_ids: list[int] = []
    if compare_experiment_id is not None:
        compare_run_ids = list(
            db.scalars(
                select(ExperimentRun.id)
                .where(
                    ExperimentRun.experiment_id == compare_experiment_id,
                    ExperimentRun.status == COMPLETED,
                )
                .order_by(ExperimentRun.id)
            )
        )

    return WorkflowStatus(
        documents=documents,
        pages=int(pages),
        datasets=datasets,
        questions=questions,
        verified_questions=verified,
        experiments=experiments,
        runs=runs,
        active_runs=active,
        completed_runs=completed,
        latest_experiment_id=latest_experiment_id,
        compare_experiment_id=compare_experiment_id,
        compare_run_ids=compare_run_ids,
        # Only whether a key is set: the key itself never leaves the backend.
        llm_configured=bool(settings.groq_api_key.get_secret_value() and settings.groq_model),
        sample_loaded=sample_service.is_sample_loaded(db),
    )
