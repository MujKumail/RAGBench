"""Experiment management: experiments, runs (background), sweeps, comparison, CSV export."""

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.experiments.executor import RunExecutor, get_run_executor
from app.models import Experiment
from app.schemas.experiment import (
    ComparisonOut,
    ExperimentCreate,
    ExperimentOut,
    ExperimentSummaryOut,
    RunCreate,
    RunOut,
    RunResultOut,
    SweepCreate,
)
from app.services import dataset_service, experiment_service

router = APIRouter(tags=["experiments"])


def _summary(db: Session, e: Experiment, run_count: int) -> dict:
    d = dataset_service.get_dataset(db, e.dataset_id)
    return dict(
        id=e.id, name=e.name, description=e.description, dataset_id=d.id,
        dataset_name=d.name, dataset_version=d.version, run_count=run_count,
        created_at=e.created_at,
    )


def _experiment_out(db: Session, e: Experiment) -> ExperimentOut:
    db.refresh(e)
    return ExperimentOut(
        **_summary(db, e, len(e.runs)),
        runs=[RunOut.model_validate(r) for r in e.runs],
    )


@router.post("/experiments", response_model=ExperimentOut, status_code=status.HTTP_201_CREATED)
def create_experiment(body: ExperimentCreate, db: Session = Depends(get_db)) -> ExperimentOut:
    e = experiment_service.create_experiment(db, body.name, body.description, body.dataset_id)
    return _experiment_out(db, e)


@router.get("/experiments", response_model=list[ExperimentSummaryOut])
def list_experiments(db: Session = Depends(get_db)) -> list[ExperimentSummaryOut]:
    return [
        ExperimentSummaryOut(
            id=e.id, name=e.name, description=e.description, dataset_id=d.id,
            dataset_name=d.name, dataset_version=d.version, run_count=n, created_at=e.created_at,
        )
        for e, d, n in experiment_service.list_experiments(db)
    ]


@router.get("/experiments/{experiment_id}", response_model=ExperimentOut)
def get_experiment(experiment_id: int, db: Session = Depends(get_db)) -> ExperimentOut:
    return _experiment_out(db, experiment_service.get_experiment(db, experiment_id))


@router.delete("/experiments/{experiment_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_experiment(experiment_id: int, db: Session = Depends(get_db)) -> Response:
    experiment_service.delete_experiment(db, experiment_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/experiments/{experiment_id}/runs",
    response_model=RunOut,
    status_code=status.HTTP_202_ACCEPTED,
)
def create_run(
    experiment_id: int,
    body: RunCreate,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    executor: RunExecutor = Depends(get_run_executor),
) -> RunOut:
    """Queue one run. Returns immediately (202); poll GET /runs/{id} for progress."""
    run = experiment_service.create_run(db, settings, experiment_id, body.config, body.label)
    executor.submit(run.id)
    db.refresh(run)
    return RunOut.model_validate(run)


@router.post(
    "/experiments/{experiment_id}/sweep",
    response_model=list[RunOut],
    status_code=status.HTTP_202_ACCEPTED,
)
def create_sweep(
    experiment_id: int,
    body: SweepCreate,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    executor: RunExecutor = Depends(get_run_executor),
) -> list[RunOut]:
    """Controlled experiment: one run per combination of factor levels, all queued."""
    runs = experiment_service.create_sweep(db, settings, experiment_id, body.base, body.factors)
    for run in runs:
        executor.submit(run.id)
    for run in runs:
        db.refresh(run)
    return [RunOut.model_validate(r) for r in runs]


# Declared before /runs/{run_id} so "compare" is not taken for a run id.
@router.get("/runs/compare", response_model=ComparisonOut)
def compare_runs(
    run_ids: list[int] = Query(..., description="Repeat the parameter; the first run is the baseline"),
    db: Session = Depends(get_db),
) -> ComparisonOut:
    return ComparisonOut(**experiment_service.compare_runs(db, run_ids))


@router.get("/runs/{run_id}", response_model=RunOut)
def get_run(run_id: int, db: Session = Depends(get_db)) -> RunOut:
    return RunOut.model_validate(experiment_service.get_run(db, run_id))


@router.get("/runs/{run_id}/results", response_model=list[RunResultOut])
def list_results(run_id: int, db: Session = Depends(get_db)) -> list[RunResultOut]:
    return [RunResultOut.model_validate(r) for r in experiment_service.list_results(db, run_id)]


@router.get("/runs/{run_id}/results.csv", response_class=Response)
def export_results(run_id: int, db: Session = Depends(get_db)) -> Response:
    text = experiment_service.results_csv(db, run_id)
    # UTF-8 with BOM so Excel on Windows detects the encoding.
    return Response(
        content=text.encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="run_{run_id}_results.csv"'},
    )


@router.post("/runs/{run_id}/cancel", response_model=RunOut)
def cancel_run(run_id: int, db: Session = Depends(get_db)) -> RunOut:
    return RunOut.model_validate(experiment_service.cancel_run(db, run_id))


@router.post("/runs/{run_id}/resume", response_model=RunOut, status_code=status.HTTP_202_ACCEPTED)
def resume_run(
    run_id: int,
    db: Session = Depends(get_db),
    executor: RunExecutor = Depends(get_run_executor),
) -> RunOut:
    run = experiment_service.resume_run(db, run_id)
    executor.submit(run.id)
    db.refresh(run)
    return RunOut.model_validate(run)
