"""Guidance for the dashboard: where the user stands, and a one-step sample project."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.schemas.workflow import SampleOut, WorkflowStatusOut
from app.services import sample_service, workflow_service
from app.services.storage import DocumentStorage, get_storage

router = APIRouter(tags=["workflow"])


def get_sample_fetcher() -> sample_service.Fetcher:
    """The sample PDF downloader; tests replace it so they never touch the network."""
    return sample_service.download


@router.get("/workflow", response_model=WorkflowStatusOut)
def workflow_status(
    db: Session = Depends(get_db), settings: Settings = Depends(get_settings)
) -> WorkflowStatusOut:
    """Counts behind the step guide: documents, questions, experiments, runs."""
    return WorkflowStatusOut.model_validate(workflow_service.get_status(db, settings))


@router.post("/sample", response_model=SampleOut)
def load_sample(
    db: Session = Depends(get_db),
    storage: DocumentStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
    fetch: sample_service.Fetcher = Depends(get_sample_fetcher),
) -> SampleOut:
    """Load the sample paper (from arXiv, checked by SHA-256) and its verified question set.

    Safe to call again: existing copies are reused.
    """
    result = sample_service.load_sample(db, storage, settings, fetch)
    return SampleOut(title=sample_service.SAMPLE.title, **result.__dict__)
