"""Evaluation dataset endpoints."""

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.generation.llm_client import LLMClient, get_llm_client
from app.ingestion.chunker import MAX_CHUNK_SIZE, MIN_CHUNK_SIZE
from app.models import Dataset
from app.schemas.dataset import (
    DatasetCreate,
    DatasetExport,
    DatasetImport,
    DatasetOut,
    DatasetSummaryOut,
    DraftRejected,
    DraftRequest,
    DraftResponse,
    QuestionIn,
    QuestionOut,
    RelevantChunksOut,
)
from app.services import dataset_service, document_service, draft_service

router = APIRouter(tags=["datasets"])


def _dataset_out(dataset: Dataset) -> DatasetOut:
    questions = [QuestionOut.model_validate(q) for q in dataset.questions]
    return DatasetOut(
        id=dataset.id, name=dataset.name, version=dataset.version,
        description=dataset.description, locked=dataset.locked, created_at=dataset.created_at,
        question_count=len(questions), verified_count=sum(q.verified for q in questions),
        questions=questions,
    )


@router.post("/datasets", response_model=DatasetOut, status_code=status.HTTP_201_CREATED)
def create_dataset(body: DatasetCreate, db: Session = Depends(get_db)) -> DatasetOut:
    return _dataset_out(dataset_service.create_dataset(db, body.name, body.description))


@router.get("/datasets", response_model=list[DatasetSummaryOut])
def list_datasets(db: Session = Depends(get_db)) -> list[DatasetSummaryOut]:
    return [
        DatasetSummaryOut(
            id=d.id, name=d.name, version=d.version, description=d.description,
            locked=d.locked, created_at=d.created_at, question_count=total, verified_count=verified,
        )
        for d, total, verified in dataset_service.list_datasets(db)
    ]


@router.get("/datasets/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: int, db: Session = Depends(get_db)) -> DatasetOut:
    return _dataset_out(dataset_service.get_dataset(db, dataset_id))


@router.delete("/datasets/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dataset(dataset_id: int, db: Session = Depends(get_db)) -> Response:
    dataset_service.delete_dataset(db, dataset_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/datasets/{dataset_id}/versions", response_model=DatasetOut, status_code=status.HTTP_201_CREATED
)
def create_version(dataset_id: int, db: Session = Depends(get_db)) -> DatasetOut:
    """Copy this dataset into a new, editable version (use when it is locked)."""
    return _dataset_out(dataset_service.new_version(db, dataset_id))


@router.post(
    "/datasets/{dataset_id}/questions", response_model=QuestionOut, status_code=status.HTTP_201_CREATED
)
def add_question(dataset_id: int, body: QuestionIn, db: Session = Depends(get_db)) -> QuestionOut:
    """Add a question. Each evidence quote must appear exactly once on its page."""
    return QuestionOut.model_validate(dataset_service.add_question(db, dataset_id, body))


@router.put("/questions/{question_id}", response_model=QuestionOut)
def update_question(question_id: int, body: QuestionIn, db: Session = Depends(get_db)) -> QuestionOut:
    """Replace a question (including its evidence). Use verified=true after checking the PDF."""
    return QuestionOut.model_validate(dataset_service.update_question(db, question_id, body))


@router.delete("/questions/{question_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_question(question_id: int, db: Session = Depends(get_db)) -> Response:
    dataset_service.delete_question(db, question_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/datasets/import", response_model=DatasetOut, status_code=status.HTTP_201_CREATED)
def import_dataset(body: DatasetImport, db: Session = Depends(get_db)) -> DatasetOut:
    """Import exported JSON. Documents are matched by SHA-256, so upload the PDFs first."""
    return _dataset_out(dataset_service.import_dataset(db, body))


@router.get("/datasets/{dataset_id}/export", response_model=DatasetExport)
def export_dataset(dataset_id: int, db: Session = Depends(get_db)) -> DatasetExport:
    return dataset_service.export_dataset(db, dataset_id)


@router.get("/datasets/{dataset_id}/relevant-chunks", response_model=list[RelevantChunksOut])
def relevant_chunks(
    dataset_id: int,
    chunk_size: int = Query(400, ge=MIN_CHUNK_SIZE, le=MAX_CHUNK_SIZE),
    chunk_overlap: int = Query(80, ge=0),
    db: Session = Depends(get_db),
) -> list[RelevantChunksOut]:
    """Which chunks count as relevant for each question under this chunking (inspect labels)."""
    config = document_service.make_chunking_config(chunk_size, chunk_overlap)
    dataset = dataset_service.get_dataset(db, dataset_id)
    mapping = dataset_service.relevant_chunks_by_question(db, dataset, config)
    return [
        RelevantChunksOut(
            question_key=q.question_key,
            answerable=q.answerable,
            relevant_chunk_ids=sorted(set().union(*mapping[q.id])) if mapping[q.id] else [],
            relevant_chunk_ids_by_passage=[sorted(s) for s in mapping[q.id]],
        )
        for q in dataset.questions
    ]


@router.post("/datasets/{dataset_id}/draft-questions", response_model=DraftResponse)
def draft_questions(
    dataset_id: int,
    body: DraftRequest,
    db: Session = Depends(get_db),
    llm: LLMClient = Depends(get_llm_client),
    settings: Settings = Depends(get_settings),
) -> DraftResponse:
    """Let the LLM draft up to 5 questions from one page. Each quote is checked against the
    page text; the questions are saved unverified for a person to check. One LLM request."""
    outcome = draft_service.draft_questions(
        db, llm, settings,
        dataset_id=dataset_id, document_id=body.document_id,
        page_number=body.page_number, count=body.count,
    )
    return DraftResponse(
        added=[QuestionOut.model_validate(q) for q in outcome.added],
        rejected=[DraftRejected(**r) for r in outcome.rejected],
        model=outcome.model,
        cached=outcome.cached,
        page_truncated=outcome.page_truncated,
    )
