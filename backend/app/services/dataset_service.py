"""Evaluation dataset management: CRUD, versions, JSON import/export, ground-truth mapping."""

from collections import defaultdict
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from app.core.exceptions import ConflictError, InvalidInputError, NotFoundError
from app.evaluation.ground_truth import Span, locate_quote, relevant_chunks
from app.ingestion.chunker import ChunkingConfig
from app.models import Chunk, Dataset, Document, DocumentPage, EvidencePassage, Experiment, Question
from app.schemas.dataset import (
    DatasetExport,
    DatasetImport,
    EvidenceExport,
    EvidenceIn,
    QuestionExport,
    QuestionIn,
)
from app.services import document_service


def _load(db: Session, dataset_id: int) -> Dataset:
    stmt = (
        select(Dataset)
        .options(selectinload(Dataset.questions).selectinload(Question.evidence))
        .where(Dataset.id == dataset_id)
    )
    dataset = db.scalar(stmt)
    if dataset is None:
        raise NotFoundError(f"Dataset {dataset_id} not found")
    return dataset


def _require_unlocked(dataset: Dataset) -> None:
    if dataset.locked:
        raise ConflictError(
            f"Dataset {dataset.id} is locked because experiments used it. "
            "Create a new version to make changes.",
            details={"dataset_id": dataset.id},
        )


def _next_version(db: Session, name: str) -> int:
    return (db.scalar(select(func.max(Dataset.version)).where(Dataset.name == name)) or 0) + 1


def _build_evidence(db: Session, items: list[EvidenceIn]) -> list[EvidencePassage]:
    """Resolve documents and find each quote's exact span in the stored page text."""
    passages: list[EvidencePassage] = []
    for i, item in enumerate(items, start=1):
        if item.document_id is not None:
            document_id = item.document_id
            if db.get(Document, document_id) is None:
                raise InvalidInputError(f"Evidence {i}: document {document_id} not found")
        else:
            document_id = db.scalar(
                select(Document.id).where(Document.file_hash == item.document_sha256)
            )
            if document_id is None:
                raise InvalidInputError(
                    f"Evidence {i}: no uploaded document has SHA-256 {item.document_sha256}. "
                    "Upload that PDF first."
                )
        page_text = db.scalar(
            select(DocumentPage.text).where(
                DocumentPage.document_id == document_id,
                DocumentPage.page_number == item.page_number,
            )
        )
        if page_text is None:
            raise InvalidInputError(
                f"Evidence {i}: document {document_id} has no page {item.page_number}"
            )
        try:
            start, end = locate_quote(page_text, item.quote)
        except ValueError as exc:
            raise InvalidInputError(f"Evidence {i} (page {item.page_number}): {exc}") from exc
        passages.append(
            EvidencePassage(
                document_id=document_id,
                page_number=item.page_number,
                quote=page_text[start:end],  # store the canonical text from the page
                start_char=start,
                end_char=end,
            )
        )
    return passages


def _apply(db: Session, question: Question, data: QuestionIn) -> None:
    question.question_key = data.question_key
    question.question = data.question.strip()
    question.reference_answer = data.reference_answer.strip()
    question.answerable = data.answerable
    question.category = data.category.strip()
    question.verified = data.verified
    question.notes = data.notes
    question.evidence = _build_evidence(db, data.evidence)


def _commit_or_conflict(db: Session, message: str) -> None:
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError(message) from exc


# ---- datasets ---------------------------------------------------------------------


def create_dataset(db: Session, name: str, description: str) -> Dataset:
    name = name.strip()
    if db.scalar(select(Dataset.id).where(Dataset.name == name)) is not None:
        raise ConflictError(
            f"A dataset named '{name}' exists. Create a new version of it instead."
        )
    dataset = Dataset(name=name, version=1, description=description, locked=False)
    db.add(dataset)
    _commit_or_conflict(db, f"A dataset named '{name}' exists")
    return _load(db, dataset.id)


def list_datasets(db: Session) -> list[tuple[Dataset, int, int]]:
    """(dataset, question_count, verified_count), newest first."""
    counts = (
        select(
            Question.dataset_id,
            func.count().label("total"),
            func.count().filter(Question.verified).label("verified"),
        )
        .group_by(Question.dataset_id)
        .subquery()
    )
    rows = db.execute(
        select(Dataset, counts.c.total, counts.c.verified)
        .outerjoin(counts, counts.c.dataset_id == Dataset.id)
        .order_by(Dataset.name, Dataset.version.desc())
    ).all()
    return [(d, total or 0, verified or 0) for d, total, verified in rows]


def get_dataset(db: Session, dataset_id: int) -> Dataset:
    return _load(db, dataset_id)


def delete_dataset(db: Session, dataset_id: int) -> None:
    """Delete a dataset version unless an experiment still refers to it.

    The lock protects stored scores from label changes. Once every experiment that used
    the version is deleted, no scores refer to it any more, so it may go (otherwise it,
    and the PDFs it cites as evidence, could never be removed).
    """
    dataset = _load(db, dataset_id)
    experiment_ids = sorted(db.scalars(select(Experiment.id).where(Experiment.dataset_id == dataset_id)))
    if experiment_ids:
        raise ConflictError(
            f"Dataset {dataset_id} is used by experiment(s) {experiment_ids}; delete them first",
            details={"experiment_ids": experiment_ids},
        )
    db.delete(dataset)
    db.commit()


def new_version(db: Session, dataset_id: int) -> Dataset:
    """Copy a dataset (any version, locked or not) into an editable new version."""
    source = _load(db, dataset_id)
    copy = Dataset(
        name=source.name,
        version=_next_version(db, source.name),
        description=source.description,
        locked=False,
    )
    copy.questions = [
        Question(
            question_key=q.question_key, question=q.question,
            reference_answer=q.reference_answer, answerable=q.answerable,
            category=q.category, verified=q.verified, notes=q.notes,
            evidence=[
                EvidencePassage(document_id=e.document_id, page_number=e.page_number,
                                quote=e.quote, start_char=e.start_char, end_char=e.end_char)
                for e in q.evidence
            ],
        )
        for q in source.questions
    ]
    db.add(copy)
    _commit_or_conflict(db, "A new version was created concurrently; reload and retry")
    return _load(db, copy.id)


def lock_dataset(db: Session, dataset_id: int) -> None:
    """Called by the experiment runner (Phase 6) before using a dataset."""
    dataset = _load(db, dataset_id)
    if not dataset.locked:
        dataset.locked = True
        db.commit()


# ---- questions --------------------------------------------------------------------


def add_question(db: Session, dataset_id: int, data: QuestionIn) -> Question:
    dataset = _load(db, dataset_id)
    _require_unlocked(dataset)
    question = Question(dataset_id=dataset.id)
    _apply(db, question, data)
    db.add(question)
    _commit_or_conflict(db, f"Question key '{data.question_key}' already exists in this dataset")
    return question


def _get_question(db: Session, question_id: int) -> Question:
    question = db.scalar(
        select(Question).options(selectinload(Question.evidence)).where(Question.id == question_id)
    )
    if question is None:
        raise NotFoundError(f"Question {question_id} not found")
    return question


def update_question(db: Session, question_id: int, data: QuestionIn) -> Question:
    question = _get_question(db, question_id)
    _require_unlocked(_load(db, question.dataset_id))
    _apply(db, question, data)
    _commit_or_conflict(db, f"Question key '{data.question_key}' already exists in this dataset")
    return question


def delete_question(db: Session, question_id: int) -> None:
    question = _get_question(db, question_id)
    _require_unlocked(_load(db, question.dataset_id))
    db.delete(question)
    db.commit()


# ---- import / export --------------------------------------------------------------


def import_dataset(db: Session, data: DatasetImport) -> Dataset:
    """Create a dataset from exported JSON. An existing name gets a new version.

    All-or-nothing: if any evidence passage cannot be resolved, nothing is saved.
    """
    name = data.name.strip()
    dataset = Dataset(
        name=name, version=_next_version(db, name), description=data.description, locked=False
    )
    for q in data.questions:
        question = Question()
        try:
            _apply(db, question, q)
        except InvalidInputError as exc:
            raise InvalidInputError(f"Question '{q.question_key}': {exc.message}") from exc
        dataset.questions.append(question)
    db.add(dataset)
    _commit_or_conflict(db, "A dataset version was created concurrently; retry the import")
    return _load(db, dataset.id)


def export_dataset(db: Session, dataset_id: int) -> DatasetExport:
    """Portable JSON: documents are referenced by SHA-256, not by local database ids."""
    dataset = _load(db, dataset_id)
    doc_ids = {e.document_id for q in dataset.questions for e in q.evidence}
    docs = {
        d.id: d for d in db.scalars(select(Document).where(Document.id.in_(doc_ids)))
    } if doc_ids else {}
    return DatasetExport(
        name=dataset.name,
        version=dataset.version,
        description=dataset.description,
        exported_at=datetime.now(UTC),
        questions=[
            QuestionExport(
                question_key=q.question_key, question=q.question,
                reference_answer=q.reference_answer, answerable=q.answerable,
                category=q.category, verified=q.verified, notes=q.notes,
                evidence=[
                    EvidenceExport(
                        document_sha256=docs[e.document_id].file_hash,
                        filename=docs[e.document_id].filename,
                        page_number=e.page_number,
                        quote=e.quote,
                    )
                    for e in q.evidence
                ],
            )
            for q in dataset.questions
        ],
    )


# ---- ground truth -> relevant chunks ----------------------------------------------


def relevant_chunks_by_question(
    db: Session, dataset: Dataset, config: ChunkingConfig
) -> dict[int, list[set[str]]]:
    """question.id -> relevant chunk keys per evidence passage, for this chunking.

    Creates missing chunk sets for the referenced documents (cheap, no embeddings).
    """
    doc_ids = sorted({e.document_id for q in dataset.questions for e in q.evidence})
    spans_by_doc: dict[int, list[tuple[str, Span]]] = defaultdict(list)
    for doc_id in doc_ids:
        chunk_set, _ = document_service.create_chunk_set(db, doc_id, config)
        rows = db.execute(
            select(Chunk.chunk_key, Chunk.page_number, Chunk.start_char, Chunk.end_char)
            .where(Chunk.chunk_set_id == chunk_set.id)
        ).all()
        spans_by_doc[doc_id] = [(r.chunk_key, Span(r.page_number, r.start_char, r.end_char)) for r in rows]

    return {
        q.id: [
            relevant_chunks(Span(e.page_number, e.start_char, e.end_char), spans_by_doc[e.document_id])
            for e in q.evidence
        ]
        for q in dataset.questions
    }
