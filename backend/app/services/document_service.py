"""Document ingestion: validate -> extract -> clean -> store -> chunk.

Route handlers call these functions; all ingestion rules live here.
"""

import hashlib
import logging
from pathlib import PureWindowsPath

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from app.core.exceptions import (
    ConflictError,
    InvalidInputError,
    NotFoundError,
    UnsupportedMediaTypeError,
)
from app.ingestion.chunker import ChunkingConfig, chunk_pages
from app.ingestion.pdf_extractor import PdfExtractionError, extract_pages
from app.ingestion.text_cleaner import clean_text
from app.models import (
    Chunk,
    ChunkSet,
    Dataset,
    Document,
    DocumentPage,
    EvidencePassage,
    Question,
)
from app.models.chunk import make_chunk_key
from app.services import index_service
from app.services.index_service import IndexStore
from app.services.storage import DocumentStorage

logger = logging.getLogger(__name__)


def sanitize_filename(name: str | None) -> str:
    """Keep only the final path component and printable characters (display use only)."""
    # PureWindowsPath strips both "/" and "\" directory parts.
    base = PureWindowsPath(name or "").name
    base = "".join(ch for ch in base if ch.isprintable()).strip()
    return base[:255] or "untitled.pdf"


def make_chunking_config(chunk_size: int, chunk_overlap: int) -> ChunkingConfig:
    try:
        return ChunkingConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    except ValueError as exc:
        raise InvalidInputError(str(exc)) from exc


def _build_chunk_set(
    db: Session, document: Document, pages: list[tuple[int, str]], config: ChunkingConfig
) -> ChunkSet:
    drafts = chunk_pages(pages, config)
    chunk_set = ChunkSet(
        document_id=document.id,
        strategy=config.strategy,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        chunk_count=len(drafts),
    )
    chunk_set.chunks = [
        Chunk(
            document_id=document.id,
            chunk_key=make_chunk_key(
                document.id, config.chunk_size, config.chunk_overlap, d.chunk_index
            ),
            chunk_index=d.chunk_index,
            page_number=d.page_number,
            start_char=d.start_char,
            end_char=d.end_char,
            content=d.content,
            metadata_json={"filename": document.filename, "strategy": config.strategy},
        )
        for d in drafts
    ]
    db.add(chunk_set)
    db.flush()
    return chunk_set


def upload_document(
    db: Session,
    storage: DocumentStorage,
    filename: str | None,
    data: bytes,
    config: ChunkingConfig,
) -> Document:
    name = sanitize_filename(filename)
    if not name.lower().endswith(".pdf"):
        raise UnsupportedMediaTypeError("Only .pdf files are accepted")
    if not data:
        raise InvalidInputError("The uploaded file is empty")

    file_hash = hashlib.sha256(data).hexdigest()
    existing_id = db.scalar(select(Document.id).where(Document.file_hash == file_hash))
    if existing_id is not None:
        raise ConflictError(
            f"This PDF was already uploaded as document {existing_id}",
            details={"document_id": existing_id},
        )

    # Extraction runs before anything is written, so a bad PDF leaves no trace.
    try:
        raw_pages = extract_pages(data)
    except PdfExtractionError as exc:
        raise InvalidInputError(str(exc)) from exc

    pages = [(p.page_number, clean_text(p.text)) for p in raw_pages]
    if all(not text for _, text in pages):
        raise InvalidInputError(
            "The PDF contains no extractable text. Scanned PDFs need OCR, which is not supported."
        )

    relative_path, created_file = storage.save(file_hash, data)
    try:
        document = Document(
            filename=name,
            file_path=relative_path,
            file_hash=file_hash,
            file_size_bytes=len(data),
            page_count=len(pages),
            empty_page_count=sum(1 for _, text in pages if not text),
        )
        document.pages = [
            DocumentPage(page_number=n, text=text, char_count=len(text)) for n, text in pages
        ]
        db.add(document)
        db.flush()  # assigns document.id, needed for chunk keys
        _build_chunk_set(db, document, pages, config)
        db.commit()
    except IntegrityError as exc:
        # A concurrent upload of the same file won the race. The stored file belongs to it now.
        db.rollback()
        raise ConflictError("This PDF was already uploaded") from exc
    except Exception:
        db.rollback()
        if created_file:
            storage.delete(relative_path)
        raise

    logger.info(
        "Ingested document id=%s pages=%s empty_pages=%s",
        document.id, document.page_count, document.empty_page_count,
    )
    return get_document(db, document.id)


def list_documents(db: Session) -> list[Document]:
    stmt = (
        select(Document)
        .options(selectinload(Document.chunk_sets))
        .order_by(Document.created_at.desc(), Document.id.desc())
    )
    return list(db.scalars(stmt))


def get_document(db: Session, document_id: int) -> Document:
    stmt = (
        select(Document)
        .options(selectinload(Document.chunk_sets))
        .where(Document.id == document_id)
    )
    document = db.scalar(stmt)
    if document is None:
        raise NotFoundError(f"Document {document_id} not found")
    return document


def get_pages(db: Session, document_id: int) -> list[DocumentPage]:
    get_document(db, document_id)
    stmt = (
        select(DocumentPage)
        .where(DocumentPage.document_id == document_id)
        .order_by(DocumentPage.page_number)
    )
    return list(db.scalars(stmt))


def create_chunk_set(
    db: Session, document_id: int, config: ChunkingConfig
) -> tuple[ChunkSet, bool]:
    """Chunk an existing document with another configuration. Returns (chunk_set, created)."""
    document = get_document(db, document_id)
    for existing in document.chunk_sets:
        if (existing.strategy, existing.chunk_size, existing.chunk_overlap) == (
            config.strategy, config.chunk_size, config.chunk_overlap,
        ):
            return existing, False

    pages = [(p.page_number, p.text) for p in get_pages(db, document_id)]
    try:
        chunk_set = _build_chunk_set(db, document, pages, config)
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("This chunking was created concurrently; reload and retry") from exc
    return chunk_set, True


def find_chunk_set(
    db: Session, document_id: int, chunk_size: int | None, chunk_overlap: int | None
) -> ChunkSet:
    """The chunk set with this size/overlap, or the first one created if neither is given."""
    document = get_document(db, document_id)
    if chunk_size is None and chunk_overlap is None:
        if not document.chunk_sets:
            raise NotFoundError(f"Document {document_id} has no chunk sets")
        return document.chunk_sets[0]
    for chunk_set in document.chunk_sets:
        if chunk_set.chunk_size == chunk_size and chunk_set.chunk_overlap == chunk_overlap:
            return chunk_set
    raise NotFoundError(
        f"Document {document_id} has no chunk set with size {chunk_size} and overlap {chunk_overlap}"
    )


def list_chunks(
    db: Session, chunk_set: ChunkSet, limit: int, offset: int
) -> tuple[int, list[Chunk]]:
    total = db.scalar(select(func.count()).where(Chunk.chunk_set_id == chunk_set.id)) or 0
    stmt = (
        select(Chunk)
        .where(Chunk.chunk_set_id == chunk_set.id)
        .order_by(Chunk.chunk_index)
        .limit(limit)
        .offset(offset)
    )
    return total, list(db.scalars(stmt))


def delete_document(
    db: Session, storage: DocumentStorage, index_store: IndexStore, document_id: int
) -> None:
    document = get_document(db, document_id)
    used_by = db.scalars(
        select(Dataset.id)
        .join(Question, Question.dataset_id == Dataset.id)
        .join(EvidencePassage, EvidencePassage.question_id == Question.id)
        .where(EvidencePassage.document_id == document_id)
        .distinct()
    ).all()
    if used_by:
        # Deleting it would silently change ground truth of those datasets.
        raise ConflictError(
            f"Document {document_id} is evidence in dataset(s) {sorted(used_by)}; "
            "remove those questions or datasets first",
            details={"dataset_ids": sorted(used_by)},
        )
    relative_path = document.file_path
    indexes = index_service.index_stems_for_document(db, document_id)
    db.delete(document)  # cascades to pages, chunk sets, chunks and vector_indexes rows
    db.commit()
    # Delete files only after the commit succeeded, so a failed commit keeps everything.
    storage.delete(relative_path)
    index_service.index_cache.forget({record_id for record_id, _ in indexes})
    for _, file_stem in indexes:
        index_store.delete(file_stem)
    logger.info("Deleted document id=%s and %s index(es)", document_id, len(indexes))
