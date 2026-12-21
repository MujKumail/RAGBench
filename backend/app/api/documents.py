"""Document endpoints. Handlers only translate HTTP <-> service calls.

Handlers are plain `def` (not `async def`): PDF parsing and database calls are blocking,
so FastAPI runs them in its thread pool instead of stalling the event loop.
"""

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.core.exceptions import PayloadTooLargeError, UnsupportedMediaTypeError
from app.schemas.document import (
    ChunkListOut,
    ChunkOut,
    ChunkSetCreate,
    ChunkSetOut,
    DocumentOut,
    PageOut,
)
from app.services import document_service
from app.services.index_service import IndexStore, get_index_store
from app.services.storage import DocumentStorage, get_storage

router = APIRouter(prefix="/documents", tags=["documents"])

PDF_CONTENT_TYPES = {"application/pdf", "application/x-pdf"}


def _read_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Read at most max_bytes; reading one extra byte tells us the file is too large."""
    data = upload.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise PayloadTooLargeError(f"File exceeds the {max_bytes // (1024 * 1024)} MB limit")
    return data


@router.post("/upload", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
def upload_document(
    file: UploadFile = File(..., description="PDF file"),
    chunk_size: int | None = Query(None, description="Defaults to DEFAULT_CHUNK_SIZE"),
    chunk_overlap: int | None = Query(None, description="Defaults to DEFAULT_CHUNK_OVERLAP"),
    db: Session = Depends(get_db),
    storage: DocumentStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> DocumentOut:
    if file.content_type not in PDF_CONTENT_TYPES:
        raise UnsupportedMediaTypeError("Only PDF uploads (application/pdf) are accepted")
    config = document_service.make_chunking_config(
        chunk_size if chunk_size is not None else settings.default_chunk_size,
        chunk_overlap if chunk_overlap is not None else settings.default_chunk_overlap,
    )
    data = _read_limited(file, settings.max_upload_bytes)
    document = document_service.upload_document(db, storage, file.filename, data, config)
    return DocumentOut.model_validate(document)


@router.get("", response_model=list[DocumentOut])
def list_documents(db: Session = Depends(get_db)) -> list[DocumentOut]:
    return [DocumentOut.model_validate(d) for d in document_service.list_documents(db)]


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: int, db: Session = Depends(get_db)) -> DocumentOut:
    return DocumentOut.model_validate(document_service.get_document(db, document_id))


@router.get("/{document_id}/pages", response_model=list[PageOut])
def get_pages(document_id: int, db: Session = Depends(get_db)) -> list[PageOut]:
    """Cleaned page text: used for document preview and for labelling evidence passages."""
    return [PageOut.model_validate(p) for p in document_service.get_pages(db, document_id)]


@router.get("/{document_id}/chunks", response_model=ChunkListOut)
def get_chunks(
    document_id: int,
    chunk_size: int | None = Query(None, description="Pick a chunk set; default: the first one"),
    chunk_overlap: int | None = Query(None),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> ChunkListOut:
    chunk_set = document_service.find_chunk_set(db, document_id, chunk_size, chunk_overlap)
    total, chunks = document_service.list_chunks(db, chunk_set, limit, offset)
    return ChunkListOut(
        chunk_set=ChunkSetOut.model_validate(chunk_set),
        total=total,
        limit=limit,
        offset=offset,
        items=[ChunkOut.from_model(c) for c in chunks],
    )


@router.post("/{document_id}/chunk-sets", response_model=ChunkSetOut)
def create_chunk_set(
    document_id: int,
    body: ChunkSetCreate,
    response: Response,
    db: Session = Depends(get_db),
) -> ChunkSetOut:
    """Chunk an already-uploaded document with another size/overlap (idempotent)."""
    config = document_service.make_chunking_config(body.chunk_size, body.chunk_overlap)
    chunk_set, created = document_service.create_chunk_set(db, document_id, config)
    response.status_code = status.HTTP_201_CREATED if created else status.HTTP_200_OK
    return ChunkSetOut.model_validate(chunk_set)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: int,
    db: Session = Depends(get_db),
    storage: DocumentStorage = Depends(get_storage),
    index_store: IndexStore = Depends(get_index_store),
) -> Response:
    """Delete the document, its chunks, its FAISS indexes and the stored PDF."""
    document_service.delete_document(db, storage, index_store, document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
