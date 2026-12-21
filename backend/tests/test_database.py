import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import Chunk, ChunkSet, Document, DocumentPage


def make_document(file_hash: str = "a" * 64) -> Document:
    return Document(
        filename="paper.pdf",
        file_path=f"{file_hash}.pdf",
        file_hash=file_hash,
        file_size_bytes=1234,
        page_count=1,
        empty_page_count=0,
    )


def test_insert_and_read_document(db_session: Session) -> None:
    db_session.add(make_document())
    db_session.commit()

    saved = db_session.scalars(select(Document)).one()
    assert saved.id is not None
    assert saved.created_at is not None  # filled by the server default now()


def test_duplicate_file_hash_is_rejected(db_session: Session) -> None:
    db_session.add(make_document())
    db_session.commit()

    db_session.add(make_document())
    with pytest.raises(IntegrityError):
        db_session.commit()


def test_rollback_isolation(db_session: Session) -> None:
    """Rows from the earlier tests must not be visible: each test's transaction was rolled back."""
    assert db_session.scalars(select(Document)).all() == []


def test_overlap_must_be_smaller_than_size(db_session: Session) -> None:
    doc = make_document()
    db_session.add(doc)
    db_session.flush()
    db_session.add(ChunkSet(document_id=doc.id, strategy="s", chunk_size=100,
                            chunk_overlap=100, chunk_count=0))
    with pytest.raises(IntegrityError):
        db_session.flush()


def test_deleting_document_cascades_to_pages_and_chunks(db_session: Session) -> None:
    doc = make_document()
    doc.pages = [DocumentPage(page_number=1, text="Hello world", char_count=11)]
    db_session.add(doc)
    db_session.flush()
    chunk_set = ChunkSet(document_id=doc.id, strategy="s", chunk_size=100,
                         chunk_overlap=0, chunk_count=1)
    chunk_set.chunks = [Chunk(document_id=doc.id, chunk_key="k0", chunk_index=0, page_number=1,
                              start_char=0, end_char=11, content="Hello world")]
    db_session.add(chunk_set)
    db_session.commit()

    db_session.delete(doc)
    db_session.commit()

    for model in (DocumentPage, ChunkSet, Chunk):
        assert db_session.scalar(select(func.count()).select_from(model)) == 0
