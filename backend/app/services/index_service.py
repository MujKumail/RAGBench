"""Build, persist, reload and cache FAISS indexes.

ensure_index() is the single entry point: it returns a ready index for a (chunk set,
embedding model) pair, building it only when no valid saved index exists. Embeddings are
therefore computed once per chunk set and model, not on every experiment run.
"""

import logging
import threading
import time
from collections import OrderedDict
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.embeddings.registry import get_embedding_spec
from app.embeddings.service import EmbeddingProvider
from app.models import Chunk, ChunkSet, VectorIndex
from app.retrieval.vector_store import FaissIndex, IndexMetadata, VectorIndexError, ids_checksum

logger = logging.getLogger(__name__)


class IndexStore:
    """Where index files live. Every path is checked to stay inside the root folder."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def stem_path(self, file_stem: str) -> Path:
        path = (self.root / file_stem).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Index path escapes the vector store folder")
        return path

    def delete(self, file_stem: str) -> None:
        stem = self.stem_path(file_stem)
        for suffix in (".faiss", ".json"):
            try:
                stem.with_suffix(suffix).unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not delete index file %s%s", file_stem, suffix, exc_info=True)


@lru_cache
def get_index_store() -> IndexStore:
    return IndexStore(get_settings().vector_store_dir)


class _IndexCache:
    """Small LRU of loaded indexes, so searches do not re-read files from disk.

    Keyed by (vector_indexes.id, built_at): a rebuild changes built_at, so stale entries
    are never returned.
    """

    def __init__(self, max_items: int = 32) -> None:
        self._items: OrderedDict[tuple[int, datetime], FaissIndex] = OrderedDict()
        self._max = max_items
        self._lock = threading.Lock()

    def get(self, key: tuple[int, datetime]) -> FaissIndex | None:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
            return None

    def put(self, key: tuple[int, datetime], index: FaissIndex) -> None:
        with self._lock:
            self._items[key] = index
            self._items.move_to_end(key)
            while len(self._items) > self._max:
                self._items.popitem(last=False)

    def forget(self, record_ids: set[int]) -> None:
        with self._lock:
            for key in [k for k in self._items if k[0] in record_ids]:
                del self._items[key]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


index_cache = _IndexCache()


def _find_record(db: Session, chunk_set_id: int, model_key: str) -> VectorIndex | None:
    return db.scalar(
        select(VectorIndex).where(
            VectorIndex.chunk_set_id == chunk_set_id, VectorIndex.embedding_model == model_key
        )
    )


def ensure_index(
    db: Session,
    store: IndexStore,
    provider: EmbeddingProvider,
    chunk_set: ChunkSet,
    model_key: str,
) -> tuple[FaissIndex, VectorIndex, bool]:
    """Return (index, record, built_now). Raises UnknownModelError / ModelLoadError."""
    spec = get_embedding_spec(model_key)
    rows = db.execute(
        select(Chunk.id, Chunk.content)
        .where(Chunk.chunk_set_id == chunk_set.id)
        .order_by(Chunk.chunk_index)
    ).all()
    chunk_ids = np.array([r.id for r in rows], dtype=np.int64)
    checksum = ids_checksum(chunk_ids)

    record = _find_record(db, chunk_set.id, model_key)
    if record is not None and record.model_revision == spec.revision:
        cached = index_cache.get((record.id, record.built_at))
        if cached is not None:
            return cached, record, False
        try:
            index = FaissIndex.load(
                store.stem_path(record.file_stem),
                embedding_model=model_key,
                model_revision=spec.revision,
                dimension=spec.dimension,
                expected_ids_checksum=checksum,
            )
            index_cache.put((record.id, record.built_at), index)
            return index, record, False
        except VectorIndexError as exc:
            logger.warning(
                "Index for chunk_set=%s model=%s is invalid (%s); rebuilding",
                chunk_set.id, model_key, exc,
            )

    # ---- build -----------------------------------------------------------------
    started = time.perf_counter()
    vectors = provider.get(model_key).embed_documents([r.content for r in rows])
    index = FaissIndex(spec.dimension)
    index.add(vectors, chunk_ids)
    build_seconds = time.perf_counter() - started

    file_stem = f"{model_key}/chunkset_{chunk_set.id}"
    built_at = datetime.now(UTC)
    index.save(
        store.stem_path(file_stem),
        IndexMetadata(
            chunk_set_id=chunk_set.id,
            embedding_model=model_key,
            model_revision=spec.revision,
            dimension=spec.dimension,
            num_vectors=index.size,
            ids_checksum=checksum,
            faiss_version=faiss.__version__,
            created_at=built_at.isoformat(),
        ),
    )

    if record is None:
        record = VectorIndex(chunk_set_id=chunk_set.id, embedding_model=model_key)
        db.add(record)
    record.model_revision = spec.revision
    record.dimension = spec.dimension
    record.num_vectors = index.size
    record.file_stem = file_stem
    record.build_seconds = build_seconds
    record.built_at = built_at
    try:
        db.commit()
    except IntegrityError:
        # Another request built the same index concurrently; its files equal ours.
        db.rollback()
        record = _find_record(db, chunk_set.id, model_key)
        assert record is not None
        return index, record, False

    index_cache.put((record.id, record.built_at), index)
    logger.info(
        "Built index chunk_set=%s model=%s vectors=%s in %.1fs",
        chunk_set.id, model_key, index.size, build_seconds,
    )
    return index, record, True


def index_stems_for_document(db: Session, document_id: int) -> list[tuple[int, str]]:
    """(record id, file stem) of every index built from a document's chunk sets."""
    rows = db.execute(
        select(VectorIndex.id, VectorIndex.file_stem)
        .join(ChunkSet, ChunkSet.id == VectorIndex.chunk_set_id)
        .where(ChunkSet.document_id == document_id)
    ).all()
    return [(r.id, r.file_stem) for r in rows]


def list_indexes(db: Session, document_id: int | None = None) -> list[tuple[VectorIndex, ChunkSet]]:
    stmt = select(VectorIndex, ChunkSet).join(ChunkSet, ChunkSet.id == VectorIndex.chunk_set_id)
    if document_id is not None:
        stmt = stmt.where(ChunkSet.document_id == document_id)
    return [(vi, cs) for vi, cs in db.execute(stmt.order_by(VectorIndex.id)).all()]
