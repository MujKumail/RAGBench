"""FAISS vector index with validated, atomic persistence.

Index type: IndexIDMap2(IndexFlatIP).
* FlatIP = exact (brute-force) inner-product search. With normalised vectors this is exact
  cosine similarity. Exact search is fast enough for thousands of chunks and keeps
  experiments free of approximate-search noise.
* IDMap2 stores our own int64 IDs, so each FAISS hit is directly a PostgreSQL chunks.id.

Each index is saved as two files: <stem>.faiss (the vectors) and <stem>.json (metadata).
The metadata is checked on every load, so an index built with a different model, model
revision or set of chunks is never silently used.
"""

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np

INDEX_FORMAT_VERSION = 1
METRIC = "cosine (inner product of L2-normalised vectors)"


class VectorIndexError(Exception):
    """An index is invalid, incompatible or cannot be loaded."""


def ids_checksum(ids: np.ndarray | list[int]) -> str:
    """Order-independent fingerprint of a set of chunk IDs."""
    arr = np.sort(np.asarray(ids, dtype=np.int64)).astype("<i8")
    return hashlib.sha256(arr.tobytes()).hexdigest()


@dataclass(frozen=True)
class IndexMetadata:
    chunk_set_id: int
    embedding_model: str
    model_revision: str
    dimension: int
    num_vectors: int
    ids_checksum: str
    faiss_version: str
    created_at: str
    metric: str = METRIC
    format_version: int = INDEX_FORMAT_VERSION


def _atomic_write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class FaissIndex:
    def __init__(self, dimension: int, _index: faiss.Index | None = None) -> None:
        if dimension <= 0:
            raise VectorIndexError("dimension must be positive")
        self.dimension = dimension
        self._index = _index if _index is not None else faiss.IndexIDMap2(faiss.IndexFlatIP(dimension))

    @property
    def size(self) -> int:
        return int(self._index.ntotal)

    def ids(self) -> np.ndarray:
        return faiss.vector_to_array(self._index.id_map).astype(np.int64)

    def add(self, vectors: np.ndarray, ids: np.ndarray | list[int]) -> None:
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        ids = np.asarray(ids, dtype=np.int64)
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise VectorIndexError(
                f"Expected vectors of shape (n, {self.dimension}), got {vectors.shape}"
            )
        if len(ids) != len(vectors):
            raise VectorIndexError("Number of ids and vectors differ")
        if len(np.unique(ids)) != len(ids) or np.isin(ids, self.ids()).any():
            raise VectorIndexError("Vector ids must be unique")
        if not np.isfinite(vectors).all():
            raise VectorIndexError("Vectors contain NaN or infinite values")
        if len(ids):
            self._index.add_with_ids(vectors, ids)

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Top-k (id, score) pairs, best first. An empty index returns []."""
        if k < 1:
            raise VectorIndexError("k must be at least 1")
        query = np.ascontiguousarray(query, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.dimension:
            raise VectorIndexError(
                f"Query has dimension {query.shape[1]}, index has {self.dimension}"
            )
        if self.size == 0:
            return []
        scores, ids = self._index.search(query, min(k, self.size))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    # ---- persistence -------------------------------------------------------------

    def save(self, stem: Path, metadata: IndexMetadata) -> None:
        """Write <stem>.faiss then <stem>.json, each atomically.

        The metadata is written last and records a checksum of the stored ids, so if the
        process dies between the two writes the mismatch is detected on load.
        """
        if metadata.num_vectors != self.size or metadata.dimension != self.dimension:
            raise VectorIndexError("Metadata does not describe this index")
        stem.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(stem.with_suffix(".faiss"), faiss.serialize_index(self._index).tobytes())
        _atomic_write(stem.with_suffix(".json"), json.dumps(asdict(metadata), indent=2).encode())

    @classmethod
    def load(
        cls,
        stem: Path,
        *,
        embedding_model: str,
        model_revision: str,
        dimension: int,
        expected_ids_checksum: str,
    ) -> "FaissIndex":
        """Load and validate. Raises VectorIndexError if anything does not match."""
        index_path, meta_path = stem.with_suffix(".faiss"), stem.with_suffix(".json")
        if not index_path.exists() or not meta_path.exists():
            raise VectorIndexError("Index files are missing")
        try:
            meta = IndexMetadata(**json.loads(meta_path.read_text(encoding="utf-8")))
        except (ValueError, TypeError) as exc:
            raise VectorIndexError("Index metadata is unreadable") from exc

        expected = {
            "format_version": INDEX_FORMAT_VERSION,
            "embedding_model": embedding_model,
            "model_revision": model_revision,
            "dimension": dimension,
            "ids_checksum": expected_ids_checksum,
        }
        for field, value in expected.items():
            if getattr(meta, field) != value:
                raise VectorIndexError(
                    f"Index metadata mismatch on {field}: {getattr(meta, field)!r} != {value!r}"
                )

        try:
            raw = faiss.deserialize_index(np.fromfile(index_path, dtype=np.uint8))
        except Exception as exc:
            raise VectorIndexError("Index file is corrupted") from exc
        if raw.d != dimension:
            raise VectorIndexError(f"Index file has dimension {raw.d}, expected {dimension}")
        if not isinstance(raw, faiss.IndexIDMap2):
            raise VectorIndexError("Unexpected FAISS index type")

        index = cls(dimension, raw)
        if index.size != meta.num_vectors or ids_checksum(index.ids()) != meta.ids_checksum:
            raise VectorIndexError("Index file does not match its metadata")
        return index
