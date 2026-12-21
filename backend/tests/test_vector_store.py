"""Unit tests for the FAISS wrapper, using hand-made vectors with known similarities."""

import json
from pathlib import Path

import numpy as np
import pytest

from app.retrieval.vector_store import FaissIndex, IndexMetadata, VectorIndexError, ids_checksum

DIM = 4


def unit(*values: float) -> np.ndarray:
    v = np.array(values, dtype=np.float32)
    return v / np.linalg.norm(v)


def sample_index() -> FaissIndex:
    index = FaissIndex(DIM)
    index.add(
        np.stack([unit(1, 0, 0, 0), unit(0, 1, 0, 0), unit(1, 1, 0, 0), unit(0, 0, 0, 1)]),
        [10, 20, 30, 40],
    )
    return index


def metadata_for(index: FaissIndex, **overrides) -> IndexMetadata:
    values = dict(
        chunk_set_id=1, embedding_model="m", model_revision="r", dimension=DIM,
        num_vectors=index.size, ids_checksum=ids_checksum(index.ids()),
        faiss_version="x", created_at="now",
    )
    values.update(overrides)
    return IndexMetadata(**values)


def load(stem: Path, **overrides) -> FaissIndex:
    args = dict(embedding_model="m", model_revision="r", dimension=DIM,
                expected_ids_checksum=ids_checksum([10, 20, 30, 40]))
    args.update(overrides)
    return FaissIndex.load(stem, **args)


def test_search_returns_ids_ranked_by_cosine_similarity() -> None:
    hits = sample_index().search(unit(1, 0, 0, 0), k=3)
    assert [i for i, _ in hits] == [10, 30, 20]
    assert hits[0][1] == pytest.approx(1.0)
    assert hits[1][1] == pytest.approx(np.sqrt(0.5))
    assert hits[2][1] == pytest.approx(0.0, abs=1e-6)


def test_k_larger_than_index_returns_everything() -> None:
    assert len(sample_index().search(unit(1, 0, 0, 0), k=100)) == 4


def test_empty_index_returns_no_results() -> None:
    assert FaissIndex(DIM).search(unit(1, 0, 0, 0), k=5) == []


def test_invalid_k_is_rejected() -> None:
    with pytest.raises(VectorIndexError):
        sample_index().search(unit(1, 0, 0, 0), k=0)


def test_dimension_mismatch_is_rejected_on_add_and_search() -> None:
    index = FaissIndex(DIM)
    with pytest.raises(VectorIndexError):
        index.add(np.ones((1, DIM + 1), dtype=np.float32), [1])
    with pytest.raises(VectorIndexError):
        sample_index().search(np.ones(DIM + 1, dtype=np.float32), k=1)


def test_duplicate_ids_and_nan_vectors_are_rejected() -> None:
    index = sample_index()
    with pytest.raises(VectorIndexError):
        index.add(unit(1, 1, 1, 1).reshape(1, -1), [10])
    with pytest.raises(VectorIndexError):
        index.add(np.full((1, DIM), np.nan, dtype=np.float32), [99])


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    index = sample_index()
    index.save(tmp_path / "idx", metadata_for(index))
    loaded = load(tmp_path / "idx")
    assert loaded.size == 4
    assert loaded.search(unit(0, 0, 0, 1), k=1)[0][0] == 40


@pytest.mark.parametrize(
    "override",
    [
        {"embedding_model": "other-model"},
        {"model_revision": "other-revision"},
        {"dimension": 8},
        {"expected_ids_checksum": ids_checksum([1, 2, 3])},  # chunks changed since build
    ],
)
def test_load_rejects_incompatible_index(tmp_path: Path, override: dict) -> None:
    index = sample_index()
    index.save(tmp_path / "idx", metadata_for(index))
    with pytest.raises(VectorIndexError):
        load(tmp_path / "idx", **override)


def test_load_rejects_missing_or_corrupted_files(tmp_path: Path) -> None:
    with pytest.raises(VectorIndexError, match="missing"):
        load(tmp_path / "nothing")

    index = sample_index()
    index.save(tmp_path / "idx", metadata_for(index))
    (tmp_path / "idx.faiss").write_bytes(b"not a faiss index")
    with pytest.raises(VectorIndexError):
        load(tmp_path / "idx")


def test_load_detects_metadata_that_does_not_match_the_file(tmp_path: Path) -> None:
    index = sample_index()
    index.save(tmp_path / "idx", metadata_for(index))
    meta = json.loads((tmp_path / "idx.json").read_text())
    meta["num_vectors"] = 5
    (tmp_path / "idx.json").write_text(json.dumps(meta))
    with pytest.raises(VectorIndexError):
        load(tmp_path / "idx")


def test_ids_checksum_ignores_order() -> None:
    assert ids_checksum([3, 1, 2]) == ids_checksum([1, 2, 3])
    assert ids_checksum([1, 2]) != ids_checksum([1, 2, 3])
