"""Tests with the REAL models (marker: models). First run downloads them (~315 MB).

Skip with:  pytest -m "not models"
"""

import numpy as np
import pytest

from app.embeddings.registry import EMBEDDING_MODELS, UnknownModelError
from app.embeddings.service import EmbeddingProvider
from app.retrieval.reranker import RerankerProvider

pytestmark = pytest.mark.models

PASSAGES = [
    "FAISS is a library for efficient similarity search over dense vectors.",
    "The Eiffel Tower is located in Paris and was completed in 1889.",
    "Photosynthesis converts light energy into chemical energy in plants.",
]
QUERY = "Which library performs vector similarity search?"


@pytest.fixture(scope="module")
def provider() -> EmbeddingProvider:
    return EmbeddingProvider(device="cpu", batch_size=16)


@pytest.mark.parametrize("key", list(EMBEDDING_MODELS))
def test_output_shape_dtype_and_normalisation(provider: EmbeddingProvider, key: str) -> None:
    embedder = provider.get(key)
    docs = embedder.embed_documents(PASSAGES)
    query = embedder.embed_query(QUERY)

    assert docs.shape == (3, 384) and docs.dtype == np.float32
    assert query.shape == (384,) and query.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-5)
    assert np.linalg.norm(query) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("key", list(EMBEDDING_MODELS))
def test_relevant_passage_is_most_similar(provider: EmbeddingProvider, key: str) -> None:
    embedder = provider.get(key)
    scores = embedder.embed_documents(PASSAGES) @ embedder.embed_query(QUERY)
    assert int(np.argmax(scores)) == 0


@pytest.mark.parametrize("key", list(EMBEDDING_MODELS))
def test_embeddings_are_deterministic_and_batch_independent(
    provider: EmbeddingProvider, key: str
) -> None:
    embedder = provider.get(key)
    batch = embedder.embed_documents(PASSAGES)
    single = embedder.embed_documents(PASSAGES[:1])
    np.testing.assert_allclose(batch[0], single[0], atol=1e-5)


def test_bge_applies_query_prefix_but_minilm_does_not(provider: EmbeddingProvider) -> None:
    text = PASSAGES[0]
    bge = provider.get("bge-small-en-v1.5")
    minilm = provider.get("all-MiniLM-L6-v2")
    assert not np.allclose(bge.embed_query(text), bge.embed_documents([text])[0], atol=1e-4)
    np.testing.assert_allclose(
        minilm.embed_query(text), minilm.embed_documents([text])[0], atol=1e-5
    )


def test_models_are_loaded_once(provider: EmbeddingProvider) -> None:
    assert provider.get("all-MiniLM-L6-v2") is provider.get("all-MiniLM-L6-v2")


def test_unknown_model_and_empty_inputs(provider: EmbeddingProvider) -> None:
    with pytest.raises(UnknownModelError):
        provider.get("not-a-model")
    embedder = provider.get("all-MiniLM-L6-v2")
    assert embedder.embed_documents([]).shape == (0, 384)
    with pytest.raises(ValueError):
        embedder.embed_query("   ")


def test_cross_encoder_scores_relevant_passage_highest() -> None:
    reranker = RerankerProvider(device="cpu", batch_size=16).get("ms-marco-MiniLM-L6-v2")
    scores = reranker.score(QUERY, PASSAGES)
    assert len(scores) == 3
    assert int(np.argmax(scores)) == 0
    assert reranker.score(QUERY, []) == []
