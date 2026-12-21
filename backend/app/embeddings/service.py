"""Embedding service: turns text into L2-normalised float32 vectors.

Vectors are normalised so that inner product == cosine similarity, which is what the
FAISS index uses. Models are loaded once per process and reused (loading takes seconds).
"""

import logging
import os
import threading
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol

import numpy as np

from app.core.config import get_settings
from app.embeddings.registry import EmbeddingModelSpec, get_embedding_spec

logger = logging.getLogger(__name__)

# Windows without Developer Mode cannot create symlinks in the HF cache; it falls back to
# copying files, which works fine. Silence the repeated warning about it.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class ModelLoadError(RuntimeError):
    """A model could not be loaded (not downloaded and offline, corrupted cache, ...)."""


class Embedder(Protocol):
    spec: EmbeddingModelSpec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """(n, dimension) float32, rows L2-normalised."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """(dimension,) float32, L2-normalised."""
        ...


class SentenceTransformerEmbedder:
    def __init__(self, spec: EmbeddingModelSpec, device: str = "cpu", batch_size: int = 32):
        # Imported here: torch takes seconds to import, and only code that really embeds
        # (not the API at startup, not tests using fakes) should pay for it.
        from sentence_transformers import SentenceTransformer

        self.spec = spec
        self._batch_size = batch_size
        self._lock = threading.Lock()  # one encode at a time per model
        try:
            self._model = SentenceTransformer(spec.hf_name, revision=spec.revision, device=device)
        except Exception as exc:
            raise ModelLoadError(f"Could not load embedding model '{spec.key}'") from exc

        actual = self._model.get_embedding_dimension()
        if actual != spec.dimension:
            raise ModelLoadError(
                f"Model '{spec.key}' produces {actual}-d vectors, registry says {spec.dimension}"
            )
        logger.info("Loaded embedding model %s (revision %s)", spec.hf_name, spec.revision[:8])

    def _encode(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            vectors = self._model.encode(
                texts,
                batch_size=self._batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return np.ascontiguousarray(vectors, dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.spec.dimension), dtype=np.float32)
        return self._encode(list(texts))

    def embed_query(self, text: str) -> np.ndarray:
        if not text.strip():
            raise ValueError("Query must not be empty")
        return self._encode([self.spec.query_prefix + text])[0]


class EmbeddingProvider:
    """Hands out one embedder per model key, loading each model on first use."""

    def __init__(self, device: str, batch_size: int) -> None:
        self._device = device
        self._batch_size = batch_size
        self._embedders: dict[str, Embedder] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Embedder:
        spec = get_embedding_spec(key)  # raises UnknownModelError for bad keys
        with self._lock:
            if key not in self._embedders:
                self._embedders[key] = SentenceTransformerEmbedder(
                    spec, self._device, self._batch_size
                )
            return self._embedders[key]


@lru_cache
def get_embedding_provider() -> EmbeddingProvider:
    """FastAPI dependency; tests override it with a fake provider."""
    settings = get_settings()
    return EmbeddingProvider(settings.model_device, settings.embedding_batch_size)
