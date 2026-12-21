"""Cross-encoder reranking.

A bi-encoder (the embedding model) embeds query and chunk separately, which is fast but
coarse. A cross-encoder reads query and chunk together and scores their relevance
directly: more accurate, but one model call per pair, so it is only applied to a small
candidate set that FAISS already retrieved.
"""

import logging
import threading
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol

from app.core.config import get_settings
from app.embeddings.registry import RerankerModelSpec, get_reranker_spec
from app.embeddings.service import ModelLoadError

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    spec: RerankerModelSpec

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """One relevance score per text; higher means more relevant. Scale is model-specific."""
        ...


class CrossEncoderReranker:
    def __init__(self, spec: RerankerModelSpec, device: str = "cpu", batch_size: int = 32):
        from sentence_transformers import CrossEncoder

        self.spec = spec
        self._batch_size = batch_size
        self._lock = threading.Lock()
        try:
            self._model = CrossEncoder(
                spec.hf_name, revision=spec.revision, device=device, max_length=spec.max_length
            )
        except Exception as exc:
            raise ModelLoadError(f"Could not load reranker model '{spec.key}'") from exc
        logger.info("Loaded reranker %s (revision %s)", spec.hf_name, spec.revision[:8])

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        with self._lock:
            scores = self._model.predict(
                [(query, t) for t in texts], batch_size=self._batch_size, show_progress_bar=False
            )
        return [float(s) for s in scores]


class RerankerProvider:
    def __init__(self, device: str, batch_size: int) -> None:
        self._device = device
        self._batch_size = batch_size
        self._rerankers: dict[str, Reranker] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Reranker:
        spec = get_reranker_spec(key)
        with self._lock:
            if key not in self._rerankers:
                self._rerankers[key] = CrossEncoderReranker(spec, self._device, self._batch_size)
            return self._rerankers[key]


@lru_cache
def get_reranker_provider() -> RerankerProvider:
    settings = get_settings()
    return RerankerProvider(settings.model_device, settings.embedding_batch_size)
