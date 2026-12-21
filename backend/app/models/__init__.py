"""Import every model here so Base.metadata (and Alembic autogenerate) sees all tables."""

from app.models.base import Base
from app.models.chunk import Chunk, ChunkSet
from app.models.dataset import Dataset, EvidencePassage, Question
from app.models.document import Document, DocumentPage
from app.models.experiment import Experiment, ExperimentRun, RunResult
from app.models.llm_cache import LLMCacheEntry
from app.models.vector_index import VectorIndex

__all__ = [
    "Base",
    "Chunk",
    "ChunkSet",
    "Dataset",
    "Document",
    "DocumentPage",
    "EvidencePassage",
    "Experiment",
    "ExperimentRun",
    "LLMCacheEntry",
    "Question",
    "RunResult",
    "VectorIndex",
]
