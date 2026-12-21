"""Retrieval engine: query -> top-K chunks, with optional cross-encoder reranking.

Flow:
  1. prepare_collection(): make sure every document in the collection has a chunk set for
     the requested chunking and a FAISS index for the requested embedding model.
  2. retrieve(): embed the query, search every document's index, merge the hits by score
     (exact, because every index is a flat exact index), and optionally rerank.

Both steps are separate so an experiment can prepare once and then retrieve per question.
"""

import time
from dataclasses import dataclass, field, replace

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.exceptions import InvalidInputError
from app.embeddings.registry import get_embedding_spec
from app.embeddings.service import EmbeddingProvider
from app.ingestion.chunker import ChunkingConfig
from app.models import Chunk, Document
from app.retrieval.reranker import Reranker, RerankerProvider
from app.retrieval.vector_store import FaissIndex
from app.services import document_service
from app.services.index_service import IndexStore, ensure_index

MAX_TOP_K = 50
MAX_CANDIDATE_K = 200
DEFAULT_MIN_CANDIDATES = 20


@dataclass(frozen=True)
class CollectionShard:
    document_id: int
    chunk_set_id: int
    index: FaissIndex


@dataclass(frozen=True)
class PreparedCollection:
    embedding_model: str
    chunking: ChunkingConfig
    shards: list[CollectionShard]
    indexes_built: int  # how many indexes had to be (re)built during preparation


@dataclass(frozen=True)
class RetrievedChunk:
    rank: int  # 1-based position in this list
    chunk_db_id: int
    chunk_id: str  # stable key, e.g. "document_1_s400_o80_chunk_7"
    document_id: int
    filename: str
    page_number: int
    chunk_index: int
    start_char: int
    end_char: int
    content: str
    similarity: float  # cosine similarity from FAISS
    rerank_score: float | None = None  # cross-encoder score (model-specific scale)


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    embedding_model: str
    reranker_model: str | None
    top_k: int
    candidate_k: int
    results: list[RetrievedChunk]  # final ranking (after reranking, if enabled)
    pre_rerank: list[RetrievedChunk] | None  # FAISS top-K before reranking, for comparison
    embed_ms: float
    search_ms: float
    rerank_ms: float | None
    total_ms: float
    # Every FAISS candidate in search order, with its reranker score when reranking ran:
    # shows what reranking chose from (the pipeline trace uses it).
    candidates: list[RetrievedChunk] = field(default_factory=list)


def prepare_collection(
    db: Session,
    store: IndexStore,
    provider: EmbeddingProvider,
    document_ids: list[int],
    chunking: ChunkingConfig,
    embedding_model: str,
) -> PreparedCollection:
    get_embedding_spec(embedding_model)  # fail fast on an unknown model key
    unique_ids = list(dict.fromkeys(document_ids))
    if not unique_ids:
        raise InvalidInputError("At least one document is required")

    shards: list[CollectionShard] = []
    built = 0
    for document_id in unique_ids:
        chunk_set, _ = document_service.create_chunk_set(db, document_id, chunking)
        index, _, built_now = ensure_index(db, store, provider, chunk_set, embedding_model)
        built += built_now
        shards.append(CollectionShard(document_id, chunk_set.id, index))
    return PreparedCollection(embedding_model, chunking, shards, built)


def resolve_candidate_k(top_k: int, candidate_k: int | None, rerank: bool) -> int:
    """How many FAISS candidates to fetch: top_k without reranking, else candidate_k or a default."""
    if not 1 <= top_k <= MAX_TOP_K:
        raise InvalidInputError(f"top_k must be between 1 and {MAX_TOP_K}")
    if not rerank:
        return top_k
    candidate_k = candidate_k or max(top_k * 4, DEFAULT_MIN_CANDIDATES)
    if not top_k <= candidate_k <= MAX_CANDIDATE_K:
        raise InvalidInputError(f"candidate_k must be between top_k and {MAX_CANDIDATE_K}")
    return candidate_k


def _load_chunks(db: Session, chunk_db_ids: list[int]) -> dict[int, tuple[Chunk, str]]:
    rows = db.execute(
        select(Chunk, Document.filename)
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.id.in_(chunk_db_ids))
    ).all()
    return {chunk.id: (chunk, filename) for chunk, filename in rows}


def retrieve(
    db: Session,
    provider: EmbeddingProvider,
    reranker_provider: RerankerProvider,
    collection: PreparedCollection,
    query: str,
    top_k: int,
    rerank: bool = False,
    reranker_model: str | None = None,
    candidate_k: int | None = None,
) -> RetrievalResult:
    query = query.strip()
    if not query:
        raise InvalidInputError("Query must not be empty")
    candidate_k = resolve_candidate_k(top_k, candidate_k, rerank)
    reranker: Reranker | None = None
    if rerank:
        if not reranker_model:
            raise InvalidInputError("reranker_model is required when rerank is enabled")
        reranker = reranker_provider.get(reranker_model)
    started = time.perf_counter()

    query_vector = provider.get(collection.embedding_model).embed_query(query)
    embed_ms = (time.perf_counter() - started) * 1000

    t = time.perf_counter()
    hits: list[tuple[int, float]] = []
    for shard in collection.shards:
        hits.extend(shard.index.search(query_vector, candidate_k))
    # Highest similarity first; ties broken by chunk id so results are deterministic.
    hits.sort(key=lambda h: (-h[1], h[0]))
    hits = hits[:candidate_k]
    search_ms = (time.perf_counter() - t) * 1000

    rows = _load_chunks(db, [chunk_id for chunk_id, _ in hits])
    candidates = [
        _to_result(rank, rows[chunk_id], similarity)
        for rank, (chunk_id, similarity) in enumerate(hits, start=1)
        if chunk_id in rows  # a chunk deleted after indexing is skipped, never invented
    ]

    rerank_ms: float | None = None
    pre_rerank: list[RetrievedChunk] | None = None
    if reranker is not None:
        t = time.perf_counter()
        scores = reranker.score(query, [c.content for c in candidates])
        rerank_ms = (time.perf_counter() - t) * 1000
        order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i].rank))
        scored = [replace(c, rerank_score=scores[i]) for i, c in enumerate(candidates)]
        results = [
            _replace_rank(candidates[i], new_rank, scores[i])
            for new_rank, i in enumerate(order[:top_k], start=1)
        ]
        pre_rerank = candidates[:top_k]
    else:
        results = candidates[:top_k]
        scored = candidates

    return RetrievalResult(
        query=query,
        embedding_model=collection.embedding_model,
        reranker_model=reranker.spec.key if reranker else None,
        top_k=top_k,
        candidate_k=candidate_k,
        results=results,
        pre_rerank=pre_rerank,
        embed_ms=embed_ms,
        search_ms=search_ms,
        rerank_ms=rerank_ms,
        total_ms=(time.perf_counter() - started) * 1000,
        candidates=scored,
    )


def _to_result(rank: int, row: tuple[Chunk, str], similarity: float) -> RetrievedChunk:
    chunk, filename = row
    return RetrievedChunk(
        rank=rank,
        chunk_db_id=chunk.id,
        chunk_id=chunk.chunk_key,
        document_id=chunk.document_id,
        filename=filename,
        page_number=chunk.page_number,
        chunk_index=chunk.chunk_index,
        start_char=chunk.start_char,
        end_char=chunk.end_char,
        content=chunk.content,
        similarity=similarity,
    )


def _replace_rank(chunk: RetrievedChunk, rank: int, rerank_score: float) -> RetrievedChunk:
    return replace(chunk, rank=rank, rerank_score=rerank_score)
