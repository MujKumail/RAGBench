"""Model registry, vector index and semantic search endpoints."""

from dataclasses import asdict

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.embeddings.registry import EMBEDDING_MODELS, RERANKER_MODELS
from app.embeddings.service import EmbeddingProvider, get_embedding_provider
from app.models import ChunkSet, VectorIndex
from app.retrieval.reranker import RerankerProvider, get_reranker_provider
from app.schemas.retrieval import (
    EmbeddingModelOut,
    IndexCreate,
    IndexOut,
    ModelsOut,
    RerankerModelOut,
    RetrievedChunkOut,
    SearchRequest,
    SearchResponse,
)
from app.services import document_service, index_service, retrieval_service
from app.services.index_service import IndexStore, get_index_store

router = APIRouter(tags=["retrieval"])


def _index_out(record: VectorIndex, chunk_set: ChunkSet, built_now: bool = False) -> IndexOut:
    return IndexOut(
        id=record.id,
        document_id=chunk_set.document_id,
        chunk_set_id=chunk_set.id,
        chunk_size=chunk_set.chunk_size,
        chunk_overlap=chunk_set.chunk_overlap,
        embedding_model=record.embedding_model,
        model_revision=record.model_revision,
        dimension=record.dimension,
        num_vectors=record.num_vectors,
        build_seconds=record.build_seconds,
        built_at=record.built_at,
        built_now=built_now,
    )


@router.get("/models", response_model=ModelsOut)
def list_models(settings: Settings = Depends(get_settings)) -> ModelsOut:
    return ModelsOut(
        embedding_models=[EmbeddingModelOut(**asdict(s)) for s in EMBEDDING_MODELS.values()],
        reranker_models=[
            RerankerModelOut(key=s.key, hf_name=s.hf_name, revision=s.revision)
            for s in RERANKER_MODELS.values()
        ],
        default_reranker_model=settings.default_reranker_model,
    )


@router.post("/indexes", response_model=IndexOut)
def build_index(
    body: IndexCreate,
    response: Response,
    db: Session = Depends(get_db),
    store: IndexStore = Depends(get_index_store),
    provider: EmbeddingProvider = Depends(get_embedding_provider),
) -> IndexOut:
    """Build (or reuse) the FAISS index for one document, chunking and embedding model.

    Runs synchronously: embedding a few hundred chunks takes seconds on CPU.
    """
    config = document_service.make_chunking_config(body.chunk_size, body.chunk_overlap)
    chunk_set, _ = document_service.create_chunk_set(db, body.document_id, config)
    _, record, built = index_service.ensure_index(
        db, store, provider, chunk_set, body.embedding_model
    )
    response.status_code = status.HTTP_201_CREATED if built else status.HTTP_200_OK
    return _index_out(record, chunk_set, built)


@router.get("/indexes", response_model=list[IndexOut])
def list_indexes(
    document_id: int | None = Query(None), db: Session = Depends(get_db)
) -> list[IndexOut]:
    return [_index_out(r, cs) for r, cs in index_service.list_indexes(db, document_id)]


@router.post("/retrieval/search", response_model=SearchResponse)
def search(
    body: SearchRequest,
    db: Session = Depends(get_db),
    store: IndexStore = Depends(get_index_store),
    provider: EmbeddingProvider = Depends(get_embedding_provider),
    reranker_provider: RerankerProvider = Depends(get_reranker_provider),
    settings: Settings = Depends(get_settings),
) -> SearchResponse:
    """Semantic search over one or more documents. Missing chunk sets / indexes are built first."""
    config = document_service.make_chunking_config(body.chunk_size, body.chunk_overlap)
    collection = retrieval_service.prepare_collection(
        db, store, provider, body.document_ids, config, body.embedding_model
    )
    result = retrieval_service.retrieve(
        db,
        provider,
        reranker_provider,
        collection,
        body.query,
        top_k=body.top_k,
        rerank=body.rerank,
        reranker_model=body.reranker_model or settings.default_reranker_model,
        candidate_k=body.candidate_k,
    )
    data = asdict(result)
    return SearchResponse(
        **{k: v for k, v in data.items() if k not in ("results", "pre_rerank", "candidates")},
        indexes_built=collection.indexes_built,
        results=[RetrievedChunkOut(**r) for r in data["results"]],
        pre_rerank=(
            [RetrievedChunkOut(**r) for r in data["pre_rerank"]] if result.pre_rerank else None
        ),
    )
