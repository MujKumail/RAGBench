"""The embedding and reranker models RAGBench supports, pinned to exact Hugging Face revisions.

Pinning the revision (a git commit of the model repo) makes experiments reproducible: the
same key always means the same weights, even if the model author later updates the repo.
To add a model, add a spec here; nothing else needs to change.
"""

from dataclasses import dataclass


class UnknownModelError(ValueError):
    pass


@dataclass(frozen=True)
class EmbeddingModelSpec:
    key: str  # short name used in configs and the API
    hf_name: str
    revision: str
    dimension: int
    max_seq_length: int  # tokens; longer inputs are truncated by the model
    query_prefix: str = ""  # instruction some models expect in front of search queries


@dataclass(frozen=True)
class RerankerModelSpec:
    key: str
    hf_name: str
    revision: str
    max_length: int


EMBEDDING_MODELS: dict[str, EmbeddingModelSpec] = {
    spec.key: spec
    for spec in (
        EmbeddingModelSpec(
            key="all-MiniLM-L6-v2",
            hf_name="sentence-transformers/all-MiniLM-L6-v2",
            revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            dimension=384,
            max_seq_length=256,
        ),
        EmbeddingModelSpec(
            key="bge-small-en-v1.5",
            hf_name="BAAI/bge-small-en-v1.5",
            revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
            dimension=384,
            max_seq_length=512,
            # Recommended by BAAI for short-query -> passage retrieval. The installed model
            # config does not set it, so it is applied explicitly here.
            query_prefix="Represent this sentence for searching relevant passages: ",
        ),
    )
}

RERANKER_MODELS: dict[str, RerankerModelSpec] = {
    spec.key: spec
    for spec in (
        # Default: 22M parameters, ~91 MB, ~0.3 s for 20 candidates on CPU.
        RerankerModelSpec(
            key="ms-marco-MiniLM-L6-v2",
            hf_name="cross-encoder/ms-marco-MiniLM-L6-v2",
            revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
            max_length=512,
        ),
        # Stronger but ~1.1 GB and roughly 10x slower on CPU.
        RerankerModelSpec(
            key="bge-reranker-base",
            hf_name="BAAI/bge-reranker-base",
            revision="2cfc18c9415c912f9d8155881c133215df768a70",
            max_length=512,
        ),
    )
}


def get_embedding_spec(key: str) -> EmbeddingModelSpec:
    try:
        return EMBEDDING_MODELS[key]
    except KeyError:
        raise UnknownModelError(
            f"Unknown embedding model '{key}'. Available: {', '.join(EMBEDDING_MODELS)}"
        ) from None


def get_reranker_spec(key: str) -> RerankerModelSpec:
    try:
        return RERANKER_MODELS[key]
    except KeyError:
        raise UnknownModelError(
            f"Unknown reranker model '{key}'. Available: {', '.join(RERANKER_MODELS)}"
        ) from None
