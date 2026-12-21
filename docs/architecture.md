# RAGBench architecture

RAGBench measures how the choices in a retrieval-augmented generation (RAG) pipeline (embedding
model, chunk size, reranking, prompt, LLM) change retrieval quality and answer quality, on a
question set whose ground truth is labelled as evidence passages in the source PDFs.

## Components

```mermaid
flowchart LR
    subgraph Browser
        UI["React dashboard<br/>(Vite, Tailwind, Recharts)"]
    end

    subgraph Docker["Docker Compose (or local processes)"]
        NGINX["nginx<br/>static files + /api proxy"]
        API["FastAPI backend<br/>(one process)"]
        WORKER["Run executor<br/>(background thread)"]
        PG[("PostgreSQL 17<br/>documents, chunks, datasets,<br/>experiments, results, LLM cache")]
    end

    subgraph Disk["Files (bind-mounted folders)"]
        PDF[["data/documents<br/>&lt;sha256&gt;.pdf"]]
        FAISS[["vector_store<br/>FAISS index per chunk set + model"]]
        HF[["Hugging Face model cache<br/>(pinned revisions)"]]
    end

    GROQ(["Groq API<br/>generator + judge LLMs"])

    UI -- "HTTP /api (JSON)" --> NGINX
    NGINX --> API
    API --> PG
    API --> PDF
    API --> FAISS
    API --> HF
    API -. "queue run ids" .-> WORKER
    WORKER --> PG
    WORKER --> FAISS
    WORKER -- "HTTPS, server-side key" --> GROQ
    API -- "single questions" --> GROQ
```

The browser only ever talks to the backend's JSON API. Database credentials and the Groq API key
live in the backend's environment and never reach the frontend bundle; with Docker, nginx serves
the dashboard and forwards `/api` on the same origin, so no CORS is involved.

## Backend layers (`backend/app`)

| Layer | Folder | Responsibility |
|---|---|---|
| HTTP | `api/`, `schemas/` | Routes and Pydantic request/response models. Errors always have the shape `{"error": {"code", "message", "details?"}}`; internal details are logged, never returned. |
| Services | `services/` | Use cases: documents, indexes, retrieval, RAG answers, datasets, evaluation, experiments. Own the database transactions. |
| Ingestion | `ingestion/` | PyMuPDF page extraction, text cleaning, recursive character chunking with exact character offsets. |
| Embeddings and retrieval | `embeddings/`, `retrieval/` | Registry of supported models pinned to Hugging Face revisions; sentence-transformers encoders; FAISS `IndexIDMap2(IndexFlatIP)` over normalised vectors (exact cosine search); cross-encoder reranker. |
| Generation | `generation/` | Groq client with retries and rate-limit handling, versioned prompt templates (TOML, hashed into every run), citation parsing, and a database-backed cache for temperature-0 requests. |
| Evaluation | `evaluation/` | Evidence-to-chunk mapping, Precision@K, Recall@K, evidence recall@K, MRR, and a single-call LLM judge (faithfulness, answer relevance, context relevance, correctness). |
| Experiments | `experiments/` | Fully resolved, hashed run configurations; the background runner; summaries, paired comparison with bootstrap intervals. |
| Reports | `reports/` | Markdown experiment reports generated from stored results. |
| Persistence | `models/`, `alembic/` | SQLAlchemy 2 models and Alembic migrations. |

## Data flows

### 1. Ingestion

```mermaid
sequenceDiagram
    participant U as Dashboard
    participant A as API
    participant S as File storage
    participant D as PostgreSQL
    U->>A: POST /documents/upload (PDF, chunk size, overlap)
    A->>A: check type, size, PDF magic bytes; SHA-256
    A->>S: save as <sha256>.pdf (atomic write; user filename never used as a path)
    A->>A: extract and clean text per page (PyMuPDF)
    A->>A: split into chunks with exact page and character offsets
    A->>D: document, pages, chunk set, chunks
    A-->>U: 201 document
```

A document can have several chunk sets (one per size/overlap). Each `(chunk set, embedding
model)` pair gets its own FAISS index file, built on first use and reused afterwards.

### 2. Retrieval and answering

1. Embed the query with the chosen model (sentence-transformers, normalised vectors).
2. FAISS returns the `candidate_k` nearest chunks (exact inner-product search).
3. Optional: a cross-encoder rescores the candidates; the top `top_k` are kept. Scores before
   reranking are stored too, so the effect of reranking can be measured on the same run.
4. Full mode only: the chunks, labelled `[S1]…[Sn]`, go into the versioned prompt; the LLM
   answers with citations or with `INSUFFICIENT_CONTEXT` when the sources do not contain the answer.

### 3. Ground truth and metrics

Ground truth is labelled independently of any chunking: each question lists **evidence
passages** (page number plus an exact quote that must occur exactly once on that page). For a
given chunking, a chunk counts as relevant when it overlaps an evidence passage by at least half
of the shorter of the two. This keeps one labelled dataset valid for every chunk size.

* **Precision@K**: share of the top K chunks that are relevant.
* **Recall@K**: share of all relevant chunks found in the top K (depends on chunk size).
* **Evidence recall@K**: share of evidence passages covered by the top K; fair across chunk sizes.
* **MRR**: 1 / rank of the first relevant chunk (0 if none in the top K).
* **Judge metrics** (one LLM call per answer, a different and larger model than the generator):
  faithfulness (share of claims supported by the sources), answer relevance and correctness
  (1–5, scaled to 0–1), context relevance (share of useful sources).
* **Abstention accuracy**: answered when answerable, declined when not; scored without an LLM.

### 4. Experiments

```mermaid
flowchart TD
    C["POST /experiments/{id}/runs or /sweep"] --> R["Resolve every setting<br/>(defaults made explicit) + config hash<br/>+ environment snapshot"]
    R --> Q[("experiment_runs: queued")]
    Q --> W["Run executor thread (one at a time)"]
    W --> P["For each question:<br/>retrieve → metrics → (generate → judge)"]
    P --> RR[("run_results: one row per question")]
    P -->|between questions| X{"cancel requested<br/>or shutdown?"}
    X -->|yes| I["cancelled / interrupted<br/>(resume skips finished questions)"]
    P --> S["Summary: means, n, LLM usage"]
    S --> CMP["Compare: paired per-question differences,<br/>95% bootstrap interval, wins/losses/ties,<br/>confounding warnings"]
```

* **Reproducibility**: each run stores its fully resolved configuration, a hash of it, model
  revisions, prompt hashes, dataset version and package versions. Retrieval-only runs repeat
  exactly (verified: runs #29 on Windows and #30 in Docker return the same chunks, order and
  metrics as run #18). Hosted LLMs are not exactly
  deterministic even at temperature 0, so full runs repeat exactly by replaying the LLM cache.
* **Locking**: a dataset version used by any run is locked; edits go into a new version, so
  stored scores always refer to the labels they were computed with. A dataset can be deleted
  only once no experiment uses it (deleting an experiment deletes its runs and results).
* **Failure handling**: an unusable LLM answer is recorded on that question and the run goes
  on; rate limits or connection failures stop the run with a resume hint; a server restart marks
  unfinished runs as interrupted. Resume retries only what did not finish.

## Frontend (`frontend/src`)

| Folder | Contents |
|---|---|
| `api/` | Axios client, typed endpoint functions and types mirroring the OpenAPI schema. Components never call Axios directly. |
| `hooks/` | `useAsync` (loading, error, reload that keeps data on screen, polling) and `useAction` (mutations). |
| `pages/` | Home (step guide), documents, datasets, experiments, run detail, results, try a question. Each page is its own lazily loaded chunk. |
| `components/` | UI primitives, the question form, the run builder, charts (every chart has a table view). |
| `lib/` | Formatting and small pure helpers. |

## Deliberate limits

* One API process: runs execute in a thread inside it. Scaling out would need a real job queue.
* Exact (flat) FAISS search: fine for thousands of chunks, not for millions.
* CPU inference: reranking 20 candidates costs about 0.3–0.5 s per query on a 4-core laptop.
* No authentication: RAGBench is a local research tool, not a production service.
