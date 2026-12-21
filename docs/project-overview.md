# RAGBench: project overview

RAGBench is a research framework for **measuring and improving Retrieval-Augmented Generation
(RAG) pipelines**. You give it PDF documents and a set of questions whose answers are known. It
runs the RAG pipeline under different settings, scores every answer, and reports with
statistics which settings are really better, rather than leaving you to guess from a few hand-picked examples.

This document describes what the system does, the technologies it uses, how it works end to
end, and which file holds which logic. For setup steps see the [README](../README.md); for
diagrams see [architecture.md](architecture.md); for every endpoint see [api.md](api.md); for
results see [research-report.md](research-report.md).

> RAGBench is a research and learning project. It runs on one machine for one user and is not
> a production system.

---

## Contents

1. [The problem it solves](#1-the-problem-it-solves)
2. [Functionality](#2-functionality)
3. [Technologies used](#3-technologies-used)
4. [System architecture](#4-system-architecture)
5. [How the system works, step by step](#5-how-the-system-works-step-by-step)
6. [Key design ideas](#6-key-design-ideas)
7. [Data model](#7-data-model)
8. [File-by-file map](#8-file-by-file-map)
9. [Configuration](#9-configuration)
10. [Security measures](#10-security-measures)
11. [Testing and quality checks](#11-testing-and-quality-checks)
12. [Running it](#12-running-it)
13. [Results so far](#13-results-so-far)
14. [Limitations](#14-limitations)

---

## 1. The problem it solves

A RAG system answers questions by first **retrieving** relevant passages from documents and
then asking a **large language model (LLM)** to answer using only those passages. Its quality
depends on many settings: how documents are cut into chunks, which embedding model is used,
how many chunks are retrieved, whether results are reranked, which prompt is used.

Developers usually tune these settings by trying a few questions and judging by eye. That is
unreliable: a change can look better on three questions and be worse overall, and you can't tell
real improvement from noise.

RAGBench makes this a controlled experiment:

* Questions have **ground truth**: the exact passages in the PDF that contain the answer.
* Every configuration is run over **every question** and scored with **standard metrics**.
* Two configurations are compared **question by question**, with **confidence intervals**, so
  the result says whether a difference is likely to be real.
* Every run records its full configuration and software versions, so it can be **reproduced**.

## 2. Functionality

### Documents
* Upload text-based PDFs (validated by extension, content type, PDF signature and size;
  duplicates detected by SHA-256).
* Extract and clean the text of every page; read it page by page in the dashboard.
* Create **chunk sets**: the same document cut into chunks of different sizes and overlaps
  (e.g. 200/40, 400/80, 600/120 characters). Each chunk keeps its page and exact character
  position.
* Delete a document together with its chunks, indexes and stored file.

### Retrieval
* Embed chunks with one of two **sentence-transformers** models and store them in a **FAISS**
  index (built once, reused afterwards).
* Semantic search with a chosen top K.
* Optional **cross-encoder reranking**: fetch more candidates, then re-order them with a
  model that reads the question and the chunk together.

### Answer generation
* Answer a question with a **Groq-hosted LLM**, using only the retrieved chunks.
* Sources are numbered `[S1]`, `[S2]`…; the answer must cite them, and the citations are checked
  (invalid citation numbers are reported).
* If the sources don't contain the answer, the model must reply `INSUFFICIENT_CONTEXT`
  (abstention), which is detected and scored.
* Prompts are **versioned template files**, so a run records exactly which prompt it used.
* Identical LLM requests are **cached** in the database, so repeating a run costs nothing.

### Evaluation datasets
* Create datasets of questions. Each answerable question has one or more **evidence
  passages**: a page number plus an exact quote from that page. Unanswerable questions test
  abstention.
* Each question can have a reference answer and a **verified** flag, set only after a person has
  checked it against the PDF.
* Quotes are checked on entry: a quote that doesn't occur exactly once on its page is rejected
  with a clear message.
* **Selecting evidence**: the question form shows the document's page text with a "find the
  page that mentions…" search. Selecting a passage with the mouse checks it the same way
  (found exactly once) before it can be added; added passages are highlighted.
* **AI-drafted questions**: the answer model reads one page and proposes questions, answers and
  quotes (`POST /datasets/{id}/draft-questions`, prompt `question_draft_v1.toml`). Each quote
  is checked against the page; failures and repeats are listed with the reason; the rest are
  saved **unverified** with a note naming the model, and tagged *AI draft* in the dashboard.
* **Versioning**: once a run uses a dataset version, that version is locked; edits go into a
  new version, so stored scores always match the labels they were computed with.
* Import and export datasets as JSON.

### Metrics
* **Retrieval** (no LLM needed): Precision@K, Recall@K, Evidence recall@K and Reciprocal rank
  (MRR as the mean).
* **Answer quality** (LLM judge): faithfulness, answer relevance, context relevance and
  correctness against the reference answer.
* **Abstention**: how often the system answered answerable questions and declined
  unanswerable ones.
* **Cost and speed**: retrieval time, generation latency, LLM calls, tokens, cache hits.

### Experiments
* An **experiment** groups runs on one dataset version.
* A **run** is one fully specified configuration, executed over every question:
  * **retrieval mode**: retrieval metrics only; free and fast.
  * **full mode**: retrieval, generation and judging.
* A **sweep** starts one run per combination of settings, up to 24 runs: for example 2 embedding
  models × 3 chunk sizes × reranking off/on.
* **Goals**: the run form starts with *What do you want to find out?* Five ready-made
  comparisons (does reranking help; which chunk size; which embedding model; how good are the
  answers; does reranking give better answers) each vary one setting with the rest fixed and show
  their cost. *Choose every setting myself* opens the full form.
* Runs execute in the background. You can watch progress, **cancel**, and **resume** (finished
  questions are kept). Progress is given in words: time left from the pace so far, waiting for
  other runs, or how a run stopped and what resuming does.
* Per-question results, viewable in the dashboard and downloadable as **CSV**.

### Analysis
* **Compare 2–10 runs**: per-metric means, paired per-question differences against a baseline
  with **95% bootstrap confidence intervals**, and better / worse / tied counts.
* A warning when compared runs differ in more than one setting (the comparison would not be
  controlled).
* Charts: metric bars, a difference chart with intervals, with a table view of each chart.
* **Markdown report** generated from stored results.

### Dashboard (React)
Pages: Home, Documents, Document detail, Datasets, Dataset detail, Experiments,
Experiment detail, Run detail, Results, Try a question. They work on phone-width screens too.

Made for people new to RAG evaluation:
* **Home** lists the five steps (add a document, write questions, set up an experiment, run it,
  read the result) with progress and a button for the next step. Every other page shows the
  same steps as a compact tracker.
* **Load the sample project**: one click downloads the RAG paper from arXiv (accepted only if
  its SHA-256 matches) and imports its 15 verified questions.
* **Plain-language metric names** ("Found the evidence", "Right passage near the top",
  "Sticks to the sources"…), each with an ⓘ explaining it and giving the technical name.
* **Verdicts on Results**: "#28 is better than #27 at …, probably not chance", "Can't tell yet",
  or "No difference", from the same 95% interval rule; the charts and tables stay under
  *Show statistical details*.
* **Try a question** shows one question going through the pipeline in six stages (split,
  search, rerank, prompt, answer, grade): the order before and after reranking with movement
  ("↑ from 6th"), chunks reranking left out, the exact prompt, citations that open their source,
  and the judge's claims. A dataset question also shows its answer key, and chunks that hold the
  answer are marked. *See this question step by step* on a run's page opens it with that run's
  settings, so saved answers are reused.

### Developer API
Every feature, plus some that are not in the dashboard (single search, single question answer,
single-question evaluation, relevant-chunk lookup), is available through a REST API with
interactive documentation at `http://localhost:8000/docs`.

## 3. Technologies used

| Area | Technology | Used for |
|---|---|---|
| Backend language | Python 3.13 | All server-side logic |
| Web framework | FastAPI + Uvicorn | REST API, request validation, automatic API docs |
| Validation | Pydantic 2, pydantic-settings | Request/response schemas; reading settings from `.env` |
| Database | PostgreSQL 17 | All records: documents, chunks, datasets, runs, results, LLM cache |
| ORM / migrations | SQLAlchemy 2, Alembic, psycopg 3 | Database tables in Python; versioned schema changes |
| PDF parsing | PyMuPDF | Extracting page text |
| Embeddings | sentence-transformers (PyTorch, CPU) | `all-MiniLM-L6-v2`, `bge-small-en-v1.5` |
| Vector search | FAISS (`IndexFlatIP` on normalised vectors) | Exact cosine-similarity search |
| Reranking | Cross-encoder (`ms-marco-MiniLM-L6-v2`; `bge-reranker-base` available) | Re-ordering candidates |
| LLM | Groq API (`openai/gpt-oss-20b` to answer, `openai/gpt-oss-120b` to judge, both configurable) | Generation and LLM-as-judge |
| Statistics | NumPy | Metrics, paired bootstrap confidence intervals |
| Frontend | React 19, TypeScript, Vite | Dashboard single-page app |
| Styling | Tailwind CSS 4 | Layout and design |
| Charts | Recharts 3 | Metric and difference charts |
| Routing / HTTP | React Router, Axios | Pages; API calls |
| Backend tests | pytest, pytest-cov | 271 tests, about 95% coverage |
| Frontend tests | Vitest, Testing Library, jsdom | 78 tests |
| Linting | oxlint | Frontend code checks |
| Packaging | Docker, Docker Compose, nginx | Three-container deployment |

## 4. System architecture

```
 Browser ──── http://localhost:8080 ────┐
                                        ▼
┌──────────────────────── frontend container (nginx) ───────────────────────┐
│ Serves the built React app. Forwards every /api/... request to backend.   │
└──────────────────────────────────┬────────────────────────────────────────┘
                                   │
┌──────────────────────── backend container (FastAPI) ──────────────────────┐
│ api/        routes: documents · retrieval · rag · datasets · evaluation · │
│             experiments · health                                          │
│ services/   coordinates each use case                                     │
│ ingestion/ embeddings/ retrieval/ generation/ evaluation/ experiments/    │
│             the RAG and evaluation logic itself                           │
│ A background worker thread executes experiment runs one at a time.        │
└──────┬───────────────┬─────────────────┬──────────────────┬───────────────┘
       ▼               ▼                 ▼                  ▼
  PostgreSQL     data/documents/    vector_store/       Groq API
  (container)    uploaded PDFs      FAISS index files   (internet)
                 + Hugging Face models, downloaded once into a Docker volume
```

**Why it is built this way**

* **One origin for the browser.** nginx serves the app and proxies the API, so the browser
  never needs the backend's address, and secrets (Groq key, database password) exist only in
  the backend container.
* **Layered backend.** Routes only translate HTTP; services coordinate; the domain folders
  contain pure logic with no web code. This keeps the RAG logic testable on its own.
* **One background worker.** Runs are executed by a single thread in the API process. This
  keeps the free Groq quota and the CPU predictable and avoids running two model-heavy jobs at
  once. The trade-off is one backend process only (see Limitations).
* **Files on disk, records in the database.** PDFs and FAISS indexes are files (bind-mounted
  folders), while everything that describes them lives in PostgreSQL.

## 5. How the system works, step by step

### Flow 0: where am I? (the step guide)
`GET /api/workflow` ([api/workflow.py](../backend/app/api/workflow.py) →
[services/workflow_service.py](../backend/app/services/workflow_service.py)) returns counts:
documents, questions in the newest version of each set, experiments, runs by state, and the
latest experiment with two finished runs. [lib/workflow.ts](../frontend/src/lib/workflow.ts)
turns them into the five steps; the Home page and the tracker both use it. The tracker refreshes
after every change made through the API (the client fires a "data changed" event) and while
runs are in progress. `POST /api/sample`
([services/sample_service.py](../backend/app/services/sample_service.py)) loads the sample
project, reusing existing copies.

### Flow 1: uploading a document
1. The dashboard sends the PDF to `POST /api/documents/upload` ([api/documents.py](../backend/app/api/documents.py)).
2. [services/storage.py](../backend/app/services/storage.py) checks type, signature and size, and
   saves the file under its SHA-256 name in `data/documents/`. The client never chooses the path.
3. [ingestion/pdf_extractor.py](../backend/app/ingestion/pdf_extractor.py) reads each page with PyMuPDF.
4. [ingestion/text_cleaner.py](../backend/app/ingestion/text_cleaner.py) normalises the text: it
   removes control characters, rejoins words hyphenated across lines, and tidies paragraphs and
   spacing. The cleaned page text is stored and never changes afterwards.
5. [ingestion/chunker.py](../backend/app/ingestion/chunker.py) cuts each page into chunks of the
   chosen size, ending at the best natural break (paragraph, sentence, clause, word). Chunks
   never cross pages, and each records its exact `[start, end)` character position.
6. [services/document_service.py](../backend/app/services/document_service.py) saves `Document`,
   `DocumentPage`, `ChunkSet` and `Chunk` rows.

### Flow 2: retrieving chunks for a question
1. [services/retrieval_service.py](../backend/app/services/retrieval_service.py) resolves which
   documents, chunk set and embedding model to use.
2. [services/index_service.py](../backend/app/services/index_service.py) loads the FAISS index
   for that chunk set and model, or builds it once if missing:
   [embeddings/service.py](../backend/app/embeddings/service.py) embeds every chunk and
   [retrieval/vector_store.py](../backend/app/retrieval/vector_store.py) writes the index file
   (atomically, with a checksum of the chunk ids).
3. The question is embedded with the same model, and FAISS returns the nearest chunks by
   cosine similarity.
4. If reranking is on, more candidates are fetched (e.g. 20) and
   [retrieval/reranker.py](../backend/app/retrieval/reranker.py) scores each (question, chunk) pair
   with a cross-encoder; the top K after re-ordering are returned.

### Flow 3: generating an answer
1. [services/rag_service.py](../backend/app/services/rag_service.py) runs Flow 2, then calls
   [generation/generator.py](../backend/app/generation/generator.py).
2. The generator fits the retrieved chunks into a character budget, labels them `[S1]`, `[S2]`…,
   and fills the versioned prompt template from
   [generation/prompt_templates/](../backend/app/generation/prompt_templates/) (loaded by
   [prompts.py](../backend/app/generation/prompts.py)).
3. The request goes through [generation/llm_cache.py](../backend/app/generation/llm_cache.py)
   (returns a stored response if this exact request was made before) to
   [generation/llm_client.py](../backend/app/generation/llm_client.py), which calls Groq with
   timeouts and retries and turns provider problems into clear errors.
4. The generator parses the citations, flags invalid ones, and detects `INSUFFICIENT_CONTEXT`.

### Flow 3b: one question, step by step
`POST /api/rag/trace` ([api/rag.py](../backend/app/api/rag.py) →
[services/trace_service.py](../backend/app/services/trace_service.py)) runs Flows 2 and 3 for one
question and keeps what each stage did: chunk counts, every search candidate
(`RetrievalResult.candidates`, with reranker scores), the answer key for a dataset question, the
prompt messages rebuilt exactly as the generator builds them, the answer and, if asked, the
judge's grade. Answers go through the same LLM cache as runs. The *Try a question* page
([pages/TryPage.tsx](../frontend/src/pages/TryPage.tsx)) draws it.

### Flow 4: scoring
**Retrieval scoring** uses no LLM:
1. [evaluation/ground_truth.py](../backend/app/evaluation/ground_truth.py) knows where each
   evidence quote sits on its page (character range). A retrieved chunk is **relevant** if it
   overlaps a passage by at least **50% of the shorter of the two**.
2. [evaluation/retrieval_metrics.py](../backend/app/evaluation/retrieval_metrics.py) computes:
   * **Precision@K** = relevant chunks in top K ÷ K
   * **Recall@K** = relevant chunks in top K ÷ all relevant chunks
   * **Evidence recall@K** = passages covered by at least one top-K chunk ÷ all passages
     (the fair metric across chunk sizes)
   * **Reciprocal rank** = 1 ÷ rank of the first relevant chunk (0 if none); MRR is the mean

**Answer scoring** uses a second, larger LLM. [evaluation/judge.py](../backend/app/evaluation/judge.py) makes one call per answer and
requires strict JSON output. The scores are derived from the judge's structured judgements:
* **Faithfulness** = share of the answer's claims supported by the sources
* **Context relevance** = share of the given sources that are relevant to the question
* **Answer relevance** = 1–5 rating scaled to 0–1
* **Correctness** = 1–5 rating against the reference answer, scaled to 0–1

### Flow 5: running an experiment
1. The user creates an experiment and starts a run or sweep
   ([api/experiments.py](../backend/app/api/experiments.py) →
   [services/experiment_service.py](../backend/app/services/experiment_service.py)).
2. [experiments/config.py](../backend/app/experiments/config.py) resolves every setting
   (defaults filled in, settings that can't matter set to empty), freezes it and computes a
   **config hash**. The run also stores an **environment snapshot** (Python and package
   versions, model revisions, prompt hashes).
3. The run is queued; the API answers immediately with `202 Accepted`.
4. [experiments/executor.py](../backend/app/experiments/executor.py) (a single background
   thread) picks it up and calls [experiments/runner.py](../backend/app/experiments/runner.py),
   which goes through every question: Flow 2 → Flow 4 retrieval metrics → (full mode) Flow 3 →
   judge. Each question's result is saved as it finishes, and the run's progress is updated.
5. Cancellation is checked between questions. A rate limit or outage stops the run with a
   "resume to continue" message. A server restart marks unfinished runs as interrupted.
6. At the end [experiments/analysis.py](../backend/app/experiments/analysis.py) builds the run
   summary (means, counts, abstention rates, LLM usage).
7. **Comparing runs** (`GET /api/runs/compare`) pairs results question by question, computes
   differences against the first run, and a **95% paired bootstrap confidence interval**
   (2,000 resamples, fixed seed). If the interval excludes zero, the difference is unlikely to be
   noise.
8. [reports/experiment_report.py](../backend/app/reports/experiment_report.py) can turn a stored
   experiment into a Markdown report.

### How the dashboard talks to the backend
Each page in [frontend/src/pages/](../frontend/src/pages/) loads data with
[hooks/useAsync.ts](../frontend/src/hooks/useAsync.ts) (which also polls while runs are active)
and performs actions with [hooks/useAction.ts](../frontend/src/hooks/useAction.ts). Both call
functions in [api/endpoints.ts](../frontend/src/api/endpoints.ts) (one per backend route), which
use the Axios client in [api/client.ts](../frontend/src/api/client.ts) with the base URL `/api`.
The client turns the backend's JSON errors into readable messages for the page.

## 6. Key design ideas

| Idea | What it means | Why it matters |
|---|---|---|
| **Passage-based ground truth** | Evidence is labelled as *page + exact quote*, not as chunk ids | The same labels score every chunk size fairly; changing chunking does not require relabelling |
| **Character offsets everywhere** | Chunks and evidence both use positions in the same cleaned page text | Relevance is a simple overlap calculation, exact and repeatable |
| **Character-based chunk sizes** | Sizes are in characters, not tokens | Independent of each model's tokenizer; 600 characters fit the smallest model's input limit, so no silent truncation |
| **Frozen, hashed run configs** | Every setting is stored; identical configs have identical hashes | Runs can be compared and repeated exactly |
| **LLM response cache** | Identical temperature-0 requests are replayed from the database | Repeated full runs reproduce exactly and cost no quota |
| **Paired statistics** | Runs are compared per question, with bootstrap intervals | Tells real improvements from noise on small datasets |
| **Judge ≠ generator** | A different, larger model grades answers, one call per answer | Reduces self-preference bias and stays inside the free quota |
| **Dataset locking and versions** | Used versions can't be edited | Old scores always match the labels they came from |
| **Verified flag** | Only humans should set it; runs report how many unverified questions they used | LLM-made labels are never silently trusted |

## 7. Data model

```
Document ─< DocumentPage (cleaned text per page)
    └─< ChunkSet (size, overlap, strategy) ─< Chunk (page, start/end characters, text)
              └─< VectorIndex (one per embedding model → a FAISS file in vector_store/)

Dataset (name, version, locked) ─< Question (text, answerable, reference answer, verified)
                                        └─< EvidencePassage (document, page, start/end, quote)

Experiment (on one dataset version) ─< ExperimentRun (config, hash, environment, status,
                                                      progress, summary)
                                            └─< RunResult (one per question: retrieved chunks,
                                                           metrics, answer, judge details)

LLMCacheEntry (hash of the request → stored response)
```

* Deleting a document removes its pages, chunk sets, chunks, indexes and stored file.
* Deleting an experiment removes its runs and results.
* A dataset can't be deleted while an experiment uses it, and questions used by results
  can't be removed.

The tables are defined in [backend/app/models/](../backend/app/models/) and created by the
five migrations in [backend/alembic/versions/](../backend/alembic/versions/).

## 8. File-by-file map

### Backend: [backend/app/](../backend/app/)

**Entry point and shared code**

| File | Holds |
|---|---|
| `main.py` | Creates the FastAPI app, adds CORS and error middleware, registers routes, starts the run worker and recovers interrupted runs at startup |
| `core/config.py` | All settings, read from environment variables / `.env`; secrets kept as `SecretStr` |
| `core/database.py` | Database engine and sessions |
| `core/errors.py` | Turns every error into `{"error": {"code", "message"}}`; catches unexpected errors without leaking stack traces |
| `core/exceptions.py` | The application's error types (not found, conflict, invalid input, …) |
| `core/logging.py` | Log format and level |
| `core/responses.py` | JSON responses that declare UTF-8 |

**Routes: `api/`** (HTTP only; each calls a service)

| File | Endpoints |
|---|---|
| `router.py` | Puts every route group under `/api` |
| `health.py` | `/health`: API and database status |
| `documents.py` | Upload, list, delete, pages, chunks, chunk sets |
| `retrieval.py` | Model list, FAISS indexes, semantic search |
| `rag.py` | `/rag/answer`, `/rag/trace` (one question, step by step), prompt list |
| `datasets.py` | Datasets, versions, questions, import/export, relevant chunks |
| `evaluation.py` | One-off retrieval evaluation and single-question evaluation |
| `experiments.py` | Experiments, runs, sweeps, cancel/resume, results, CSV, compare |
| `workflow.py` | `/workflow` (step-guide counts) and `/sample` (load the sample project) |

**Request/response shapes: `schemas/`**: `document.py`, `retrieval.py`, `rag.py`, `dataset.py`,
`evaluation.py`, `experiment.py`, `health.py`, `workflow.py`, `trace.py` (Pydantic models; they validate input and define
output).

**Use cases: `services/`**

| File | Logic |
|---|---|
| `storage.py` | Safe file storage for PDFs: hashed names, no path escapes |
| `document_service.py` | Upload pipeline, chunk sets, deletes |
| `index_service.py` | Build, load, cache and list FAISS indexes |
| `retrieval_service.py` | Search across documents, candidate count, reranking |
| `trace_service.py` | One question through every stage, for *Try a question* |
| `draft_service.py` | AI-drafted questions: one LLM request, quotes checked, saved unverified |
| `rag_service.py` | Retrieve + generate for one question |
| `dataset_service.py` | Datasets, questions, quote checking, versions, locking, import/export |
| `evaluation_service.py` | Retrieval evaluation over a dataset; single-question answer evaluation |
| `experiment_service.py` | Experiments, run creation, sweeps, cancel/resume, comparisons |
| `workflow_service.py` | Counts behind the step guide |
| `sample_service.py` | The sample project: fixed arXiv URL, SHA-256 check, dataset import, reuse of existing copies |

**RAG and evaluation logic**

| File | Logic |
|---|---|
| `ingestion/pdf_extractor.py` | Page text from PDFs (PyMuPDF) |
| `ingestion/text_cleaner.py` | Text normalisation rules |
| `ingestion/chunker.py` | Character chunking with natural breaks and exact offsets |
| `embeddings/registry.py` | Supported embedding and reranker models, with pinned revisions |
| `embeddings/service.py` | Loads models once; batched, normalised embeddings |
| `retrieval/vector_store.py` | FAISS index wrapper: add, search, save/load safely |
| `retrieval/reranker.py` | Cross-encoder reranking |
| `generation/prompts.py` | Loads versioned prompt templates and their hashes |
| `generation/prompt_templates/*.toml` | `rag_answer_v1`, `rag_answer_v2` (default, `[S1]` citations), `judge_v1` |
| `generation/llm_client.py` | Groq client: timeouts, retries, rate-limit handling, error mapping |
| `generation/llm_cache.py` | Database cache for identical LLM requests |
| `generation/generator.py` | Context building, citation parsing, abstention detection |
| `evaluation/ground_truth.py` | Quote location and chunk relevance by overlap |
| `evaluation/retrieval_metrics.py` | Precision, recall, evidence recall, reciprocal rank |
| `evaluation/judge.py` | LLM-as-judge prompt, strict JSON parsing, score calculation |
| `experiments/config.py` | Run configuration, validation, hashing |
| `experiments/executor.py` | Background worker thread |
| `experiments/runner.py` | Executes a run question by question; stop, fail, resume, recovery |
| `experiments/analysis.py` | Run summaries, paired comparison, bootstrap intervals |
| `reports/experiment_report.py` | Markdown report from stored results (also a command-line tool) |

**Database tables: `models/`**: `document.py` (Document, DocumentPage), `chunk.py` (ChunkSet,
Chunk), `vector_index.py`, `dataset.py` (Dataset, Question, EvidencePassage), `experiment.py`
(Experiment, ExperimentRun, RunResult), `llm_cache.py`, `base.py`.

**Other backend files**

| File | Holds |
|---|---|
| `alembic/`, `alembic.ini` | Database migrations |
| `tests/` | 271 tests (one file per module plus API tests; `conftest.py` sets up a separate test database) |
| `requirements.txt`, `requirements-dev.txt`, `requirements-lock.txt` | Pinned dependencies; the lock file is the exact tested environment |
| `pyproject.toml` | pytest and tool settings |
| `Dockerfile`, `docker-entrypoint.sh`, `.dockerignore` | Backend image: CPU-only PyTorch, non-root user, runs migrations then the server |

### Frontend: [frontend/src/](../frontend/src/)

| File | Holds |
|---|---|
| `main.tsx` | Starts React |
| `App.tsx` | Routes; pages are loaded on demand |
| `layouts/AppLayout.tsx` | Sidebar navigation and page frame |
| `pages/DashboardPage.tsx` | Home: setup status, the five-step guide, the sample project offer, running and recent runs |
| `pages/DocumentsPage.tsx`, `DocumentDetailPage.tsx` | Upload; page text; chunk sets; indexes |
| `pages/DatasetsPage.tsx`, `DatasetDetailPage.tsx` | Datasets; questions and evidence; versions; import/export |
| `pages/ExperimentsPage.tsx`, `ExperimentDetailPage.tsx` | Experiments; starting runs and sweeps; progress; cancel/resume |
| `pages/RunDetailPage.tsx` | Run summary, configuration, per-question details, CSV |
| `pages/TryPage.tsx` | Try a question: the six pipeline stages for one question |
| `pages/AnalyticsPage.tsx` | Results: plain verdicts, then charts and statistics under *Show statistical details* |
| `components/RunBuilder.tsx` | *What do you want to find out?* goals, and the full form for run settings and sweep factors |
| `components/RunProgress.tsx` | A run's progress bar and its state in words |
| `components/QuestionForm.tsx` | Form for a question and its evidence |
| `components/EvidencePicker.tsx` | Page reader for selecting evidence passages with the mouse |
| `components/DraftQuestions.tsx` | The *Draft with AI* panel on a dataset |
| `components/charts.tsx` | Metric bar chart and difference chart with intervals |
| `components/ui.tsx` | Shared buttons, fields, tables, messages |
| `components/BackendStatus.tsx` | API/database status indicator |
| `components/WorkflowTracker.tsx` | The compact step tracker shown above every page except Home and Try a question |
| `components/MetricName.tsx` | A metric's plain name with an ⓘ explanation and its technical name |
| `api/client.ts` | Axios instance (`/api`) and error translation |
| `api/endpoints.ts` | One typed function per backend endpoint |
| `api/types.ts` | TypeScript versions of the API's data shapes |
| `hooks/useAsync.ts`, `hooks/useAction.ts` | Loading/polling data; running actions with pending and error state |
| `hooks/useWorkflow.ts` | The workflow status, refreshed on page changes, after changes and while runs are active |
| `lib/workflow.ts` | The five steps and the next action, worked out from the counts |
| `lib/verdict.ts` | Plain-language verdicts from a paired comparison |
| `lib/trace.ts` | Citations in an answer; how far reranking moved each chunk |
| `lib/goals.ts` | The ready-made experiments behind *What do you want to find out?* |
| `lib/progress.ts` | A run's state in words, with the time left |
| `lib/format.ts`, `lib/questions.ts`, `lib/table.ts` | Metric names and number formatting; question helpers; table data for charts |
| `*.test.ts(x)`, `test/` | 78 tests, including a smoke test of every page on recorded API data |

Other frontend files: `Dockerfile` and `nginx.conf` (build the app, serve it, proxy `/api`,
security headers), `vite.config.ts`, `vitest.config.ts`, `package.json`.

### Project root

| Path | Holds |
|---|---|
| `docker-compose.yml` | The three containers, ports (local machine only), volumes, health checks |
| `docker/postgres/init/` | Creates the separate test database on first start |
| `.env.example` | Every setting with safe placeholder values (`.env` itself is never committed) |
| `data/documents/` | Uploaded PDFs (not committed) |
| `data/datasets/` | The question sets: `rag_paper_v2.json` (verified, used for all results) and `rag_paper_v1.json` (the unverified first draft) |
| `vector_store/` | FAISS index files (not committed) |
| `experiments/configs/` | Exact settings of the reported experiments |
| `experiments/reports/` | Generated reports (not committed) |
| `docs/` | This overview, architecture, API guide, research report, demo script, screenshots |

## 9. Configuration

All settings come from environment variables, read from `.env` (copy `.env.example`). The
main ones:

| Setting | Purpose | Default |
|---|---|---|
| `POSTGRES_*` | Database connection; `POSTGRES_TEST_DB` is used only by tests | `ragbench` / `ragbench_test` |
| `GROQ_API_KEY` | Groq key (backend only, never sent to the browser) | empty |
| `GROQ_MODEL`, `JUDGE_MODEL` | Answer and judge models | `openai/gpt-oss-20b`, `openai/gpt-oss-120b` |
| `DEFAULT_PROMPT_VERSION`, `JUDGE_PROMPT_VERSION` | Prompt templates | `v2`, `v1` |
| `LLM_TEMPERATURE`, `LLM_MAX_CONTEXT_CHARS` | Generation settings | `0`, `12000` |
| `GROQ_TIMEOUT_SECONDS`, `GROQ_MAX_RETRIES` | Resilience | `30`, `3` |
| `DEFAULT_CHUNK_SIZE`, `DEFAULT_CHUNK_OVERLAP` | Chunking applied at upload | `400`, `80` |
| `DEFAULT_RERANKER_MODEL` | Reranker | `ms-marco-MiniLM-L6-v2` |
| `MAX_UPLOAD_MB` | Upload limit | `25` |
| `CORS_ORIGINS` | Browser origins allowed to call the API directly | `http://localhost:5173` |

## 10. Security measures

* **Secrets** live only in `.env` (git-ignored) and the backend container; they are never logged,
  sent to the browser, or included in images.
* **Uploads** are checked for extension, content type, PDF signature and size; files are stored
  under hash-based names, so a client can't pick a path or reach other files.
* **Errors** returned to users never contain stack traces, file paths or credentials.
* **CSV exports** neutralise spreadsheet formula characters and use UTF-8 with BOM.
* **Ports** are published on the local machine only; the frontend sets `nosniff`,
  `X-Frame-Options` and `Referrer-Policy` headers; the backend container runs as a non-root user.
* **Ground truth** is never assumed correct: unverified questions are counted in every run.

## 11. Testing and quality checks

| Check | Result |
|---|---|
| Backend unit and API tests (pytest) | 271 passing, about 95% line coverage; 10 of them load real models |
| Frontend tests (Vitest) | 78 passing, including every page rendered with recorded API data |
| Type check, lint, production build | Clean (2 known lint warnings in `AnalyticsPage.tsx`) |
| End-to-end API check against Docker | 72 / 72 passing (upload → datasets → runs → compare → deletes, with real Groq calls) |
| Browser click-through against Docker | 22 / 22 passing (step guide and tracker, every page and main action, phone width) |
| Reproducibility | Run #18 repeated on Windows (#29) and in Docker on Linux (#30): identical chunks, order and metrics |

Tests use a separate database and are prevented from starting the real background worker, so they never change development data.

## 12. Running it

```powershell
cd C:\Users\hp\Desktop\RAGBench
copy .env.example .env      # then set GROQ_API_KEY and POSTGRES_PASSWORD
docker compose up -d --build
```

* Dashboard: <http://localhost:8080>
* API documentation: <http://localhost:8000/docs>

On Home, *Load the sample project* skips the first two steps. Typical workflow: upload a PDF → add chunk sets → create a dataset with evidence quotes and
verify it → create an experiment → start a sweep → compare runs in Results → download CSV or
generate a report. Local development without Docker is described in the [README](../README.md).

## 13. Results so far

On 15 questions (12 answerable, 3 unanswerable) about one research paper (Lewis et al. 2020):

* **Cross-encoder reranking was the only change that reliably helped**, mainly by putting the
  right chunk first: it improved MRR in all six controlled comparisons, beyond the noise in two of them.
* Answer correctness rose from 0.900 to 0.977 with reranking, but the question set is too small to
  confirm it.
* The two embedding models could not be told apart; larger chunks helped one model clearly.
* Repeating a run gave identical results on Windows and in Docker.

Full tables, confidence intervals and run ids: [research-report.md](research-report.md).

## 14. Limitations

* **Small dataset**: 15 questions about one paper. Results are provisional.
* **Labels verified by the AI assistant, not a person**: the dataset's description says so;
  scores should be confirmed after human review.
* **LLM judge**: answer scores come from another LLM and inherit its biases.
* **Hosted LLMs are not perfectly deterministic**; full runs repeat exactly only by replaying
  the cache.
* **One backend process**: runs execute in a single background thread; the setup is not built
  for multiple users or horizontal scaling.
* **Text PDFs only**: no OCR for scanned documents; tables and figures are read as plain text.
* **Free Groq tier**: request and token limits restrict how large full-mode experiments can be.
* **Dashboard gaps**: single search and single-question answers are API-only; retrieval-only
  run rows show chunk ids rather than chunk text.
