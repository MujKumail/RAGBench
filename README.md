# RAGBench

A research tool for measuring how the parts of a retrieval-augmented generation (RAG) pipeline
affect retrieval and answer quality. Upload PDFs, label questions with evidence passages, run
controlled experiments over embedding models, chunk sizes, reranking, prompts and LLMs, and
compare the runs question by question with confidence intervals.

![Analytics: paired comparison of two runs](docs/images/analytics.png)

> **Status:** a local research and learning project, tested on Windows 11 with Docker Desktop.
> It is not production software: there is no authentication, it runs one API process, and it
> has been used on one document and 15 questions so far.

## What it does

* **Ingestion**: text-based PDFs → cleaned page text → chunks with exact page and character
  offsets (several chunk sizes per document).
* **Retrieval**: sentence-transformers embeddings (`all-MiniLM-L6-v2`, `bge-small-en-v1.5`,
  pinned revisions), FAISS exact search, optional cross-encoder reranking.
* **Generation**: Groq-hosted LLM answers from retrieved chunks only, with `[S1]` citations, or
  declines with `INSUFFICIENT_CONTEXT`.
* **Ground truth**: questions labelled with evidence passages (page + exact quote), so one
  dataset works for every chunking. Versions are locked once used.
* **Metrics**: Precision@K, Recall@K, evidence recall@K, MRR; LLM-as-judge faithfulness, answer
  relevance, context relevance and correctness (a different, larger model than the generator);
  abstention accuracy.
* **Experiments**: single runs or factor sweeps executed in the background; every run stores its
  fully resolved configuration, model revisions, prompt hashes and package versions; cancel and
  resume; an LLM response cache makes repeated runs free and reproducible.
* **Analysis**: paired per-question differences with 95% bootstrap intervals, warnings when runs
  differ in more than one factor, CSV export and generated Markdown reports.

## Quick start with Docker

Needs Docker Desktop (about 3 GB of disk for images; first retrieval downloads ~300 MB of models).

```powershell
cd C:\path\to\RAGBench
Copy-Item .env.example .env
notepad .env        # set POSTGRES_PASSWORD; set GROQ_API_KEY for answers and judge metrics
docker compose up -d --build
docker compose ps   # wait until backend shows "(healthy)"
```

| What | Where |
|---|---|
| Dashboard | <http://localhost:8080> |
| API docs (Swagger) | <http://localhost:8000/docs> |
| PostgreSQL | `localhost:5432` (bound to this machine only) |

Stop with `docker compose down` (data is kept). `docker compose down -v` also deletes the
database and the downloaded models; uploaded PDFs and FAISS files stay in `data/documents` and
`vector_store`.

The Groq key is optional for retrieval-only work. Get one at <https://console.groq.com>, put it
in `.env` (never in the frontend, never in a commit) and recreate the backend:
`docker compose up -d backend`.

## Local development (without Docker for the app)

Requirements: Python 3.13, Node 22.12 or newer, Docker (for PostgreSQL only).

```powershell
# database
docker compose up -d postgres

# backend: http://localhost:8000
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
alembic upgrade head
uvicorn app.main:app --reload

# frontend: http://localhost:5173 (second terminal)
cd frontend
Copy-Item .env.example .env
npm install
npm run dev
```

Run either the Docker backend or a local uvicorn against the database, not both: each one owns
the experiment queue and marks the other's unfinished runs as interrupted when it starts.

## Typical workflow

1. **Documents**: upload a PDF; it is chunked at 400/80 characters (add other chunk sizes later).
2. **Datasets**: create a dataset (or import `data/datasets/rag_paper_v2.json` after uploading
   arXiv:2005.11401v4) and add questions. Copy evidence quotes from the document's page text;
   the server checks each one occurs exactly once on its page. Mark a question *verified* only
   after a person has checked it against the PDF.
3. **Experiments**: create an experiment on a dataset version and configure a run or a sweep.
   Retrieval-only runs make no LLM calls; full runs show an estimate of LLM requests first.
4. **Analytics**: compare runs. Read the interval, not just the mean: with a small dataset most
   differences are within noise, and the page says so.
5. **Report**: `cd backend; python -m app.reports.experiment_report <experiment id> --out ..\experiments\reports\exp.md`.

A five-minute walkthrough is in [docs/demo.md](docs/demo.md).

## Tests

```powershell
cd backend;  pytest -q                      # 246 tests; add -m "not models" to skip the 10 that load real models
cd frontend; npm test                       # 36 tests (Vitest, including a smoke test of every page)
cd frontend; npm run lint; npm run build    # oxlint and type-checked production build
```

Backend tests use a separate database (`POSTGRES_TEST_DB`, created by `docker/postgres/init`)
and roll back every test, so they never touch your data. Coverage: `pytest --cov=app`.

## Configuration

All settings are environment variables, read from `.env` (see [.env.example](.env.example) for
every option with comments). The most important:

| Variable | Purpose |
|---|---|
| `POSTGRES_*` | Database connection (also used by Docker Compose). |
| `GROQ_API_KEY` | Server-side only. Needed for answers and judge metrics. |
| `GROQ_MODEL`, `JUDGE_MODEL` | Generator and judge models. Model names change on Groq; set what is available. |
| `DEFAULT_RERANKER_MODEL` | Cross-encoder used when reranking without an explicit model. |
| `MAX_UPLOAD_MB` | Upload size limit (default 25). |
| `CORS_ORIGINS` | Origins allowed to call the API directly (the Vite dev server). |

## Documentation

* [Project overview](docs/project-overview.md): features, technologies, how it works, file-by-file map
* [Architecture and data flow](docs/architecture.md) (diagrams)
* [API overview](docs/api.md); the full, live reference is at `/docs` on the backend
* [Research report: what changes RAG quality on one paper](docs/research-report.md)
* [Demo walkthrough](docs/demo.md)
* Generated experiment reports: `experiments/reports/` (not committed; regenerate them)
* Experiment request bodies: `experiments/configs/`

## Project layout

```text
backend/
  app/            FastAPI app: api, services, ingestion, embeddings, retrieval, generation,
                  evaluation, experiments, reports, models, schemas, core
  alembic/        database migrations
  tests/          pytest suite (real PostgreSQL and FAISS; fake models and LLM)
frontend/
  src/            React + TypeScript: api, hooks, pages, components, lib, test
data/datasets/    evaluation datasets (JSON)
data/documents/   uploaded PDFs, stored as <sha256>.pdf (not committed)
vector_store/     FAISS indexes (not committed)
experiments/      experiment configs and generated reports
docker/           PostgreSQL init script
docs/             overview, architecture, API, research report, demo, screenshots
```

## Known limitations

* Text-based PDFs only (no OCR for scanned pages); tables are extracted as plain text.
* One API process with one background worker; runs execute one at a time.
* CPU inference: reranking adds about 0.3–0.5 s per query; first use of a model downloads it.
* Groq's free tier allows about 100 requests per day per model; a full run needs up to two
  requests per question (generation and judge). The cache makes repeats free.
* Hosted LLMs are not exactly deterministic; full runs repeat exactly only from the cache.
* The bundled dataset (`data/datasets/rag_paper_v2.json`, `rag-paper` v2) was verified by an AI assistant,
  not a person; treat results built on it as provisional until a human has reviewed the labels.

## License

[MIT](LICENSE) © 2026 Kumail Mujtaba
