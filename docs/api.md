# RAGBench API

The backend serves interactive, always-current documentation generated from the code:

* Swagger UI: <http://localhost:8000/docs>
* ReDoc: <http://localhost:8000/redoc>
* OpenAPI schema: <http://localhost:8000/openapi.json>

This page is the overview: what each group of endpoints is for and how they fit together.
All paths start with `/api`. Request and response bodies are JSON unless noted.

## Conventions

* **Errors** always look like this (HTTP 4xx/5xx), and never contain stack traces or credentials:

  ```json
  { "error": { "code": "invalid_input", "message": "Quote not found on page 3", "details": [] } }
  ```

  Codes include `validation_error` and `invalid_input` (422), `not_found` (404), `conflict`
  (409, e.g. a locked dataset), `payload_too_large` (413), `unsupported_media_type` (415),
  `model_unavailable` (503), `llm_not_configured`, `llm_rate_limited`, `llm_request_rejected`,
  `llm_invalid_response` and `llm_error` (Groq problems), `http_error` (e.g. an unknown path) and
  `sample_unavailable` (502: the sample paper could not be downloaded or did not match) and
  `internal_error` (500).
* **Long work** (experiment runs) returns `202 Accepted` immediately; poll the run.
* **Responses** declare `charset=utf-8`, so PowerShell 5.1 shows non-ASCII text correctly.

## Health

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | API and database status. 503 when the database is unreachable. |

## Guidance

| Method | Path | Purpose |
|---|---|---|
| GET | `/workflow` | Counts behind the dashboard's step guide: documents, questions (newest version of each set), experiments, runs, the latest experiment with two finished runs to compare, and whether an LLM key is configured (a yes/no only; the key is never returned). |
| POST | `/sample` | Load the sample project: downloads arXiv:2005.11401v4 from a fixed URL, accepts it only if its SHA-256 matches, and imports `data/datasets/rag_paper_v2.json`. Reuses an existing copy of either, so it is safe to call again. |

## Documents and chunking

| Method | Path | Purpose |
|---|---|---|
| POST | `/documents/upload` | Multipart upload of a text-based PDF (`file`), with optional query parameters `chunk_size` and `chunk_overlap`. Checks extension, content type, PDF signature and size (`MAX_UPLOAD_MB`). 409 if the same file (SHA-256) exists. |
| GET | `/documents` | List documents with their chunk sets. |
| GET | `/documents/{id}` | One document. |
| DELETE | `/documents/{id}` | Delete the document, its chunks, its FAISS indexes and the stored file. |
| GET | `/documents/{id}/pages` | Cleaned text per page; use it to copy evidence quotes. |
| GET | `/documents/{id}/chunks` | Chunks of one chunk set (paginated), with page and character offsets. |
| POST | `/documents/{id}/chunk-sets` | Chunk the document with another size/overlap (idempotent). |

## Models, indexes and search

| Method | Path | Purpose |
|---|---|---|
| GET | `/models` | Supported embedding and reranker models, with pinned revisions and the default reranker. |
| POST | `/indexes` | Build (or reuse) the FAISS index for a document, chunking and embedding model. |
| GET | `/indexes` | List built indexes (optionally `?document_id=`). |
| POST | `/retrieval/search` | Semantic search over documents; builds missing chunk sets and indexes first. Optional reranking. |

```json
POST /api/retrieval/search
{ "query": "What retriever does RAG use?", "document_ids": [1],
  "embedding_model": "bge-small-en-v1.5", "chunk_size": 400, "chunk_overlap": 80,
  "top_k": 5, "rerank": true }
```

## Answers

| Method | Path | Purpose |
|---|---|---|
| GET | `/prompts` | Available prompt template versions and their hashes. |
| POST | `/rag/answer` | Retrieve, then answer with the Groq LLM using only the retrieved chunks, with `[S1]`-style citations. Returns `INSUFFICIENT_CONTEXT` when the sources do not contain the answer. One LLM request. |
| POST | `/rag/trace` | One question through every stage, for the *Try a question* page: chunk counts, every search candidate with its similarity, reranker score and final position, the answer key (when `question_id` names a dataset question), the exact prompt messages, the answer and, with `grade: true`, the judge's scores. Options: `generate` (default true), `grade` (default false; needs `generate`), `use_cache` (default true), plus the search and run settings (`top_k` ≤ 20, `candidate_k` ≤ 50, `llm_model`, `prompt_version`, `reasoning_effort`, `judge_model`, `judge_prompt_version`). At most two LLM requests; `llm_requests` in the response counts those actually sent (reused saved answers are free). |

## Evaluation datasets

| Method | Path | Purpose |
|---|---|---|
| GET / POST | `/datasets` | List / create a dataset (version 1). |
| GET / DELETE | `/datasets/{id}` | One dataset with its questions and evidence / delete it (refused while an experiment uses it). |
| POST | `/datasets/{id}/versions` | Copy into a new editable version (needed once a version is locked). |
| POST | `/datasets/{id}/questions` | Add a question. Each evidence quote must occur exactly once on its page. |
| POST | `/datasets/{id}/draft-questions` | The answer model (`GROQ_MODEL`) drafts up to `count` (1–5) questions from one page (`document_id`, `page_number`). Each evidence quote is checked against the page text; drafts whose quote fails, or that repeat an existing question, are returned in `rejected` with the reason. The rest are saved with `verified: false` and a note naming the model. One LLM request (none when the identical request was answered before). 409 for a locked dataset. |
| PUT / DELETE | `/questions/{id}` | Replace / delete a question. Set `verified: true` only after checking it against the PDF. |
| POST | `/datasets/import` | Import exported JSON. Documents are matched by SHA-256, so upload the PDFs first. All-or-nothing. |
| GET | `/datasets/{id}/export` | Export as JSON. |
| GET | `/datasets/{id}/relevant-chunks` | Which chunks count as relevant for each question under a given chunking. |

## One-off evaluation

| Method | Path | Purpose |
|---|---|---|
| POST | `/evaluation/retrieval` | Precision@K, Recall@K, evidence recall@K and MRR over a dataset. No LLM calls. |
| POST | `/evaluation/question` | Retrieve, generate and judge one question (2 LLM requests, 1 if the model declines). |

## Experiments

| Method | Path | Purpose |
|---|---|---|
| GET / POST | `/experiments` | List / create an experiment on one dataset version. |
| GET / DELETE | `/experiments/{id}` | One experiment with its runs / delete it (not while runs are active). |
| POST | `/experiments/{id}/runs` | Queue one run (`202`). The stored config has every setting resolved. |
| POST | `/experiments/{id}/sweep` | Queue one run per combination of factor levels (at most 24). See `experiments/configs/`. |
| GET | `/runs/{id}` | Status, progress, summary, configuration, environment snapshot. |
| GET | `/runs/{id}/results` | Per-question results (retrieved chunks, metrics, answer, judge details). |
| GET | `/runs/{id}/results.csv` | The same as CSV (UTF-8 with BOM for Excel; formula-like text neutralised). |
| POST | `/runs/{id}/cancel` | Cancel a queued run, or stop a running one after the current question. |
| POST | `/runs/{id}/resume` | Resume a failed, cancelled or interrupted run; finished questions are kept. |
| GET | `/runs/compare?run_ids=1&run_ids=2` | Compare 2–10 completed runs on the same dataset: per-metric means, paired differences against the first run with 95% bootstrap intervals, wins/losses/ties, and warnings when runs differ in more than one factor. |

### Example: a controlled sweep from PowerShell

```powershell
$api = "http://localhost:8000/api"
$exp = Invoke-RestMethod -Method Post -Uri "$api/experiments" -ContentType "application/json" `
  -Body '{"name": "rerank-test", "dataset_id": 3}'
$body = @'
{ "base": { "mode": "retrieval", "document_ids": [1], "top_k": 5 },
  "factors": [ { "name": "rerank", "levels": [ { "rerank": false }, { "rerank": true } ] } ] }
'@
$runs = Invoke-RestMethod -Method Post -Uri "$api/experiments/$($exp.id)/sweep" -ContentType "application/json" -Body $body
$runs | Select-Object id, label, status
# later
Invoke-RestMethod "$api/runs/compare?run_ids=$($runs[0].id)&run_ids=$($runs[1].id)"
```
