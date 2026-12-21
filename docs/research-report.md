# What changes RAG quality on a single research paper? A small controlled study with RAGBench

*Snapshot of results computed on 2026-12-18. Numbers are copied from the generated reports in
`experiments/reports/` (regenerate with `python -m app.reports.experiment_report <id>`) and from
the API's paired comparisons; run ids are given so every figure can be traced.*

## Summary

On 15 questions about one paper, **cross-encoder reranking was the only change that reliably
improved retrieval**, and mainly by putting the right chunk first (MRR): it improved MRR in all
six controlled comparisons, by a margin larger than the noise in two of them. Answer
quality improved with reranking too (correctness 0.900 → 0.977), but the question set is too
small to confirm it. The two embedding models could not be told apart. Larger chunks helped one
model clearly and the other not clearly.

**These results are small-sample and provisional.** The dataset has 12 answerable and 3
unanswerable questions, and its labels were verified by the AI assistant at the project owner's
request, not by a human (see *Limitations*).

## Research questions

1. Does cross-encoder reranking improve retrieval, and does that carry through to answers?
2. Does the embedding model (all-MiniLM-L6-v2 vs bge-small-en-v1.5) matter?
3. How does chunk size (200 / 400 / 600 characters, 20% overlap) affect retrieval?

## Setup

| Item | Value |
|---|---|
| Corpus | Lewis et al. 2020, *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (arXiv:2005.11401v4), 19 pages |
| Dataset | `rag-paper` v2: 12 answerable questions (25 evidence passages) + 3 unanswerable |
| Embedding models | `sentence-transformers/all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5` (pinned revisions) |
| Search | FAISS exact inner product on normalised vectors, top K = 5 |
| Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` over 20 candidates |
| Generator | `openai/gpt-oss-20b` on Groq, temperature 0, prompt `rag_answer` v2 |
| Judge | `openai/gpt-oss-120b` on Groq, temperature 0, prompt `judge` v1, one call per answer |
| Statistics | Paired per-question differences; 95% bootstrap interval (2,000 resamples, seed 0) |
| Hardware | Windows 11 laptop, CPU only, Python 3.13.17, torch 2.16.0 |

Ground truth is labelled as evidence passages (page + exact quote), independent of chunking. A
chunk is relevant when it overlaps a passage by at least half of the shorter of the two.
*Evidence recall@K* (share of passages covered by the top K) is the fair metric for comparing
chunk sizes; *Recall@K* counts chunks and therefore depends on chunk size.

Experiments (configurations in `experiments/configs/`):

* **Experiment 2, retrieval-grid** (runs #15–#26): 2 embedding models × 3 chunkings × reranking
  off/on, retrieval only (no LLM calls).
* **Experiment 3, reranking-answer-quality** (runs #27–#28): bge-small, 400/80, top 5, reranking
  off/on, full pipeline (48 LLM requests in total: 25 for #27, 23 for #28, which also reused 3
  cached responses).
* **Experiment 4, reproducibility-check** (runs #29, #30): run #18's exact configuration repeated,
  once on Windows and once in the Linux Docker container.

## Results

### Retrieval grid (experiment 2)

| Run | Embedding | Chunks | Rerank | Evidence recall@5 | MRR |
|---|---|---|---|---:|---:|
| #15 | MiniLM | 200/40 | no | 0.479 | 0.458 |
| #16 | MiniLM | 200/40 | yes | 0.521 | 0.667 |
| #17 | MiniLM | 400/80 | no | 0.458 | 0.322 |
| #18 | MiniLM | 400/80 | yes | **0.708** | **0.836** |
| #19 | MiniLM | 600/120 | no | 0.604 | 0.535 |
| #20 | MiniLM | 600/120 | yes | 0.688 | 0.662 |
| #21 | bge-small | 200/40 | no | 0.458 | 0.403 |
| #22 | bge-small | 200/40 | yes | 0.479 | 0.583 |
| #23 | bge-small | 400/80 | no | 0.583 | 0.424 |
| #24 | bge-small | 400/80 | yes | 0.646 | 0.764 |
| #25 | bge-small | 600/120 | no | 0.667 | 0.628 |
| #26 | bge-small | 600/120 | yes | 0.646 | 0.646 |

n = 12 answerable questions per run. The best configuration on both metrics was MiniLM with
400/80 chunks and reranking (#18), but see the paired analysis before reading much into a
single cell.

### RQ1: reranking (one factor changed, all else equal)

| Pair (off → on) | Evidence recall@5 difference [95% interval] | MRR difference [95% interval] | MRR better / worse / tied |
|---|---|---|---:|
| MiniLM 200/40: #15 → #16 | +0.042 [−0.083, +0.167] | +0.208 [−0.021, +0.438] | 4 / 1 / 7 |
| MiniLM 400/80: #17 → #18 | **+0.250 [+0.104, +0.438]** | **+0.514 [+0.289, +0.729]** | 9 / 0 / 3 |
| MiniLM 600/120: #19 → #20 | +0.083 [−0.042, +0.271] | +0.128 [−0.043, +0.313] | 4 / 2 / 6 |
| bge 200/40: #21 → #22 | +0.021 [−0.104, +0.146] | +0.181 [−0.028, +0.417] | 4 / 1 / 7 |
| bge 400/80: #23 → #24 | +0.063 [−0.042, +0.188] | **+0.340 [+0.090, +0.590]** | 7 / 1 / 4 |
| bge 600/120: #25 → #26 | −0.021 [−0.063, +0.000] | +0.018 [−0.167, +0.217] | 2 / 3 / 7 |

Bold: the interval excludes zero. Reranking raised MRR in every pair, clearly so in two. Its
effect on *which* passages reach the top 5 (evidence recall) was smaller and clear in only one
pair. Reranking reorders the 20 FAISS candidates, so it can only help when the evidence is among
them: with 600-character chunks the candidates already contain most of it, and the gain shrinks.

**Answers (experiment 3, #27 → #28, bge-small 400/80):**

| Metric | Off (#27) | On (#28) | Difference [95% interval] | Better / worse / tied |
|---|---:|---:|---|---:|
| MRR | 0.424 | 0.764 | **+0.340 [+0.090, +0.590]** | 7 / 1 / 4 |
| Answer correctness | 0.900 (n=10) | 0.977 (n=11) | +0.075 [±0.000, +0.225] | 1 / 0 / 9 |
| Answer relevance | 0.950 (n=10) | 1.000 (n=11) | +0.050 [±0.000, +0.150] | 1 / 0 / 9 |
| Faithfulness | 1.000 (n=10) | 1.000 (n=11) | ±0.000 | 0 / 0 / 10 |
| Context relevance | 0.520 (n=10) | 0.509 (n=11) | +0.020 [−0.100, +0.120] | 4 / 2 / 4 |
| Abstention accuracy | 0.867 (n=15) | 0.933 (n=15) | +0.067 [±0.000, +0.200] | 1 / 0 / 14 |

Answer metrics only cover questions the model answered: without reranking it declined two
answerable questions (q02, q08), with reranking one (q08). All three unanswerable questions were
correctly declined in both runs. The direction favours reranking on every answer metric except
context relevance, but every interval includes zero: on 10 paired answers this is a lead, not a
finding. Faithfulness is at its ceiling (1.000) in both runs, so this judge and question set
cannot distinguish the two on it.

### RQ2: embedding model (MiniLM → bge-small, all else equal)

Across the six matched pairs, evidence recall@5 differences ranged from −0.063 to +0.125 and MRR
differences from −0.083 to +0.101; **no interval excluded zero**. On this data the two models
are indistinguishable. Without reranking bge-small was ahead at 400 and 600 characters; with
reranking MiniLM was ahead on both metrics in all three chunkings, but none of these gaps is
reliable.

### RQ3: chunk size (reranking off)

| Pair | Evidence recall@5 difference [95% interval] | MRR difference [95% interval] |
|---|---|---|
| MiniLM 200 → 600: #15 → #19 | +0.125 [−0.021, +0.271] | +0.076 [−0.146, +0.292] |
| bge 200 → 600: #21 → #25 | **+0.208 [+0.021, +0.417]** | **+0.225 [+0.014, +0.461]** |
| MiniLM 200 → 400: #15 → #17 | −0.021 [−0.125, +0.063] | −0.136 [−0.321, +0.017] |
| bge 200 → 400: #21 → #23 | +0.125 [±0.000, +0.292] | +0.021 [−0.083, +0.139] |

With five results returned, larger chunks cover more text, so more evidence passages fall inside
the top 5; this was clear for bge-small at 600 characters. The cost, which these metrics do not
show, is a longer prompt: the full pipeline sends up to 12,000 characters of context per question.

### Reproducibility

Run #29 repeated run #18's configuration on the next day in a new server process (Windows), and
run #30 repeated it in the Linux Docker image (Python 3.13.18, CPU build of torch 2.16.0): in both,
all 15 questions returned the same chunks in the same order with identical metrics, and the
configuration hash matched. (Raw similarity scores are not stored per run, so equality was
checked on chunk ids, order and metrics.) Full-pipeline runs depend on a hosted LLM, which is not exactly
deterministic even at temperature 0; RAGBench reproduces them by replaying its response cache
(a test checks that a repeated full run makes no new LLM calls and gets identical scores).

### Cost

* Retrieval without reranking: about 40 ms per question (embedding + FAISS).
* Cross-encoder reranking of 20 candidates: about 450 ms per question on this 4-core CPU
  (about 15 ms per candidate); it is the dominant latency in retrieval.
* Full pipeline: 2 LLM requests per answered question (generation + judge), 1 when the model
  declines. Experiment 3 used 28,662 prompt + completion tokens for run #27 and 27,080 for #28.

## Limitations and threats to validity

1. **Small sample.** 12 answerable questions give wide intervals; most differences of 0.05–0.1
   cannot be resolved. 38 metric comparisons are reported here, so one or two "clear" results
   could arise by chance; the reranking-MRR result is the only one that recurs across pairs.
2. **Labels not human-verified.** Dataset v2 was checked against the PDF's extracted text by the
   AI assistant, at the project owner's request, not by a person. Missing alternative evidence
   lowers retrieval scores (an earlier draft showed exactly this), so labels should be reviewed by
   a human before these numbers are cited anywhere.
3. **One document, one domain.** A single well-structured ML paper; scanned PDFs, tables and
   multi-document corpora are not covered.
4. **LLM judge.** One judge model and prompt, not calibrated against human ratings here. The
   ceiling on faithfulness suggests it is lenient or the questions are easy.
5. **Fixed K and candidate pool.** Top 5 and 20 reranking candidates only; other K values could
   change the conclusions, especially for chunk size.
6. **Hosted models change.** Groq model behaviour can change over time; cached responses keep
   past runs reproducible but new runs may differ.

## Conclusions

* Use reranking when the first result matters (e.g. a citation shown to a user): across the six
  matched pairs it moved the first relevant chunk up for 30 question pairs and down for 8 (34
  unchanged), at about 0.45 s extra per query on CPU.
* Do not choose between MiniLM and bge-small on this evidence; both are adequate here.
* Prefer 400–600-character chunks over 200 for this kind of document when K is small.
* Before drawing firmer conclusions: have a human verify the labels, add questions (at least
  40–50 answerable), and add a second document.

## How to reproduce

1. Start the stack (README, *Quick start*), upload `rag_paper.pdf` (arXiv:2005.11401v4) and import
   `data/datasets/rag_paper_v2.json`, the verified version the results use (dataset name
   `rag-paper`; `rag_paper_v1.json` is the unverified draft behind the provisional experiment 1).
2. Create each experiment and sweep with the request bodies in `experiments/configs/`, adjusting
   `dataset_id` and `document_ids` to your ids.
3. When the runs finish: `cd backend; python -m app.reports.experiment_report <experiment id>`.
