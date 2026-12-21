# Demo walkthrough (about five minutes)

Uses the Docker stack (`docker compose up -d --build`, then <http://localhost:8080>) and the
paper *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (arXiv:2005.11401v4).
Steps 1–4 need no Groq key; step 5 does.

## 1. Overview

![Overview](images/overview.png)

The top line shows that the API and database are reachable. The four numbered steps are the
workflow: documents, ground truth, experiments, findings. *Ground truth* counts verified
questions: scores mean little until the labels behind them are checked.

## 2. Upload the paper

*Documents → Upload a PDF*: choose the file, keep chunk size 400 and overlap 80, *Upload*. The
document page shows the extracted text per page (this is what evidence quotes are copied from);
under *Chunk sets → Add chunk set* you can add 200/40 and 600/120 (experiments also add missing
chunk sets on their own).

## 3. Load the dataset

*Datasets → Import a JSON file → Dataset file*: choose `data/datasets/rag_paper_v2.json` (the verified version). Open it: 15 questions, each answerable
one with its evidence passages. Expand a question to see the quotes; the server has already
checked each one occurs exactly once on its page.

![Dataset](images/dataset.png)

## 4. Run a retrieval experiment (no LLM calls)

*Experiments → New experiment*: a name, the research question, and the dataset version. On the
experiment's page, *Configure runs*:

* *What to evaluate*: *Retrieval only (free, no LLM)*; keep the other settings.
* Under *Vary one setting (controlled experiment)* tick *Reranking (off and on)*.
* *Start 2 runs*. They queue and finish in well under a minute (the first waits for the models to
  download inside the container); the page updates while they run.

Open a run to see per-question retrieved chunks, which were relevant, and the scores before and
after reranking.

## 5. Full run with answers and the judge (needs `GROQ_API_KEY`)

Configure a single run with *What to evaluate*: *Retrieval, answers and judge*. The form shows the maximum number of LLM requests (two
per question). The run page then shows each answer with its citations, the judge's claim-by-claim
reasoning, and whether the model correctly declined the unanswerable questions.

![Run detail](images/run-detail.png)

## 6. Compare

*Analytics*: pick the experiment and a metric, tick the baseline run first, then the others.
The difference chart shows the mean per-question difference with its 95% interval; an interval
crossing the dashed line means this dataset cannot tell the runs apart. Every chart has *Show as
table*. If the runs differ in more than one setting, a warning says the difference cannot be
attributed to a single factor.

## 7. Export

*Download CSV* on a run page, or a Markdown report for the whole experiment:

```powershell
docker compose exec backend python -m app.reports.experiment_report 1
```
