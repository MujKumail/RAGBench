# Demo walkthrough (about five minutes)

Uses the Docker stack (`docker compose up -d --build`, then <http://localhost:8080>) and the
paper *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (arXiv:2005.11401v4).
Steps 1–4 need no Groq key; step 5 does.

## 1. Home

![Home](images/home.png)

The top line shows that the API, the database and the LLM key are ready. *Your progress* lists
the five steps (add a document, write questions, set up an experiment, run it, read the result)
with where you stand and a button for the next one; every other page repeats this as a compact
tracker. On a fresh installation, *Load the sample project* fetches the paper and its 15 verified
questions in one step, which replaces steps 2 and 3 below.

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

To add a question yourself (on an editable dataset version), *Add question* opens the page text
under the form. Type a phrase into *Find the page that mentions…* to jump to the right page,
select the passage with the mouse, and click *Add as evidence* once it says *Found once on this
page*. Added passages are highlighted. With a Groq key, *Draft with AI* suggests questions from
a page; they are saved as unverified, tagged *AI draft*, and need checking like any other.

![Selecting evidence in the page text](images/evidence-picker.png)

## 4. Run a retrieval experiment (no LLM calls)

*Experiments → New experiment*: a name, the research question, and the dataset version. The
experiment's page asks *What do you want to find out?*:

* Keep *Does reranking help find the right passages?* (2 runs, free). The panel lists the two
  runs and what stays the same.
* *Start 2 runs*. They queue and finish in well under a minute (the first waits for the models to
  download inside the container). Each run says where it stands, for example "Waiting: runs go
  one at a time…" or "5 of 15 questions done, about 1 minute left".

*Choose every setting myself* opens the full form (any model, chunk size, top K, reranker,
prompt, and several settings varied at once).

![What do you want to find out?](images/goals.png)

Open a run to see per-question retrieved chunks, which were relevant, and the scores before and
after reranking.

## 5. Full run with answers and the judge (needs `GROQ_API_KEY`)

Configure a single run with *What to evaluate*: *Retrieval, answers and judge*. The form shows the maximum number of LLM requests (two
per question). The run page then shows each answer with its citations, the judge's claim-by-claim
reasoning, and whether the model correctly declined the unanswerable questions.

![Run detail](images/run-detail.png)

### Step by step

Open a question on the run page and click *See this question step by step*. *Try a question*
opens with that run's settings and shows the question going through each stage: the 20 closest
chunks, how reranking reordered them (and what it left out), the exact prompt, the answer with
clickable citations, and the judge's claims. Chunks that hold the answer are marked. Because the
run's answers are saved, this sends no new LLM requests.

![Reranking, step by step](images/try-rerank.png)

## 6. Compare

*Results*: pick the experiment and a measure, tick the baseline run first, then the others (or
*Compare all runs*). The page starts with a verdict in plain words, for example "#28 rerank is
better than #27 no rerank at 'Right passage near the top'", and a one-word verdict for every
measure. Under *Show statistical details*, the difference chart shows the mean per-question difference with its 95% interval; an interval
crossing the dashed line means this dataset cannot tell the runs apart. Every chart has *Show as
table*. If the runs differ in more than one setting, a warning says the difference cannot be
attributed to a single factor.

## 7. Export

*Download CSV* on a run page, or a Markdown report for the whole experiment:

```powershell
docker compose exec backend python -m app.reports.experiment_report 1
```
