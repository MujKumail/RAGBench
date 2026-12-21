import { useCallback, useEffect, useState } from 'react'
import type { FormEvent, ReactNode } from 'react'
import { Link, useSearchParams } from 'react-router'
import { getErrorMessage } from '../api/client'
import { getDataset, getModels, getRun, listDatasets, traceQuestion } from '../api/endpoints'
import type { Dataset, DatasetSummary, Trace, TraceChunk, TraceRequest } from '../api/types'
import { MetricName } from '../components/MetricName'
import {
  Button,
  Checkbox,
  ErrorNotice,
  Field,
  Icon,
  InfoTip,
  Notice,
  PageHeader,
  Panel,
  Select,
  Tag,
  TextArea,
} from '../components/ui'
import { useAction } from '../hooks/useAction'
import { useAsync } from '../hooks/useAsync'
import { useWorkflow } from '../hooks/useWorkflow'
import { CHUNKINGS, ms, score, shortModel } from '../lib/format'
import { droppedByRerank, finalChunks, movement, ordinal, splitCitations } from '../lib/trace'

const TOP_K_CHOICES = [1, 3, 5, 8, 10]

interface FormState {
  question: string
  /** Set when the question was picked from a dataset (cleared when the text is edited). */
  questionId: number | null
  datasetId: number | null
  embeddingModel: string // '' means the first model in the catalogue
  chunk: { chunk_size: number; chunk_overlap: number }
  topK: number
  rerank: boolean
  generate: boolean
  grade: boolean
  useCache: boolean
}

const INITIAL: FormState = {
  question: '',
  questionId: null,
  datasetId: null,
  embeddingModel: '',
  chunk: { chunk_size: 400, chunk_overlap: 80 },
  topK: 5,
  rerank: true,
  generate: true,
  grade: false,
  useCache: true,
}

/** Settings a run had that the form does not show; sent as they are. */
interface FromRun {
  id: number
  label: string
  extra: Pick<
    TraceRequest,
    | 'reranker_model' | 'candidate_k' | 'llm_model' | 'prompt_version' | 'document_ids'
    | 'reasoning_effort' | 'judge_model' | 'judge_prompt_version'
  >
}

/** Datasets keep every version; offer only the newest of each name. */
function newestVersions(all: DatasetSummary[]): DatasetSummary[] {
  const newest = new Map<string, DatasetSummary>()
  for (const d of all) if ((newest.get(d.name)?.version ?? 0) < d.version) newest.set(d.name, d)
  return [...newest.values()].sort((a, b) => a.name.localeCompare(b.name))
}

const chunkKey = (c: { chunk_size: number; chunk_overlap: number }) => `${c.chunk_size}/${c.chunk_overlap}`

// ---- the page ---------------------------------------------------------------------------

export function TryPage() {
  const [params] = useSearchParams()
  const workflow = useWorkflow()
  const llmReady = workflow.data?.llm_configured ?? false
  const models = useAsync(getModels)
  const datasets = useAsync(listDatasets)

  const [form, setForm] = useState<FormState>(INITIAL)
  const [fromRun, setFromRun] = useState<FromRun | null>(null)
  const [prefillError, setPrefillError] = useState<string | null>(null)
  const [result, setResult] = useState<Trace | null>(null)
  const update = (patch: Partial<FormState>) => setForm((f) => ({ ...f, ...patch }))

  const loadDataset = useCallback(
    () => (form.datasetId ? getDataset(form.datasetId) : Promise.resolve(null as Dataset | null)),
    [form.datasetId],
  )
  const dataset = useAsync(loadDataset)

  // "See step by step" on a run's results: copy that run's settings and question.
  const runId = Number(params.get('run')) || null
  const questionParam = Number(params.get('question')) || null
  useEffect(() => {
    if (!runId) return
    let cancelled = false
    ;(async () => {
      const run = await getRun(runId)
      const ds = await getDataset(run.environment.dataset.id)
      if (cancelled) return
      const q = ds.questions.find((x) => x.id === questionParam)
      const c = run.config
      setForm((f) => ({
        ...f,
        question: q?.question ?? f.question,
        questionId: q?.id ?? null,
        datasetId: ds.id,
        embeddingModel: c.embedding_model,
        chunk: { chunk_size: c.chunk_size, chunk_overlap: c.chunk_overlap },
        topK: c.top_k,
        rerank: c.rerank,
        generate: c.mode === 'full',
        grade: c.mode === 'full',
        useCache: true,
      }))
      setFromRun({
        id: run.id,
        label: run.label,
        extra: {
          reranker_model: c.reranker_model,
          candidate_k: c.candidate_k,
          llm_model: c.llm_model,
          prompt_version: c.prompt_version,
          document_ids: c.document_ids,
          reasoning_effort: c.reasoning_effort,
          judge_model: c.judge_model,
          judge_prompt_version: c.judge_prompt_version,
        },
      })
    })().catch((err: unknown) => {
      if (!cancelled) setPrefillError(getErrorMessage(err))
    })
    return () => {
      cancelled = true
    }
  }, [runId, questionParam])

  const trace = useAction(traceQuestion)
  const generate = form.generate && llmReady
  const grade = form.grade && generate
  const requests = Number(generate) + Number(grade)
  const embedding = form.embeddingModel || models.data?.embedding_models[0]?.key || ''

  const chunkOptions = CHUNKINGS.some((c) => chunkKey(c) === chunkKey(form.chunk)) ? CHUNKINGS : [...CHUNKINGS, form.chunk]
  const topKOptions = TOP_K_CHOICES.includes(form.topK) ? TOP_K_CHOICES : [...TOP_K_CHOICES, form.topK].sort((a, b) => a - b)

  async function submit(e: FormEvent) {
    e.preventDefault()
    const body: TraceRequest = {
      ...(fromRun?.extra ?? {}),
      question: form.question,
      question_id: form.questionId,
      embedding_model: embedding,
      ...form.chunk,
      top_k: form.topK,
      rerank: form.rerank,
      generate,
      grade,
      use_cache: form.useCache,
    }
    const r = await trace.run(body)
    if (r) setResult(r)
  }

  const noDocuments = workflow.data?.documents === 0

  return (
    <>
      <PageHeader
        title="Try a question"
        description="Follow one question through the whole pipeline and see what each stage did with it: which passages were found, how they were reordered, the exact prompt the model saw, its answer and its grade."
      />

      {noDocuments && (
        <div className="mb-6">
          <Notice tone="info">
            There is nothing to search yet. <Link to="/documents" className="text-link hover:underline">Upload a PDF</Link>{' '}
            or load the sample project from <Link to="/" className="text-link hover:underline">Home</Link> first.
          </Notice>
        </div>
      )}

      <Panel className="mb-8">
        <form onSubmit={submit} className="space-y-5">
          {fromRun && (
            <Notice
              tone="info"
              action={
                <button type="button" onClick={() => setFromRun(null)} className="text-sm font-medium text-link hover:underline">
                  Use defaults instead
                </button>
              }
            >
              Settings copied from run <Link to={`/runs/${fromRun.id}`} className="font-medium text-link hover:underline">{fromRun.label}</Link>,
              so you see exactly what that run did with this question.
            </Notice>
          )}
          {prefillError && <ErrorNotice message={`Could not copy the run’s settings: ${prefillError}`} />}

          <Field label="Question">
            <TextArea
              rows={2}
              maxLength={2000}
              value={form.question}
              placeholder="e.g. What retriever does RAG use?"
              onChange={(e) => update({ question: e.target.value, questionId: null })}
            />
          </Field>

          <div className="grid gap-4 sm:grid-cols-2">
            <Field label="Or pick one from a dataset" hint="A dataset question also shows its answer key: which passages hold the answer.">
              <Select
                value={form.datasetId ?? ''}
                onChange={(e) => update({ datasetId: Number(e.target.value) || null, questionId: null })}
              >
                <option value="">No dataset</option>
                {datasets.data && newestVersions(datasets.data).map((d) => (
                  <option key={d.id} value={d.id}>{d.name} (version {d.version})</option>
                ))}
              </Select>
            </Field>
            <Field label="Dataset question">
              <Select
                disabled={!dataset.data}
                value={form.questionId ?? ''}
                onChange={(e) => {
                  const q = dataset.data?.questions.find((x) => x.id === Number(e.target.value))
                  update(q ? { question: q.question, questionId: q.id } : { questionId: null })
                }}
              >
                <option value="">{dataset.data ? 'Choose a question' : 'Pick a dataset first'}</option>
                {dataset.data?.questions.map((q) => (
                  <option key={q.id} value={q.id}>
                    {q.question_key}: {q.question.length > 70 ? `${q.question.slice(0, 70)}…` : q.question}
                  </option>
                ))}
              </Select>
            </Field>
          </div>

          <fieldset className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <legend className="sr-only">Pipeline settings</legend>
            <Field label="Embedding model">
              <Select value={embedding} onChange={(e) => update({ embeddingModel: e.target.value })}>
                {models.data?.embedding_models.map((m) => <option key={m.key} value={m.key}>{m.key}</option>)}
              </Select>
            </Field>
            <Field label="Chunk size / overlap" hint="In characters.">
              <Select
                value={chunkKey(form.chunk)}
                onChange={(e) => update({ chunk: chunkOptions.find((c) => chunkKey(c) === e.target.value)! })}
              >
                {chunkOptions.map((c) => <option key={chunkKey(c)} value={chunkKey(c)}>{c.chunk_size} / {c.chunk_overlap}</option>)}
              </Select>
            </Field>
            <Field label="Chunks given to the model">
              <Select value={form.topK} onChange={(e) => update({ topK: Number(e.target.value) })}>
                {topKOptions.map((k) => <option key={k} value={k}>{k}</option>)}
              </Select>
            </Field>
            <div className="flex items-end pb-1">
              <Checkbox
                label="Rerank the results"
                hint="A second model reorders what the search found."
                checked={form.rerank}
                onChange={(e) => update({ rerank: e.target.checked })}
              />
            </div>
          </fieldset>

          <fieldset className="space-y-2">
            <legend className="mb-1 text-sm font-medium text-ink">Answer</legend>
            {!llmReady && workflow.data && (
              <p className="text-sm text-muted">
                No LLM key is set on the server, so only the search stages can run. Set GROQ_API_KEY to see answers.
              </p>
            )}
            <div className="flex flex-wrap gap-x-8 gap-y-2">
              <Checkbox
                label="Write an answer"
                hint="1 LLM request"
                disabled={!llmReady}
                checked={generate}
                onChange={(e) => update({ generate: e.target.checked })}
              />
              <Checkbox
                label="Grade the answer"
                hint="1 more LLM request, to the judge model"
                disabled={!generate}
                checked={grade}
                onChange={(e) => update({ grade: e.target.checked })}
              />
              <Checkbox
                label="Reuse saved answers"
                hint="Free when this exact request was answered before"
                disabled={!generate}
                checked={form.useCache}
                onChange={(e) => update({ useCache: e.target.checked })}
              />
            </div>
          </fieldset>

          <div className="flex flex-wrap items-center gap-4">
            <Button type="submit" variant="primary" pending={trace.pending} disabled={!form.question.trim() || noDocuments}>
              Run this question
            </Button>
            <span className="text-sm text-muted">
              {requests === 0
                ? 'No LLM requests: search and reranking run on this machine.'
                : `Sends up to ${requests} LLM request${requests > 1 ? 's' : ''}${form.useCache ? '; saved answers are reused for free' : ''}.`}
            </span>
          </div>
          {trace.error && <ErrorNotice message={trace.error} />}
        </form>
      </Panel>

      <div aria-busy={trace.pending} className={trace.pending ? 'opacity-60 transition-opacity' : undefined}>
        <PipelineStrip trace={result} />
        {result && <TraceView trace={result} />}
      </div>
    </>
  )
}

// ---- the stages strip -------------------------------------------------------------------

interface StageInfo {
  id: string
  title: string
  /** What the stage does, shown before anything has run. */
  about: string
  /** What it did this time; null when it did not run. */
  summary: (t: Trace) => string | null
}

const STAGES: StageInfo[] = [
  {
    id: 'split',
    title: 'Split',
    about: 'Cut the documents into chunks',
    summary: (t) => `${t.split.chunk_count} chunks`,
  },
  {
    id: 'search',
    title: 'Search',
    about: 'Find the chunks closest in meaning',
    summary: (t) => `${t.search.candidates.length} closest chunks`,
  },
  {
    id: 'rerank',
    title: 'Rerank',
    about: 'Reorder them with a second model',
    summary: (t) => {
      if (!t.rerank) return null
      const moved = finalChunks(t.search.candidates).filter((c) => movement(c)?.kind !== 'same').length
      return `${moved} of ${t.search.top_k} changed place`
    },
  },
  {
    id: 'prompt',
    title: 'Prompt',
    about: 'Put the best chunks into the prompt',
    summary: (t) => (t.prompt ? `${t.prompt.sources.length} sources` : null),
  },
  {
    id: 'answer',
    title: 'Answer',
    about: 'The model answers from those sources',
    summary: (t) => {
      const a = t.answer
      if (!a) return null
      if (a.insufficient_context) return 'Said it can’t answer'
      if (!a.cited_numbers.length) return 'No sources cited'
      const label = (n: number) => a.source_label.replace('{n}', String(n))
      return `Cites ${a.cited_numbers.map(label).join(', ')}`
    },
  },
  {
    id: 'grade',
    title: 'Grade',
    about: 'A judge model scores the answer',
    summary: (t) => (t.grade ? (t.grade.error ? 'Judge failed' : `Sticks to sources: ${score(t.grade.faithfulness, 2)}`) : null),
  },
]

function StageNumber({ n, muted = false }: { n: number; muted?: boolean }) {
  return (
    <span
      aria-hidden
      className={`inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-xs font-semibold tabular ${
        muted ? 'border border-dashed border-rule-strong text-muted' : 'bg-primary text-primary-ink'
      }`}
    >
      {n}
    </span>
  )
}

/** The six stages in order; once a question has run, each shows what it did and links to its details. */
function PipelineStrip({ trace }: { trace: Trace | null }) {
  return (
    <nav aria-label="Pipeline stages" className="mb-8">
      <ol className="grid grid-cols-2 overflow-hidden rounded-lg border border-rule bg-surface sm:grid-cols-3 lg:grid-cols-6">
        {STAGES.map((s, i) => {
          const summary = trace ? s.summary(trace) : null
          const skipped = trace !== null && summary === null
          const body = (
            <>
              <span className="flex items-center gap-2 text-sm font-semibold text-ink">
                <StageNumber n={i + 1} muted={skipped || !trace} />
                {s.title}
              </span>
              <span className={`mt-1.5 block text-xs ${skipped ? 'text-muted italic' : trace ? 'text-ink' : 'text-muted'}`}>
                {skipped ? 'Skipped' : summary ?? s.about}
              </span>
            </>
          )
          return (
            <li key={s.id} className="relative border-rule [&:not(:last-child)]:border-r max-lg:border-b">
              {trace && !skipped ? (
                <a href={`#stage-${s.id}`} className="block h-full px-3.5 py-3 hover:bg-surface-2">{body}</a>
              ) : (
                <div className="h-full px-3.5 py-3">{body}</div>
              )}
            </li>
          )
        })}
      </ol>
    </nav>
  )
}

// ---- the stage details ------------------------------------------------------------------

function Stage({
  n,
  id,
  title,
  explanation,
  aside,
  children,
}: {
  n: number
  id: string
  title: string
  explanation: ReactNode
  aside?: ReactNode
  children?: ReactNode
}) {
  return (
    <section id={`stage-${id}`} aria-labelledby={`stage-${id}-title`} className="mb-10 scroll-mt-6">
      <div className="mb-3 flex flex-wrap items-start justify-between gap-3 border-b border-rule pb-2">
        <div className="flex min-w-0 gap-3">
          <StageNumber n={n} />
          <div className="min-w-0">
            <h2 id={`stage-${id}-title`} className="text-lg leading-6 font-semibold text-ink">{title}</h2>
            <p className="mt-0.5 max-w-[75ch] text-sm text-muted">{explanation}</p>
          </div>
        </div>
        {aside && <div className="text-sm text-muted">{aside}</div>}
      </div>
      {children}
    </section>
  )
}

function SkippedStage({ n, id, title, why }: { n: number; id: string; title: string; why: string }) {
  return (
    <section id={`stage-${id}`} className="mb-6 flex items-start gap-3 border-b border-rule pb-4">
      <StageNumber n={n} muted />
      <div>
        <h2 className="text-lg leading-6 font-semibold text-muted">{title}</h2>
        <p className="mt-0.5 text-sm text-muted">{why}</p>
      </div>
    </section>
  )
}

function EvidenceTag({ chunk }: { chunk: TraceChunk }) {
  if (chunk.relevant === null) return null
  return chunk.relevant ? (
    <Tag tone="good"><Icon name="check" className="h-3 w-3" />Holds the answer</Tag>
  ) : null
}

/** One chunk: where it comes from, its scores, and its text (first lines until expanded). */
function ChunkCard({ chunk, lead, badges }: { chunk: TraceChunk; lead: ReactNode; badges?: ReactNode }) {
  const [open, setOpen] = useState(false)
  return (
    <li className={`rounded-md border bg-surface px-3.5 py-3 ${chunk.relevant ? 'border-good/60' : 'border-rule'}`}>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm">
        <span className="font-semibold text-ink tabular">{lead}</span>
        <span className="text-muted">Page {chunk.page_number}, {chunk.filename}</span>
        <span className="ml-auto flex flex-wrap items-center gap-2">{badges}<EvidenceTag chunk={chunk} /></span>
      </div>
      <p className={`mt-1.5 max-w-[90ch] text-sm whitespace-pre-wrap text-ink ${open ? '' : 'line-clamp-3'}`}>{chunk.content}</p>
      <button type="button" onClick={() => setOpen(!open)} aria-expanded={open} className="mt-1 text-xs font-medium text-link hover:underline">
        {open ? 'Show less' : 'Show the whole chunk'}
      </button>
    </li>
  )
}

const Similarity = ({ value }: { value: number }) => (
  <span className="text-xs text-muted tabular">similarity {value.toFixed(3)}</span>
)

function TraceView({ trace: t }: { trace: Trace }) {
  const topK = t.search.top_k
  const kept = finalChunks(t.search.candidates)
  const dropped = droppedByRerank(t.search.candidates, topK)
  const key = t.answer_key

  return (
    <>
      {t.notes.map((note) => (
        <div key={note} className="mb-4"><Notice tone="info">{note}</Notice></div>
      ))}

      {key && <AnswerKeyPanel answerKey={key} />}

      <Stage
        n={1}
        id="split"
        title="Split"
        explanation={`Each document is cut into overlapping chunks of about ${t.split.chunk_size} characters (${t.split.chunk_overlap} shared with the next one). Each chunk is then turned into a list of ${t.split.dimensions} numbers that captures its meaning, by the ${t.split.embedding_model} model.`}
        aside={t.split.indexes_built > 0 ? 'Built just now' : 'Reused from earlier'}
      >
        <ul className="space-y-1 text-sm">
          {t.split.documents.map((d) => (
            <li key={d.id}>
              <Link to={`/documents/${d.id}`} className="font-medium text-link hover:underline">{d.filename}</Link>
              <span className="text-muted">: {d.page_count} pages became {d.chunk_count} chunks</span>
            </li>
          ))}
        </ul>
      </Stage>

      <Stage
        n={2}
        id="search"
        title="Search"
        explanation={`The question is turned into numbers the same way, and the ${t.search.candidates.length} chunks whose numbers are closest (highest similarity) come back, best first.`}
        aside={`${ms(t.search.embed_ms + t.search.search_ms)}`}
      >
        <SearchList candidates={t.search.candidates} topK={topK} reranked={t.rerank !== null} />
      </Stage>

      {t.rerank ? (
        <Stage
          n={3}
          id="rerank"
          title="Rerank"
          explanation={`A second, slower model (${shortModel(t.rerank.reranker_model)}) reads the question together with each of the ${t.search.candidates.length} chunks and scores how well it answers it. The ${topK} highest scores go to the model.`}
          aside={ms(t.rerank.rerank_ms)}
        >
          <ol className="space-y-2">
            {kept.map((c) => (
              <ChunkCard
                key={c.chunk_id}
                chunk={c}
                lead={ordinal(c.final_rank!)}
                badges={<><MovementBadge chunk={c} /><span className="text-xs text-muted tabular">score {score(c.rerank_score, 2)}</span></>}
              />
            ))}
          </ol>
          {dropped.length > 0 && (
            <details className="mt-4 text-sm">
              <summary className="cursor-pointer font-medium text-ink">
                {dropped.length} chunk{dropped.length > 1 ? 's' : ''} the search ranked in its top {topK} but reranking left out
                {dropped.some((c) => c.relevant) && <span className="ml-2 font-normal text-critical-ink">including answer evidence</span>}
              </summary>
              <ol className="mt-2 space-y-2">
                {dropped.map((c) => (
                  <ChunkCard
                    key={c.chunk_id}
                    chunk={c}
                    lead={`Was ${ordinal(c.search_rank)}`}
                    badges={<span className="text-xs text-muted tabular">score {score(c.rerank_score, 2)}</span>}
                  />
                ))}
              </ol>
            </details>
          )}
        </Stage>
      ) : (
        <SkippedStage n={3} id="rerank" title="Rerank" why={`Reranking was off, so the search’s top ${topK} went straight into the prompt.`} />
      )}

      {t.prompt ? (
        <Stage
          n={4}
          id="prompt"
          title="Prompt"
          explanation="The chosen chunks are numbered as sources and placed in the prompt with the question. The instructions tell the model to answer only from them, cite them, and say so when they don’t contain the answer."
          aside={`Template ${t.prompt.version}`}
        >
          <ul className="grid gap-1 text-sm sm:grid-cols-2">
            {t.prompt.sources.map((s) => (
              <li key={s.number}>
                <span className="font-semibold text-ink tabular">{s.label}</span>
                <span className="text-muted"> is page {s.page_number}, {s.filename}</span>
              </li>
            ))}
          </ul>
          {t.prompt.context_truncated && (
            <div className="mt-3"><Notice tone="warning">Some chunks did not fit in the prompt’s size limit and were left out.</Notice></div>
          )}
          <details className="mt-4 rounded-lg border border-rule bg-surface p-4 text-sm">
            <summary className="cursor-pointer font-medium">Show the exact prompt the model received</summary>
            <div className="mt-3 space-y-3">
              {t.prompt.messages.map((m, i) => (
                <div key={i}>
                  <p className="mb-1 text-xs font-medium text-muted">{m.role === 'system' ? 'Instructions (system message)' : 'Question and sources (user message)'}</p>
                  <pre className="max-h-96 overflow-auto rounded bg-surface-2 p-3 text-xs whitespace-pre-wrap">{m.content}</pre>
                </div>
              ))}
              <p className="text-xs text-muted">Template fingerprint {t.prompt.sha256.slice(0, 12)}</p>
            </div>
          </details>
        </Stage>
      ) : (
        <SkippedStage
          n={4}
          id="prompt"
          title="Prompt"
          why={t.answer ? 'No chunks were found, so the model was not asked.' : 'Answer writing was off, so no prompt was built.'}
        />
      )}

      {t.answer && t.answer.llm_called ? (
        <AnswerStage trace={t} />
      ) : (
        <SkippedStage n={5} id="answer" title="Answer" why={t.answer ? 'No chunks were found, so the model was not asked.' : 'Answer writing was off.'} />
      )}

      {t.grade ? (
        <GradeStage grade={t.grade} />
      ) : (
        <SkippedStage
          n={6}
          id="grade"
          title="Grade"
          why={t.answer?.insufficient_context ? 'Not graded: the model said it could not answer.' : 'Grading was off.'}
        />
      )}

      <p className="text-sm text-muted">
        Finished in {ms(t.total_ms)}. LLM requests sent: {t.llm_requests}
        {t.answer?.cached || t.grade?.cached ? ' (saved answers were reused)' : ''}.
      </p>
    </>
  )
}

/** The search's top K in full; the remaining candidates (what reranking chooses from) folded away. */
function SearchList({ candidates, topK, reranked }: { candidates: TraceChunk[]; topK: number; reranked: boolean }) {
  const top = candidates.filter((c) => c.search_rank <= topK)
  const rest = candidates.filter((c) => c.search_rank > topK)
  const card = (c: TraceChunk) => (
    <ChunkCard
      key={c.chunk_id}
      chunk={c}
      lead={ordinal(c.search_rank)}
      badges={
        <>
          <Similarity value={c.similarity} />
          {!reranked && c.final_rank !== null && <Tag>Given to the model</Tag>}
        </>
      }
    />
  )
  return (
    <>
      <ol className="space-y-2">{top.map(card)}</ol>
      {rest.length > 0 && (
        <details className="mt-4 text-sm">
          <summary className="cursor-pointer font-medium text-ink">
            {reranked
              ? `The other ${rest.length} candidates, which reranking also considered`
              : `The next ${rest.length} closest chunks (not given to the model)`}
            {rest.some((c) => c.relevant) && <span className="ml-2 font-normal text-good-ink">including answer evidence</span>}
          </summary>
          <ol className="mt-2 space-y-2">{rest.map(card)}</ol>
        </details>
      )}
      {reranked && (
        <p className="mt-3 text-sm text-muted">
          Without reranking, the {top.length} chunks above would go to the model.
        </p>
      )}
    </>
  )
}

function MovementBadge({ chunk }: { chunk: TraceChunk }) {
  const m = movement(chunk)
  if (!m) return null
  if (m.kind === 'same') return <span className="text-xs text-muted">Same place</span>
  return (
    <span className={`text-xs font-medium ${m.kind === 'up' ? 'text-good-ink' : 'text-warning-ink'}`}>
      {m.kind === 'up' ? '↑' : '↓'} from {ordinal(chunk.search_rank)}
    </span>
  )
}

function AnswerKeyPanel({ answerKey: k }: { answerKey: NonNullable<Trace['answer_key']> }) {
  return (
    <Panel className="mb-10">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-lg font-semibold text-ink">Answer key for {k.question_key}</h2>
        {!k.verified && <Tag tone="warning">Not checked by a person yet</Tag>}
      </div>
      {k.answerable ? (
        <div className="mt-3 grid gap-4 text-sm lg:grid-cols-[3fr_2fr]">
          <div className="space-y-2">
            {k.reference_answer && (
              <p><span className="text-muted">Expected answer: </span>{k.reference_answer}</p>
            )}
            <p className="text-muted">The passages that hold the answer:</p>
            <ul className="space-y-1.5">
              {k.evidence.map((e, i) => (
                <li key={i} className="border-l-2 border-good pl-3">
                  <span className="text-muted">Page {e.page_number}: </span>“{e.quote}”
                </li>
              ))}
            </ul>
          </div>
          <dl className="space-y-2">
            {['evidence_recall_at_k', 'reciprocal_rank'].map((m) => (
              <div key={m} className="flex items-baseline justify-between gap-3 border-b border-rule pb-1">
                <dt><MetricName metric={m} /></dt>
                <dd className="font-semibold tabular">{score(k.scores[m], 2)}</dd>
              </div>
            ))}
            <p className="text-xs text-muted">For this question, with these settings. Chunks that hold the answer are marked below.</p>
          </dl>
        </div>
      ) : (
        <p className="mt-2 text-sm text-muted">
          This question has no answer in the documents. The right response is for the model to say it can’t answer.
        </p>
      )}
    </Panel>
  )
}

function AnswerStage({ trace: t }: { trace: Trace }) {
  const a = t.answer!
  const sources = t.prompt?.sources ?? []
  const [shown, setShown] = useState<number | null>(null)
  const label = (n: number) => a.source_label.replace('{n}', String(n))
  const shownChunk = shown === null ? undefined : t.search.candidates.find((c) => c.chunk_id === sources.find((s) => s.number === shown)?.chunk_id)
  const key = t.answer_key

  return (
    <Stage
      n={5}
      id="answer"
      title="Answer"
      explanation="The model’s reply. Select a citation to see the source it points to."
      aside={`${shortModel(a.model)}, ${a.cached ? 'reused a saved answer' : ms(a.latency_ms)}`}
    >
      {a.insufficient_context ? (
        <div className="space-y-3">
          <Notice tone="info">The model said the sources do not contain the answer.</Notice>
          {key && (
            <p className="text-sm">
              {key.answerable
                ? 'But this question does have an answer in the documents, so the search probably missed the passages that hold it. Check the Search stage for chunks marked “Holds the answer”.'
                : 'That is the right response: this question has no answer in the documents.'}
            </p>
          )}
          <p className="text-sm text-muted whitespace-pre-wrap">{a.text}</p>
        </div>
      ) : (
        <>
          {key && !key.answerable && (
            <div className="mb-3">
              <Notice tone="warning">This question has no answer in the documents, but the model answered anyway.</Notice>
            </div>
          )}
          <p className="max-w-[75ch] text-[0.9375rem] leading-7 whitespace-pre-wrap text-ink">
            {splitCitations(a.text, a.source_label).map((part, i) =>
              'text' in part ? (
                <span key={i}>{part.text}</span>
              ) : (
                <span key={i} className="whitespace-nowrap">
                  [{part.numbers.map((n, j) => (
                    <span key={n}>
                      {j > 0 && ', '}
                      <button
                        type="button"
                        aria-pressed={shown === n}
                        onClick={() => setShown(shown === n ? null : n)}
                        className={`rounded px-0.5 font-semibold tabular ${
                          a.invalid_citation_numbers.includes(n) ? 'text-critical-ink line-through' : 'text-link hover:underline'
                        } ${shown === n ? 'bg-info-wash' : ''}`}
                      >
                        {label(n)}
                      </button>
                    </span>
                  ))}]
                </span>
              ),
            )}
          </p>
          {a.invalid_citation_numbers.length > 0 && (
            <p className="mt-2 text-sm text-critical-ink">
              Cites {a.invalid_citation_numbers.map(label).join(', ')}, which {a.invalid_citation_numbers.length > 1 ? 'were' : 'was'} not among its sources.
            </p>
          )}
          {shown !== null && (
            <div className="mt-4">
              {shownChunk ? (
                <ol>
                  <ChunkCard chunk={shownChunk} lead={label(shown)} />
                </ol>
              ) : (
                <p className="text-sm text-muted">{label(shown)} was not one of the sources given to the model.</p>
              )}
            </div>
          )}
          {a.cited_numbers.length === 0 && (
            <p className="mt-2 text-sm text-warning-ink">The answer cites no sources, so it can’t be checked against them.</p>
          )}
        </>
      )}
      {(a.prompt_tokens !== null || a.completion_tokens !== null) && (
        <p className="mt-3 text-xs text-muted tabular">
          {a.prompt_tokens?.toLocaleString() ?? '–'} tokens sent, {a.completion_tokens?.toLocaleString() ?? '–'} received
        </p>
      )}
    </Stage>
  )
}

const GRADE_METRICS = ['faithfulness', 'answer_correctness', 'answer_relevance', 'context_relevance'] as const

function GradeStage({ grade: g }: { grade: NonNullable<Trace['grade']> }) {
  return (
    <Stage
      n={6}
      id="grade"
      title="Grade"
      explanation="A larger judge model breaks the answer into claims, checks each against the sources, and scores the answer from 0 to 1."
      aside={`${shortModel(g.model)}${g.cached ? ', reused a saved grade' : ''}`}
    >
      {g.error ? (
        <ErrorNotice message={`The judge’s reply could not be used: ${g.error}`} />
      ) : (
        <div className="grid gap-6 text-sm lg:grid-cols-[2fr_3fr]">
          <dl className="space-y-2">
            {GRADE_METRICS.map((m) => (
              <div key={m} className="flex items-baseline justify-between gap-3 border-b border-rule pb-1">
                <dt><MetricName metric={m} /></dt>
                <dd className="font-semibold tabular">{score(g[m], 2)}</dd>
              </div>
            ))}
            {g.answer_correctness === null && (
              <p className="text-xs text-muted">“Correct answer” needs an expected answer, so it is only scored for dataset questions.</p>
            )}
          </dl>
          <div className="space-y-3">
            <div>
              <p className="mb-1 flex items-center gap-1 text-xs font-medium text-muted">
                Claims in the answer
                <InfoTip label="How claims are checked">
                  “Sticks to the sources” is the share of claims the judge found supported by the cited sources.
                </InfoTip>
              </p>
              <ul className="space-y-1">
                {g.claims.map((c, i) => (
                  <li key={i} className="flex gap-2">
                    <span className={c.supported ? 'text-good-ink' : 'text-critical-ink'}>
                      <Icon name={c.supported ? 'check' : 'x'} />
                    </span>
                    <span>
                      {c.claim}{' '}
                      <span className="text-muted">
                        ({c.supported ? 'supported' : 'not supported'}{c.sources.length ? ` by ${c.sources.join(', ')}` : ''})
                      </span>
                    </span>
                  </li>
                ))}
              </ul>
            </div>
            {g.context_judgements.length > 0 && (
              <p>
                <span className="text-muted">Sources the judge found useful: </span>
                {g.context_judgements.filter((c) => c.relevant).map((c) => c.source).join(', ') || 'none'}
              </p>
            )}
            {g.reasoning && <p className="max-w-[75ch] text-muted">{g.reasoning}</p>}
          </div>
        </div>
      )}
    </Stage>
  )
}
