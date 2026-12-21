import { Fragment, useCallback, useState } from 'react'
import { Link, useParams } from 'react-router'
import { cancelRun, getRun, getRunResults, resumeRun, runResultsCsvUrl } from '../api/endpoints'
import type { Run, RunResult } from '../api/types'
import {
  Button,
  ErrorNotice,
  Icon,
  Loading,
  Notice,
  PageHeader,
  RunStatusBadge,
  Section,
  Tag
} from '../components/ui'
import { MetricName } from '../components/MetricName'
import { RunProgress } from '../components/RunProgress'
import { useAction } from '../hooks/useAction'
import { useAsync } from '../hooks/useAsync'
import { useWorkflow } from '../hooks/useWorkflow'
import {
  ANSWER_METRICS,
  METRIC_HELP,
  RETRIEVAL_METRICS,
  dateTime,
  describeConfig,
  metricLabel,
  metricTechnical,
  ms,
  score,
} from '../lib/format'
import { table } from '../lib/table'

const isActive = (r: Run) => r.status === 'queued' || r.status === 'running'

function ResultDetails({ r }: { r: RunResult }) {
  const relevant = new Set(r.relevant_chunk_ids)
  return (
    <div className="grid gap-4 border-l-2 border-rule py-2 pl-4 text-sm lg:grid-cols-2">
      <div className="space-y-3">
        {r.answer !== null && (
          <div>
            <p className="text-xs font-medium text-muted">Answer</p>
            <p className="max-w-[75ch] whitespace-pre-wrap text-ink">{r.answer}</p>
          </div>
        )}
        {r.judge && (
          <div className="space-y-2">
            <p className="text-xs font-medium text-muted">
              Judge ({r.judge.model}{r.judge.cached ? ', cached' : ''})
            </p>
            {r.judge.error && <Notice tone="warning">{r.judge.error}</Notice>}
            <ul className="space-y-1">
              {r.judge.claims.map((c, i) => (
                <li key={i} className="flex gap-2">
                  <span className={c.supported ? 'text-good-ink' : 'text-critical-ink'}>
                    <Icon name={c.supported ? 'check' : 'x'} />
                  </span>
                  <span>
                    {c.claim} <span className="text-muted">({c.supported ? 'supported' : 'not supported'}{c.sources.length ? ` by ${c.sources.join(', ')}` : ''})</span>
                  </span>
                </li>
              ))}
            </ul>
            <p className="max-w-[75ch] text-muted">{r.judge.reasoning}</p>
          </div>
        )}
        {r.error && <ErrorNotice message={r.error} />}
      </div>
      <div>
        <p className="mb-1 text-xs font-medium text-muted">Retrieved chunks, in rank order</p>
        <ol className="space-y-0.5 tabular">
          {r.retrieved_chunk_ids.map((c, i) => (
            <li key={c} className="flex items-center gap-2">
              <span className="w-5 text-right text-muted">{i + 1}.</span>
              <span className={relevant.has(c) ? 'font-medium text-ink' : 'text-muted'}>{c.replace(/^document_/, 'doc ')}</span>
              {relevant.has(c) && <Tag tone="good"><Icon name="check" className="h-3 w-3" /> evidence</Tag>}
            </li>
          ))}
        </ol>
        {r.answerable && r.relevant_chunk_ids.length > 0 && (
          <p className="mt-2 text-xs text-muted">{r.relevant_chunk_ids.length} chunks contain labelled evidence.</p>
        )}
        <p className="mt-3">
          <Link to={`/try?run=${r.run_id}&question=${r.question_id}`} className="text-sm font-medium text-link hover:underline">
            See this question step by step
          </Link>
          <span className="block text-xs text-muted">With this run’s settings: the search, reranking, prompt and answer.</span>
        </p>
      </div>
    </div>
  )
}

export function RunDetailPage() {
  const id = Number(useParams().id)
  const run = useAsync(useCallback(() => getRun(id), [id]), { pollMs: 2000, shouldPoll: isActive })
  const status = run.data?.status
  // Results reload whenever the run's progress or status changes.
  const results = useAsync(useCallback(() => getRunResults(id), [id]), {
    refreshKey: `${run.data?.completed_questions}-${status}`,
  })
  const [open, setOpen] = useState<number | null>(null)
  const workflow = useWorkflow()
  const cancel = useAction(() => cancelRun(id))
  const resume = useAction(() => resumeRun(id))

  if (run.loading) return <Loading />
  if (run.error || !run.data) return <ErrorNotice message={run.error ?? 'Not found'} onRetry={run.reload} />
  const r = run.data
  const s = r.summary
  const metrics = [...RETRIEVAL_METRICS, ...(r.mode === 'full' ? ANSWER_METRICS : [])]

  return (
    <>
      <PageHeader
        title={r.label || `Run ${r.id}`}
        back={{ to: `/experiments/${r.experiment_id}`, label: 'Experiment' }}
        description={describeConfig(r.config)}
        actions={
          <>
            {isActive(r) && !r.cancel_requested && (
              <Button onClick={async () => (await cancel.run()) && run.reload()} pending={cancel.pending}>Cancel run</Button>
            )}
            {['failed', 'cancelled', 'interrupted'].includes(r.status) && (
              <Button variant="primary" onClick={async () => (await resume.run()) && run.reload()} pending={resume.pending}>
                Resume run
              </Button>
            )}
            {r.completed_questions > 0 && (
              <a href={runResultsCsvUrl(r.id)} className="inline-flex items-center rounded-md border border-rule-strong bg-surface px-3.5 py-1.5 text-sm font-medium text-ink hover:bg-surface-2">
                Download CSV
              </a>
            )}
          </>
        }
      />

      <div className="mb-8 flex flex-wrap items-center gap-x-8 gap-y-3 text-sm">
        <RunStatusBadge status={r.status} />
        <div className="w-80 max-w-full">
          <RunProgress run={r} activeRuns={workflow.data?.active_runs} />
        </div>
        <span className="text-muted">Started {dateTime(r.started_at)}</span>
        <span className="text-muted">Finished {dateTime(r.finished_at)}</span>
      </div>

      <div className="mb-8 space-y-2">
        {r.error && <ErrorNotice message={r.error} />}
        {cancel.error && <ErrorNotice message={cancel.error} />}
        {resume.error && <ErrorNotice message={resume.error} />}
        {r.environment.warnings.map((w) => <Notice key={w} tone="warning">{w}</Notice>)}
        {s?.partial && <Notice tone="info">Scores below cover only the questions finished so far.</Notice>}
      </div>

      {s && (
        <Section title="Scores" description="Means over the questions each metric applies to; n says how many.">
          <div className={table.wrap}>
            <table className={table.table}>
              <thead>
                <tr>
                  <th className={table.th}>Measure</th>
                  <th className={table.thNum}>Average (0 to 1)</th>
                  <th className={table.thNum}>Questions</th>
                  {s.pre_rerank_metrics && <th className={table.thNum}>Before reranking</th>}
                  <th className={table.th}>What it means</th>
                </tr>
              </thead>
              <tbody>
                {metrics.map((m) => (
                  <tr key={m}>
                    <td className={`${table.td} font-medium whitespace-nowrap`}>{metricLabel(m)}<span className="block text-xs font-normal text-muted">{metricTechnical(m)}</span></td>
                    <td className={table.tdNum}>{score(s.metrics[m]?.mean)}</td>
                    <td className={table.tdNum}>{s.metrics[m]?.n ?? 0}</td>
                    {s.pre_rerank_metrics && <td className={table.tdNum}>{score(s.pre_rerank_metrics[m]?.mean)}</td>}
                    <td className={`${table.td} text-muted`}>{METRIC_HELP[m]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <dl className="mt-4 grid gap-x-8 gap-y-1 text-sm sm:grid-cols-2 lg:grid-cols-4">
            <div><dt className="inline text-muted">Mean retrieval time: </dt><dd className="inline tabular">{ms(s.mean_retrieval_ms)}</dd></div>
            <div><dt className="inline text-muted">Questions with errors: </dt><dd className="inline tabular">{s.errors}</dd></div>
            {s.llm && (
              <>
                <div><dt className="inline text-muted">LLM requests sent: </dt><dd className="inline tabular">{s.llm.generation_calls + s.llm.judge_calls}</dd></div>
                <div><dt className="inline text-muted">Served from cache: </dt><dd className="inline tabular">{s.llm.cache_hits}</dd></div>
                <div><dt className="inline text-muted">Tokens sent / received: </dt><dd className="inline tabular">{s.llm.prompt_tokens.toLocaleString()} / {s.llm.completion_tokens.toLocaleString()}</dd></div>
                <div><dt className="inline text-muted">Mean answer latency: </dt><dd className="inline tabular">{ms(s.llm.mean_generation_latency_ms)}</dd></div>
              </>
            )}
          </dl>
        </Section>
      )}

      <Section title="Per question" description="Select a row for the answer, the judge’s reasoning and the retrieved chunks.">
        {results.loading && <Loading />}
        {results.error && <ErrorNotice message={results.error} onRetry={results.reload} />}
        {results.data && (
          <div className={table.wrap}>
            <table className={table.table}>
              <thead>
                <tr>
                  <th className={table.th}>Question</th>
                  <th className={table.thNum}><MetricName metric="evidence_recall_at_k" /></th>
                  <th className={table.thNum}><MetricName metric="reciprocal_rank" /></th>
                  {r.mode === 'full' && <th className={table.thNum}><MetricName metric="faithfulness" /></th>}
                  {r.mode === 'full' && <th className={table.thNum}><MetricName metric="answer_correctness" /></th>}
                  {r.mode === 'full' && <th className={table.th}>Abstention</th>}
                </tr>
              </thead>
              <tbody>
                {results.data.map((q) => (
                  <Fragment key={q.id}>
                    <tr
                      className="cursor-pointer hover:bg-surface-2"
                      onClick={() => setOpen(open === q.id ? null : q.id)}
                    >
                      <td className={table.td}>
                        <button type="button" aria-expanded={open === q.id} className="text-left font-medium text-link">
                          {q.question_key}
                        </button>
                        <span className="ml-2 inline-flex gap-1">
                          {!q.answerable && <Tag>unanswerable</Tag>}
                          {!q.verified && <Tag tone="warning">unverified</Tag>}
                          {q.error && <Tag tone="warning">error</Tag>}
                        </span>
                      </td>
                      <td className={table.tdNum}>{score(q.evidence_recall_at_k, 2)}</td>
                      <td className={table.tdNum}>{score(q.reciprocal_rank, 2)}</td>
                      {r.mode === 'full' && <td className={table.tdNum}>{score(q.faithfulness, 2)}</td>}
                      {r.mode === 'full' && <td className={table.tdNum}>{score(q.answer_correctness, 2)}</td>}
                      {r.mode === 'full' && (
                        <td className={table.td}>
                          {q.abstained === null ? '–' : (
                            <span className={q.abstention_correct ? 'text-good-ink' : 'text-critical-ink'}>
                              <Icon name={q.abstention_correct ? 'check' : 'x'} className="mr-1 inline h-4 w-4" />
                              {q.abstained ? 'Declined' : 'Answered'}
                            </span>
                          )}
                        </td>
                      )}
                    </tr>
                    {open === q.id && (
                      <tr>
                        <td colSpan={6} className="border-b border-rule px-3 pb-4">
                          <ResultDetails r={q} />
                        </td>
                      </tr>
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Section>

      <Section title="Reproducibility" description="Everything needed to run this exact configuration again.">
        <details className="rounded-lg border border-rule bg-surface p-4 text-sm">
          <summary className="cursor-pointer font-medium">Configuration, model revisions and package versions</summary>
          <div className="mt-3 grid gap-4 lg:grid-cols-2">
            <pre className="overflow-x-auto rounded bg-surface-2 p-3 text-xs">{JSON.stringify(r.config, null, 2)}</pre>
            <pre className="overflow-x-auto rounded bg-surface-2 p-3 text-xs">{JSON.stringify(r.environment, null, 2)}</pre>
          </div>
          <p className="mt-2 text-xs text-muted">Configuration hash {r.config_hash}</p>
        </details>
        <p className="mt-3 text-sm">
          <Link to={`/experiments/${r.experiment_id}`} className="text-link hover:underline">Back to the experiment</Link>
        </p>
      </Section>
    </>
  )
}
