import { useState } from 'react'
import { Link } from 'react-router'
import { getExperiment, listExperiments, loadSample } from '../api/endpoints'
import type { Experiment, Run, SampleResult, WorkflowStatus } from '../api/types'
import { BackendStatus } from '../components/BackendStatus'
import { MetricName } from '../components/MetricName'
import { RunProgress } from '../components/RunProgress'
import {
  Button,
  ButtonLink,
  ErrorNotice,
  Icon,
  Loading,
  Notice,
  PageHeader,
  RunStatusBadge,
  Section,
} from '../components/ui'
import { StepMarker } from '../components/WorkflowTracker'
import { useAction } from '../hooks/useAction'
import { useAsync } from '../hooks/useAsync'
import { useWorkflow } from '../hooks/useWorkflow'
import { dateTime, describeConfig, score } from '../lib/format'
import { table } from '../lib/table'
import { buildSteps, type WorkflowStep } from '../lib/workflow'

async function loadExperiments(): Promise<Experiment[]> {
  const summaries = await listExperiments()
  return Promise.all(summaries.map((e) => getExperiment(e.id)))
}

const isActive = (r: Run) => r.status === 'queued' || r.status === 'running'

function StepItem({ step, last }: { step: WorkflowStep; last: boolean }) {
  const current = step.state === 'current'
  return (
    <li className="relative flex gap-4">
      {/* The line joining this step's marker to the next one. */}
      {!last && <span aria-hidden className="absolute top-9 bottom-0 left-4 w-px -translate-x-1/2 bg-rule-strong" />}
      <StepMarker step={step} size="lg" />
      <div
        className={`mb-4 min-w-0 flex-1 rounded-lg px-4 py-3 ${
          current ? 'border border-rule-strong bg-surface shadow-sm' : ''
        }`}
        aria-current={current ? 'step' : undefined}
      >
        <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
          <h3 className={`font-semibold ${step.state === 'upcoming' ? 'text-muted' : 'text-ink'}`}>
            {step.title}
            {current && <span className="ml-2 text-sm font-medium text-link">Next step</span>}
          </h3>
          <span className={`text-sm ${step.state === 'done' ? 'text-good-ink' : 'text-muted'}`}>{step.status}</span>
        </div>
        {step.state !== 'done' && <p className="mt-1 max-w-[65ch] text-sm text-muted">{step.explanation}</p>}
        <div className="mt-2">
          {current ? (
            <ButtonLink to={step.action.to} variant="primary">{step.action.label}</ButtonLink>
          ) : step.state === 'done' ? (
            <Link to={step.action.to} className="text-sm text-link hover:underline">{step.action.label}</Link>
          ) : null}
        </div>
      </div>
    </li>
  )
}

function SampleOffer({ status }: { status: WorkflowStatus }) {
  const [loaded, setLoaded] = useState<SampleResult | null>(null)
  const action = useAction(async () => setLoaded(await loadSample()))

  if (loaded) {
    return (
      <div className="mb-8">
        <Notice tone="success">
          The sample project is ready: the paper and its checked questions.{' '}
          <Link to={`/datasets/${loaded.dataset_id}`} className="text-link hover:underline">See the questions</Link>
          {' '}or follow the next step below.
        </Notice>
      </div>
    )
  }
  if (status.sample_loaded) return null

  const firstVisit = status.documents === 0
  return (
    <section
      aria-labelledby="sample-title"
      className={`mb-10 rounded-lg border px-5 py-4 ${firstVisit ? 'border-rule-strong bg-surface' : 'border-rule'}`}
    >
      <h2 id="sample-title" className="font-semibold text-ink">
        {firstVisit ? 'New here? Start with the sample project' : 'Want a worked example?'}
      </h2>
      <p className="mt-1 max-w-[70ch] text-sm text-muted">
        Loads a 19-page research paper about retrieval-augmented generation (downloaded from arXiv)
        and 15 questions already checked against it, so you can go straight to setting up an experiment.
      </p>
      <div className="mt-3 flex flex-wrap items-center gap-3">
        <Button variant={firstVisit ? 'primary' : 'secondary'} pending={action.pending} onClick={() => void action.run()}>
          {action.pending ? 'Loading the sample…' : 'Load the sample project'}
        </Button>
        {action.pending && <span className="text-sm text-muted">Downloading and reading the paper; this takes a few seconds.</span>}
      </div>
      {action.error && <div className="mt-3"><ErrorNotice message={action.error} /></div>}
    </section>
  )
}

function LlmStatus({ configured }: { configured: boolean }) {
  return configured ? (
    <span className="inline-flex items-center gap-1 text-sm text-good-ink">
      <Icon name="check" /> LLM key set
    </span>
  ) : (
    <span className="inline-flex items-center gap-1 text-sm text-warning-ink">
      <Icon name="alert" /> No LLM key: retrieval tests work; tests that write answers need GROQ_API_KEY in .env
    </span>
  )
}

export function DashboardPage() {
  const workflow = useWorkflow()
  const experiments = useAsync(loadExperiments, {
    pollMs: 3000,
    shouldPoll: (list) => list.some((e) => e.runs.some(isActive)),
  })

  const runs = experiments.data?.flatMap((e) => e.runs.map((r) => ({ run: r, experiment: e }))) ?? []
  const active = runs.filter(({ run }) => isActive(run))
  const activeRuns = workflow.data?.active_runs
  const finished = runs
    .filter(({ run }) => run.status === 'completed')
    .sort((a, b) => (b.run.finished_at ?? '').localeCompare(a.run.finished_at ?? ''))
    .slice(0, 6)
  const steps = workflow.data ? buildSteps(workflow.data) : []

  return (
    <>
      <PageHeader
        title="Find out which RAG settings really work"
        description="Follow the five steps below. RAGBench asks your questions under different settings, scores every result against your answer key, and tells you which setting did better and whether the difference is real."
      />
      <div className="mb-8 flex flex-wrap items-center gap-x-6 gap-y-2">
        <BackendStatus />
        {workflow.data && <LlmStatus configured={workflow.data.llm_configured} />}
      </div>

      {workflow.loading && <Loading />}
      {workflow.error && <ErrorNotice message={workflow.error} onRetry={workflow.reload} />}

      {workflow.data && (
        <>
          <SampleOffer status={workflow.data} />
          <Section title="Your progress" description="Each step builds on the one before. Done steps stay open for changes.">
            <ol className="max-w-[860px] pt-2">
              {steps.map((step, i) => <StepItem key={step.key} step={step} last={i === steps.length - 1} />)}
            </ol>
          </Section>
        </>
      )}

      {experiments.error && <ErrorNotice message={experiments.error} onRetry={experiments.reload} />}

      {active.length > 0 && (
        <Section title="Running now" description="Updates every few seconds.">
          <ul className="divide-y divide-rule rounded-lg border border-rule bg-surface">
            {active.map(({ run, experiment }) => (
              <li key={run.id} className="grid gap-2 px-4 py-3 md:grid-cols-[1fr_220px] md:items-center">
                <div className="min-w-0">
                  <Link to={`/runs/${run.id}`} className="font-medium text-link hover:underline">
                    {run.label || `Run ${run.id}`}
                  </Link>
                  <p className="truncate text-sm text-muted">
                    {experiment.name}: {describeConfig(run.config)}
                  </p>
                </div>
                <div>
                  <div className="mb-1 text-sm">
                    <RunStatusBadge status={run.status} />
                  </div>
                  <RunProgress run={run} activeRuns={activeRuns} />
                </div>
              </li>
            ))}
          </ul>
        </Section>
      )}

      {finished.length > 0 && (
        <Section title="Recently finished" description="Average scores, from 0 (worst) to 1 (best). Hover over ⓘ for what each one means.">
          <div className={table.wrap}>
            <table className={table.table}>
              <thead>
                <tr>
                  <th className={table.th}>Run</th>
                  <th className={table.th}>Settings</th>
                  <th className={table.thNum}><MetricName metric="evidence_recall_at_k" /></th>
                  <th className={table.thNum}><MetricName metric="reciprocal_rank" /></th>
                  <th className={table.thNum}><MetricName metric="faithfulness" /></th>
                  <th className={table.th}>Finished</th>
                </tr>
              </thead>
              <tbody>
                {finished.map(({ run }) => {
                  const m = run.summary?.metrics ?? {}
                  return (
                    <tr key={run.id}>
                      <td className={table.td}>
                        <Link to={`/runs/${run.id}`} className="text-link hover:underline">#{run.id}</Link>
                      </td>
                      <td className={`${table.td} min-w-56`}>{describeConfig(run.config)}</td>
                      <td className={table.tdNum}>{score(m.evidence_recall_at_k?.mean)}</td>
                      <td className={table.tdNum}>{score(m.reciprocal_rank?.mean)}</td>
                      <td className={table.tdNum}>{score(m.faithfulness?.mean)}</td>
                      <td className={`${table.td} whitespace-nowrap text-muted`}>{dateTime(run.finished_at)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Section>
      )}
    </>
  )
}
