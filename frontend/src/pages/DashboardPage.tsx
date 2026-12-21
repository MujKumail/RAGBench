import { Link } from 'react-router'
import { getExperiment, listDatasets, listDocuments, listExperiments } from '../api/endpoints'
import type { DatasetSummary, DocumentInfo, Experiment, Run } from '../api/types'
import { BackendStatus } from '../components/BackendStatus'
import { ErrorNotice, Loading, PageHeader, ProgressBar, RunStatusBadge, Section } from '../components/ui'
import { useAsync } from '../hooks/useAsync'
import { dateTime, describeConfig, score } from '../lib/format'
import { table } from '../lib/table'

interface Overview {
  documents: DocumentInfo[]
  datasets: DatasetSummary[]
  experiments: Experiment[]
}

async function loadOverview(): Promise<Overview> {
  const [documents, datasets, summaries] = await Promise.all([
    listDocuments(),
    listDatasets(),
    listExperiments(),
  ])
  const experiments = await Promise.all(summaries.map((e) => getExperiment(e.id)))
  return { documents, datasets, experiments }
}

const isActive = (r: Run) => r.status === 'queued' || r.status === 'running'

function Step({
  n,
  to,
  title,
  value,
  detail,
  children,
}: {
  n: number
  to: string
  title: string
  value: string
  detail: string
  children?: React.ReactNode
}) {
  return (
    <li className="relative flex-1 border-t-2 border-ink pt-3 md:pr-6">
      <Link to={to} className="group block focus-visible:outline-offset-4">
        <span className="text-sm text-muted">
          {n}. <span className="text-ink group-hover:underline">{title}</span>
        </span>
        <span className="mt-1 block text-4xl font-semibold tracking-tight text-ink">{value}</span>
        <span className="mt-1 block text-sm text-muted">{detail}</span>
      </Link>
      {children}
    </li>
  )
}

export function DashboardPage() {
  const { data, error, loading, reload } = useAsync(loadOverview, {
    pollMs: 3000,
    shouldPoll: (d) => d.experiments.some((e) => e.runs.some(isActive)),
  })

  const runs = data?.experiments.flatMap((e) => e.runs.map((r) => ({ run: r, experiment: e }))) ?? []
  const active = runs.filter(({ run }) => isActive(run))
  const finished = runs
    .filter(({ run }) => run.status === 'completed')
    .sort((a, b) => (b.run.finished_at ?? '').localeCompare(a.run.finished_at ?? ''))
    .slice(0, 6)
  const questions = data?.datasets.reduce((n, d) => n + d.question_count, 0) ?? 0
  const verified = data?.datasets.reduce((n, d) => n + d.verified_count, 0) ?? 0
  const pages = data?.documents.reduce((n, d) => n + d.page_count, 0) ?? 0

  return (
    <>
      <PageHeader
        title="Overview"
        description="Where the evaluation stands. Scores mean something only once the ground truth behind them is verified."
      />
      <div className="mb-8">
        <BackendStatus />
      </div>

      {loading && <Loading />}
      {error && <ErrorNotice message={error} onRetry={reload} />}

      {data && (
        <>
          <ol className="mb-12 grid gap-8 md:flex md:gap-0" aria-label="Evaluation workflow">
            <Step
              n={1}
              to="/documents"
              title="Documents"
              value={String(data.documents.length)}
              detail={`${pages} pages indexed for retrieval`}
            />
            <Step
              n={2}
              to="/datasets"
              title="Ground truth"
              value={`${verified}/${questions}`}
              detail={`questions verified across ${data.datasets.length} dataset versions`}
            >
              <div className="mt-3 md:mr-6">
                <ProgressBar value={verified} max={questions} label="Verified questions" />
              </div>
            </Step>
            <Step
              n={3}
              to="/experiments"
              title="Experiments"
              value={String(runs.length)}
              detail={`runs in ${data.experiments.length} experiments, ${active.length} active`}
            />
            <Step
              n={4}
              to="/analytics"
              title="Findings"
              value={String(runs.filter(({ run }) => run.status === 'completed').length)}
              detail="completed runs ready to compare"
            />
          </ol>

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
                      <div className="mb-1 flex justify-between text-sm">
                        <RunStatusBadge status={run.status} />
                        <span className="tabular text-muted">
                          {run.completed_questions}/{run.total_questions}
                        </span>
                      </div>
                      <ProgressBar value={run.completed_questions} max={run.total_questions} label={`Progress of run ${run.id}`} />
                    </div>
                  </li>
                ))}
              </ul>
            </Section>
          )}

          <Section title="Recently finished" description="Mean scores over questions with ground truth.">
            {finished.length === 0 ? (
              <p className="text-sm text-muted">
                No finished runs yet. <Link to="/experiments" className="text-link hover:underline">Start an experiment</Link>.
              </p>
            ) : (
              <div className={table.wrap}>
                <table className={table.table}>
                  <thead>
                    <tr>
                      <th className={table.th}>Run</th>
                      <th className={table.th}>Configuration</th>
                      <th className={table.thNum}>Evidence recall@K</th>
                      <th className={table.thNum}>MRR</th>
                      <th className={table.thNum}>Faithfulness</th>
                      <th className={table.th}>Finished</th>
                    </tr>
                  </thead>
                  <tbody>
                    {finished.map(({ run }) => {
                      const m = run.summary?.metrics ?? {}
                      return (
                        <tr key={run.id}>
                          <td className={table.td}>
                            <Link to={`/runs/${run.id}`} className="text-link hover:underline">
                              #{run.id}
                            </Link>
                          </td>
                          <td className={table.td}>{describeConfig(run.config)}</td>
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
            )}
          </Section>
        </>
      )}
    </>
  )
}
