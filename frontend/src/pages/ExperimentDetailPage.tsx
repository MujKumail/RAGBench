import { useCallback, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router'
import { cancelRun, deleteExperiment, getExperiment, listDatasets, resumeRun } from '../api/endpoints'
import type { Experiment, Run } from '../api/types'
import { MetricName } from '../components/MetricName'
import { RunBuilder } from '../components/RunBuilder'
import { RunProgress } from '../components/RunProgress'
import {
  Button,
  EmptyState,
  ErrorNotice,
  Loading,
  PageHeader,
  RunStatusBadge,
  Section
} from '../components/ui'
import { useAction } from '../hooks/useAction'
import { useAsync } from '../hooks/useAsync'
import { useWorkflow } from '../hooks/useWorkflow'
import { describeConfig, score } from '../lib/format'
import { table } from '../lib/table'

const isActive = (r: Run) => r.status === 'queued' || r.status === 'running'
const RESUMABLE = ['failed', 'cancelled', 'interrupted']

export function ExperimentDetailPage() {
  const id = Number(useParams().id)
  const navigate = useNavigate()
  const experiment = useAsync(
    useCallback(() => getExperiment(id), [id]),
    { pollMs: 2000, shouldPoll: (e: Experiment) => e.runs.some(isActive) },
  )
  const datasets = useAsync(listDatasets)
  const workflow = useWorkflow()
  const [selected, setSelected] = useState<number[]>([])
  const [showBuilder, setShowBuilder] = useState(false)

  const cancel = useAction((runId: number) => cancelRun(runId))
  const resume = useAction((runId: number) => resumeRun(runId))
  const destroy = useAction(() => deleteExperiment(id))

  if (experiment.loading) return <Loading />
  if (experiment.error || !experiment.data)
    return <ErrorNotice message={experiment.error ?? 'Not found'} onRetry={experiment.reload} />
  const e = experiment.data
  const dataset = datasets.data?.find((d) => d.id === e.dataset_id)
  const hasFull = e.runs.some((r) => r.mode === 'full')
  const builderOpen = showBuilder || e.runs.length === 0

  const toggle = (runId: number) =>
    setSelected((s) => (s.includes(runId) ? s.filter((x) => x !== runId) : [...s, runId]))

  async function act(action: typeof cancel, runId: number) {
    if (await action.run(runId)) experiment.reload()
  }

  async function onDelete() {
    if (!window.confirm(`Delete experiment “${e.name}” and all ${e.runs.length} runs?`)) return
    if ((await destroy.run()) !== undefined) navigate('/experiments')
  }

  return (
    <>
      <PageHeader
        title={e.name}
        back={{ to: '/experiments', label: 'Experiments' }}
        description={
          <>
            {e.description && <p>{e.description}</p>}
            <p className="mt-1">
              Dataset:{' '}
              <Link to={`/datasets/${e.dataset_id}`} className="text-link hover:underline">
                {e.dataset_name} v{e.dataset_version}
              </Link>
              {dataset && ` (${dataset.verified_count}/${dataset.question_count} verified)`}
            </p>
          </>
        }
        actions={<Button variant="danger" onClick={onDelete} pending={destroy.pending}>Delete experiment</Button>}
      />
      {[cancel.error, resume.error, destroy.error].filter(Boolean).map((msg) => (
        <div key={msg} className="mb-3"><ErrorNotice message={msg!} /></div>
      ))}

      <Section
        title="Runs"
        description="Tick two or more completed runs to compare them. The first one you tick is the baseline."
        actions={
          <Button
            variant="primary"
            disabled={selected.length < 2}
            onClick={() => navigate(`/analytics?experiment=${id}&runs=${selected.join(',')}`)}
          >
            Compare {selected.length >= 2 ? `${selected.length} runs` : 'runs'}
          </Button>
        }
      >
        {e.runs.length === 0 ? (
          <EmptyState title="No runs yet">Choose what you want to find out below.</EmptyState>
        ) : (
          <div className={table.wrap}>
            <table className={table.table}>
              <thead>
                <tr>
                  <th className={table.th}><span className="sr-only">Select</span></th>
                  <th className={table.th}>Run</th>
                  <th className={table.th}>Status</th>
                  <th className={table.thNum}><MetricName metric="evidence_recall_at_k" /></th>
                  <th className={table.thNum}><MetricName metric="reciprocal_rank" /></th>
                  {hasFull && <th className={table.thNum}><MetricName metric="faithfulness" /></th>}
                  {hasFull && <th className={table.thNum}><MetricName metric="answer_correctness" /></th>}
                  <th className={table.th}><span className="sr-only">Actions</span></th>
                </tr>
              </thead>
              <tbody>
                {e.runs.map((r) => {
                  const m = r.summary?.metrics ?? {}
                  const order = selected.indexOf(r.id)
                  return (
                    <tr key={r.id} className={order >= 0 ? 'bg-surface-2' : undefined}>
                      <td className={table.td}>
                        <input
                          type="checkbox"
                          aria-label={`Select run ${r.id} for comparison`}
                          className="h-4 w-4 accent-[var(--ink)]"
                          checked={order >= 0}
                          disabled={r.status !== 'completed'}
                          onChange={() => toggle(r.id)}
                        />
                        {order === 0 && <span className="ml-1 text-xs text-muted">baseline</span>}
                      </td>
                      <td className={table.td}>
                        <Link to={`/runs/${r.id}`} className="font-medium text-link hover:underline">
                          #{r.id} {r.label}
                        </Link>
                        <p className="text-xs text-muted">
                          {describeConfig(r.config)}
                          {r.mode === 'full' ? '' : ', retrieval only'}
                        </p>
                      </td>
                      <td className={`${table.td} w-56`}>
                        <RunStatusBadge status={r.status} />
                        <div className="mt-1">
                          <RunProgress run={r} activeRuns={workflow.data?.active_runs} compact />
                        </div>
                        {r.error && <p className="mt-1 text-xs text-critical-ink">{r.error}</p>}
                      </td>
                      <td className={table.tdNum}>{score(m.evidence_recall_at_k?.mean)}</td>
                      <td className={table.tdNum}>{score(m.reciprocal_rank?.mean)}</td>
                      {hasFull && <td className={table.tdNum}>{score(m.faithfulness?.mean)}</td>}
                      {hasFull && <td className={table.tdNum}>{score(m.answer_correctness?.mean)}</td>}
                      <td className={`${table.td} text-right whitespace-nowrap`}>
                        {isActive(r) && !r.cancel_requested && (
                          <Button variant="ghost" onClick={() => act(cancel, r.id)} disabled={cancel.pending}>Cancel</Button>
                        )}
                        {r.cancel_requested && isActive(r) && <span className="text-xs text-muted">Stopping…</span>}
                        {RESUMABLE.includes(r.status) && (
                          <Button variant="ghost" onClick={() => act(resume, r.id)} disabled={resume.pending}>Resume</Button>
                        )}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </Section>

      <Section
        title="Add runs"
        actions={!builderOpen && <Button variant="primary" onClick={() => setShowBuilder(true)}>Add runs</Button>}
      >
        {builderOpen ? (
          <RunBuilder
            experimentId={id}
            questionCount={dataset?.question_count ?? 0}
            llmConfigured={workflow.data?.llm_configured ?? false}
            onStarted={() => {
              setShowBuilder(false)
              experiment.reload()
            }}
          />
        ) : (
          <p className="text-sm text-muted">Runs execute one at a time in the background; this page updates while they run.</p>
        )}
      </Section>
    </>
  )
}
