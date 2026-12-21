import { useCallback } from 'react'
import { Link, useSearchParams } from 'react-router'
import { compareRuns, getExperiment, listExperiments } from '../api/endpoints'
import type { Comparison, MetricComparison, Run } from '../api/types'
import { DifferenceChart, MetricBarChart } from '../components/charts'
import { MetricName } from '../components/MetricName'
import {
  Button,
  EmptyState,
  Icon,
  ErrorNotice,
  Field,
  Loading,
  Notice,
  PageHeader,
  Section,
  Select
} from '../components/ui'
import { useAsync } from '../hooks/useAsync'
import { ANSWER_METRICS, METRIC_HELP, RETRIEVAL_METRICS, metricLabel, score, settingLabel, shortModel, signed } from '../lib/format'
import { verdict, type VerdictTone } from '../lib/verdict'
import { table } from '../lib/table'

/** Settings that can differ between runs, and how to show each one briefly. */
const LABEL_PARTS: [string, (r: Run) => string][] = [
  ['mode', (r) => (r.mode === 'full' ? 'with answers' : 'retrieval only')],
  ['embedding_model', (r) => shortModel(r.config.embedding_model)],
  ['chunk_size', (r) => `${r.config.chunk_size}/${r.config.chunk_overlap}`],
  ['top_k', (r) => `top ${r.config.top_k}`],
  ['rerank', (r) => (r.config.rerank ? 'rerank' : 'no rerank')],
  ['llm_model', (r) => shortModel(r.config.llm_model)],
  ['prompt_version', (r) => `prompt ${r.config.prompt_version}`],
]

/** Label each run by only the settings that differ among the runs shown. */
function labelRuns(runs: Run[]): Map<number, string> {
  const varied = LABEL_PARTS.filter(([, fmt]) => new Set(runs.map(fmt)).size > 1)
  return new Map(
    runs.map((r) => [r.id, `#${r.id} ${varied.map(([, fmt]) => fmt(r)).join(', ') || r.label}`.trim()]),
  )
}

/** The comparison endpoint accepts 2 to 10 runs. */
const MAX_COMPARED = 10

const loadExperiment = (id: number) => (id ? getExperiment(id) : Promise.resolve(null))

function loadComparison(runIdsKey: string): Promise<Comparison | null> {
  const ids = runIdsKey.split(',').filter(Boolean).map(Number)
  return ids.length >= 2 ? compareRuns(ids) : Promise.resolve(null)
}

const TONE_STYLE: Record<VerdictTone, { wash: string; ink: string; icon: 'check' | 'x' | 'alert' | 'info' }> = {
  better: { wash: 'bg-good-wash', ink: 'text-good-ink', icon: 'check' },
  worse: { wash: 'bg-critical-wash', ink: 'text-critical-ink', icon: 'x' },
  unclear: { wash: 'bg-warning-wash', ink: 'text-warning-ink', icon: 'alert' },
  same: { wash: 'bg-surface-2', ink: 'text-muted', icon: 'info' },
  none: { wash: 'bg-surface-2', ink: 'text-muted', icon: 'info' },
}

/** The answer to "is this run better than the baseline?", in words, for one metric. */
function VerdictCards({ c, metric, labels }: { c: Comparison; metric: string; labels: Map<number, string> }) {
  const m = c.metrics.find((x) => x.metric === metric)
  if (!m || m.vs_baseline.length === 0) return null
  const baseline = labels.get(c.baseline_run_id) ?? `#${c.baseline_run_id}`
  return (
    <div className="space-y-3">
      {m.vs_baseline.map((p) => {
        const v = verdict(p, metricLabel(metric), labels.get(p.run_id) ?? `#${p.run_id}`, baseline)
        const t = TONE_STYLE[v.tone]
        return (
          <div key={p.run_id} className={`flex gap-3 rounded-lg px-4 py-3 ${t.wash}`} role="status">
            <span className={`mt-0.5 shrink-0 ${t.ink}`}><Icon name={t.icon} className="h-5 w-5" /></span>
            <div className="min-w-0">
              <p className="font-semibold text-ink">{v.headline}</p>
              <p className="mt-0.5 max-w-[80ch] text-sm text-ink">{v.detail}</p>
            </div>
          </div>
        )
      })}
    </div>
  )
}

/** Every measure at a glance: one word per run and measure. */
function VerdictSummary({ c, labels }: { c: Comparison; labels: Map<number, string> }) {
  const others = c.runs.filter((r) => r.id !== c.baseline_run_id)
  const rows: MetricComparison[] = c.metrics.filter((m) => m.vs_baseline.some((p) => p.n_pairs > 0))
  const baseline = labels.get(c.baseline_run_id) ?? `#${c.baseline_run_id}`
  return (
    <div className={table.wrap}>
      <table className={table.table}>
        <caption className="sr-only">Each measure compared with {baseline}</caption>
        <thead>
          <tr>
            <th className={table.th}>Measure</th>
            {others.map((r) => <th key={r.id} className={table.th}>{labels.get(r.id)} vs {baseline}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((m) => (
            <tr key={m.metric}>
              <td className={`${table.td} whitespace-nowrap`}><MetricName metric={m.metric} /></td>
              {others.map((r) => {
                const p = m.vs_baseline.find((x) => x.run_id === r.id)
                if (!p) return <td key={r.id} className={table.td}>–</td>
                const v = verdict(p, metricLabel(m.metric), '', '')
                const t = TONE_STYLE[v.tone]
                return (
                  <td key={r.id} className={table.td}>
                    <span className={`inline-flex items-center gap-1 font-medium ${t.ink}`}>
                      <Icon name={t.icon} />{v.word}
                    </span>
                    <span className="ml-2 text-xs text-muted tabular">
                      {p.wins} better, {p.losses} worse
                    </span>
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function AnalyticsPage() {
  const [params, setParams] = useSearchParams()
  const experiments = useAsync(listExperiments)
  const experimentId = Number(params.get('experiment')) || experiments.data?.[0]?.id || 0
  const selected = (params.get('runs') ?? '').split(',').map(Number).filter(Boolean)
  const metric = params.get('metric') ?? 'evidence_recall_at_k'

  const experiment = useAsync(useCallback(() => loadExperiment(experimentId), [experimentId]))
  const selectedKey = selected.join(',')
  const comparison = useAsync(useCallback(() => loadComparison(selectedKey), [selectedKey]))

  function update(changes: Record<string, string | null>) {
    const next = new URLSearchParams(params)
    for (const [k, v] of Object.entries(changes)) {
      if (v === null || v === '') next.delete(k)
      else next.set(k, v)
    }
    setParams(next, { replace: true })
  }

  const toggleRun = (id: number) => {
    const next = selected.includes(id) ? selected.filter((x) => x !== id) : [...selected, id]
    update({ runs: next.join(',') || null, experiment: String(experimentId) })
  }
  // The server compares at most MAX_COMPARED runs at once.
  const compareAll = () =>
    update({ runs: completed.slice(0, MAX_COMPARED).map((r) => r.id).join(','), experiment: String(experimentId) })

  const completed = experiment.data?.runs.filter((r) => r.status === 'completed') ?? []
  const compareAllLabel =
    completed.length <= MAX_COMPARED ? `Compare all ${completed.length} runs` : `Compare the first ${MAX_COMPARED} runs`
  const labels = labelRuns(completed)
  const available = [...RETRIEVAL_METRICS, ...ANSWER_METRICS].filter((m) =>
    completed.some((r) => r.summary?.metrics[m]?.n),
  )
  const activeMetric = available.includes(metric) ? metric : available[0]
  const anyUnverified = completed.some((r) => (r.summary?.unverified_questions ?? 0) > 0)

  const c = comparison.data
  const baselineLabel = c ? labels.get(c.baseline_run_id) ?? `#${c.baseline_run_id}` : ''
  const metricComparison = c?.metrics.find((m) => m.metric === activeMetric)

  return (
    <>
      <PageHeader
        title="Results"
        description="Which setting did better, and whether the difference is real or could be chance with this many questions."
      />

      {experiments.loading && <Loading />}
      {experiments.error && <ErrorNotice message={experiments.error} onRetry={experiments.reload} />}
      {experiments.data?.length === 0 && (
        <EmptyState title="Nothing to compare yet">
          Set up an experiment and run it with at least two settings first.{' '}
          <Link to="/experiments" className="text-link hover:underline">Go to experiments</Link>.
        </EmptyState>
      )}

      {experiments.data && experiments.data.length > 0 && (
        <div className="mb-8 flex flex-wrap items-end gap-4">
          <Field label="Experiment" className="w-80">
            <Select value={experimentId} onChange={(e) => update({ experiment: e.target.value, runs: null })}>
              {experiments.data.map((e) => (
                <option key={e.id} value={e.id}>{e.name} ({e.run_count} runs)</option>
              ))}
            </Select>
          </Field>
          {available.length > 0 && (
            <Field label="Measure" className="w-72">
              <Select value={activeMetric} onChange={(e) => update({ metric: e.target.value })}>
                {available.map((m) => <option key={m} value={m}>{metricLabel(m)}</option>)}
              </Select>
            </Field>
          )}
          {experiment.refreshing && <span className="pb-2 text-sm text-muted">Updating…</span>}
        </div>
      )}

      {experiment.error && <ErrorNotice message={experiment.error} onRetry={experiment.reload} />}
      {experiment.data && completed.length === 0 && (
        <EmptyState title="No finished runs in this experiment">Runs appear here once they finish.</EmptyState>
      )}

      {experiment.data && completed.length > 0 && activeMetric && (
        <>
          {anyUnverified && (
            <div className="mb-6">
              <Notice tone="warning">
                Some runs include questions nobody has checked against the PDF yet; treat their scores as provisional.
              </Notice>
            </div>
          )}

          <Section
            title="Which setting is better?"
            description="Pick the run to compare against first (the baseline), then the runs to compare with it. Each question is compared one to one."
            actions={
              completed.length >= 2 && selected.length !== Math.min(completed.length, MAX_COMPARED) ? (
                <Button variant="ghost" onClick={compareAll}>{compareAllLabel}</Button>
              ) : undefined
            }
          >
            <fieldset className="mb-6">
              <legend className="sr-only">Runs to compare</legend>
              <div className="flex flex-wrap gap-x-6 gap-y-2">
                {completed.map((r) => {
                  const order = selected.indexOf(r.id)
                  return (
                    <label key={r.id} className="flex items-center gap-2 text-sm">
                      <input type="checkbox" className="h-4 w-4 accent-[var(--ink)]" checked={order >= 0} onChange={() => toggleRun(r.id)} />
                      <span>{labels.get(r.id)}</span>
                      {order === 0 && <span className="text-xs text-muted">(baseline)</span>}
                    </label>
                  )
                })}
              </div>
            </fieldset>

            {completed.length < 2 && (
              <p className="text-sm text-muted">This experiment has one finished run. Run a second setting to have something to compare.</p>
            )}
            {completed.length >= 2 && selected.length < 2 && (
              <p className="text-sm text-muted">Select at least two runs, or use “{compareAllLabel}”.</p>
            )}
            {comparison.loading && selected.length >= 2 && <Loading label="Comparing…" />}
            {comparison.error && <ErrorNotice message={comparison.error} onRetry={comparison.reload} />}

            {c && (
              <div className="space-y-6">
                <div className="space-y-2">
                  {c.warnings.map((w) => <Notice key={w} tone="warning">{w}</Notice>)}
                  {Object.keys(c.varied_settings).length > 0 && (
                    <p className="text-sm text-muted">
                      What differs between these runs: {Object.keys(c.varied_settings).map(settingLabel).join(', ')}.
                    </p>
                  )}
                </div>

                <VerdictCards c={c} metric={activeMetric} labels={labels} />

                <div>
                  <h3 className="mb-2 font-semibold">Every measure at a glance</h3>
                  <VerdictSummary c={c} labels={labels} />
                  <p className="mt-2 text-xs text-muted">
                    “Better” or “Worse” means the difference is larger than chance would explain (95% confidence).
                    “Can’t tell yet” means more questions are needed to be sure.
                  </p>
                </div>

                <details className="group rounded-lg border border-rule bg-surface">
                  <summary className="cursor-pointer px-4 py-3 text-sm font-medium text-link hover:underline">
                    Show statistical details
                  </summary>
                  <div className="space-y-8 border-t border-rule px-4 py-5">
                    {metricComparison && metricComparison.vs_baseline.length > 0 ? (
                      <DifferenceChart
                        metricLabel={metricLabel(activeMetric)}
                        baselineLabel={baselineLabel}
                        rows={metricComparison.vs_baseline
                          .filter((p) => p.mean_difference !== null)
                          .map((p) => ({
                            label: labels.get(p.run_id) ?? `#${p.run_id}`,
                            diff: p.mean_difference!,
                            low: p.ci_low,
                            high: p.ci_high,
                            wins: p.wins,
                            losses: p.losses,
                            ties: p.ties,
                            n: p.n_pairs,
                          }))}
                      />
                    ) : (
                      <p className="text-sm text-muted">The selected runs have no paired values for this measure.</p>
                    )}

                    <div>
                      <h3 className="mb-2 font-semibold">All metrics against {baselineLabel}</h3>
                      <div className={table.wrap}>
                        <table className={table.table}>
                          <thead>
                            <tr>
                              <th className={table.th}>Metric</th>
                              <th className={table.th}>Run</th>
                              <th className={table.thNum}>Baseline</th>
                              <th className={table.thNum}>Run</th>
                              <th className={table.thNum}>Difference</th>
                              <th className={table.thNum}>95% interval</th>
                              <th className={table.thNum}>Better / worse / tied</th>
                            </tr>
                          </thead>
                          <tbody>
                            {c.metrics.flatMap((m) =>
                              m.vs_baseline.map((p) => {
                                const base = m.runs.find((x) => x.run_id === c.baseline_run_id)
                                const other = m.runs.find((x) => x.run_id === p.run_id)
                                const clear = p.ci_low !== null && p.ci_high !== null && (p.ci_low > 0 || p.ci_high < 0)
                                return (
                                  <tr key={`${m.metric}-${p.run_id}`}>
                                    <td className={`${table.td} whitespace-nowrap`}><MetricName metric={m.metric} /></td>
                                    <td className={table.td}>{labels.get(p.run_id)}</td>
                                    <td className={table.tdNum}>{score(base?.mean)}</td>
                                    <td className={table.tdNum}>{score(other?.mean)}</td>
                                    <td className={`${table.tdNum} ${clear ? 'font-semibold' : ''}`}>{signed(p.mean_difference)}</td>
                                    <td className={table.tdNum}>{signed(p.ci_low)} to {signed(p.ci_high)}</td>
                                    <td className={table.tdNum}>{p.wins} / {p.losses} / {p.ties}</td>
                                  </tr>
                                )
                              }),
                            )}
                          </tbody>
                        </table>
                      </div>
                      <p className="mt-2 text-xs text-muted">
                        Bold: the 95% interval excludes zero. With many metrics and runs, some intervals exclude zero by chance; treat this as a guide, not proof.
                      </p>
                    </div>

                    <div>
                      <h3 className="mb-2 font-semibold">{metricLabel(activeMetric)} per question</h3>
                      <div className={table.wrap}>
                        <table className={table.table}>
                          <thead>
                            <tr>
                              <th className={table.th}>Question</th>
                              {c.runs.map((r) => <th key={r.id} className={table.thNum}>{labels.get(r.id)}</th>)}
                            </tr>
                          </thead>
                          <tbody>
                            {c.questions.map((q) => (
                              <tr key={q.question_id}>
                                <td className={`${table.td} tabular`}>{q.question_key}</td>
                                {c.runs.map((r) => (
                                  <td key={r.id} className={table.tdNum}>{score(q.values[String(r.id)]?.[activeMetric], 2)}</td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  </div>
                </details>
              </div>
            )}
          </Section>

          <Section title={`${metricLabel(activeMetric)}: every finished run`} description={METRIC_HELP[activeMetric]}>
            <MetricBarChart
              metricLabel={metricLabel(activeMetric)}
              rows={completed.map((r) => ({
                id: r.id,
                label: labels.get(r.id) ?? `#${r.id}`,
                value: r.summary?.metrics[activeMetric]?.mean ?? null,
                n: r.summary?.metrics[activeMetric]?.n ?? 0,
              }))}
            />
          </Section>
        </>
      )}
    </>
  )
}
