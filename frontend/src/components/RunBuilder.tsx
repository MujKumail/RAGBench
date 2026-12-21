import { useState } from 'react'
import type { ModelCatalog } from '../api/types'
import { createRun, createSweep, getModels, listPrompts } from '../api/endpoints'
import type { Run, RunConfigIn, SweepFactor } from '../api/types'
import { useAction } from '../hooks/useAction'
import { useAsync } from '../hooks/useAsync'
import { CHUNKINGS } from '../lib/format'
import { Button, Checkbox, ErrorNotice, Field, Notice, Panel, Select, TextInput } from './ui'
import { GOALS, type Goal } from '../lib/goals'

const TOP_KS = [3, 5, 10]
const MAX_RUNS = 24
const DAILY_LIMIT_HINT = 'The Groq free tier allows about 100 requests per model per day.'

type VaryKey = 'embedding' | 'chunking' | 'rerank' | 'top_k'

/**
 * Configure one run, or a controlled sweep: the base configuration plus the settings
 * to vary. Every combination of the ticked levels becomes one run.
 */
function CustomRunForm({
  experimentId,
  questionCount,
  onStarted,
}: {
  experimentId: number
  questionCount: number
  onStarted: () => void
}) {
  const models = useAsync(getModels)
  const prompts = useAsync(listPrompts)

  const [label, setLabel] = useState('')
  const [mode, setMode] = useState<'retrieval' | 'full'>('retrieval')
  const [embeddingChoice, setEmbedding] = useState('')
  const [chunking, setChunking] = useState(1)
  const [topK, setTopK] = useState(5)
  const [rerank, setRerank] = useState(false)
  const [reranker, setReranker] = useState('')
  const [verifiedOnly, setVerifiedOnly] = useState(false)
  const [llmModel, setLlmModel] = useState('')
  const [promptVersion, setPromptVersion] = useState('')
  const [useCache, setUseCache] = useState(true)

  const [vary, setVary] = useState<Record<VaryKey, boolean>>({ embedding: false, chunking: false, rerank: false, top_k: false })
  const [varyModels, setVaryModels] = useState<string[]>([])
  const [varyChunkings, setVaryChunkings] = useState<number[]>([0, 1, 2])
  const [varyTopKs, setVaryTopKs] = useState<number[]>([3, 5, 10])

  // Default to the first model the backend offers (no model names hard-coded here).
  const embedding = embeddingChoice || models.data?.embedding_models[0]?.key || ''

  const base: RunConfigIn = {
    mode,
    embedding_model: embedding,
    ...CHUNKINGS[chunking],
    top_k: topK,
    rerank,
    reranker_model: rerank && reranker ? reranker : null,
    verified_only: verifiedOnly,
    ...(mode === 'full' && {
      llm_model: llmModel.trim() || null,
      prompt_version: promptVersion || null,
      use_cache: useCache,
    }),
  }

  const factors: SweepFactor[] = []
  if (vary.embedding) factors.push({ name: 'embedding', levels: varyModels.map((m) => ({ embedding_model: m })) })
  if (vary.chunking) factors.push({ name: 'chunking', levels: varyChunkings.map((i) => CHUNKINGS[i]) })
  if (vary.rerank) factors.push({ name: 'reranking', levels: [{ rerank: false }, { rerank: true }] })
  if (vary.top_k) factors.push({ name: 'top_k', levels: varyTopKs.map((k) => ({ top_k: k })) })
  const runCount = factors.reduce((n, f) => n * f.levels.length, 1)
  const emptyFactor = factors.some((f) => f.levels.length === 0)
  const llmCalls = mode === 'full' ? runCount * questionCount * 2 : 0

  const start = useAction((): Promise<Run | Run[]> =>
    factors.length ? createSweep(experimentId, base, factors) : createRun(experimentId, label.trim(), base),
  )

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault()
    if (await start.run()) {
      setLabel('')
      onStarted()
    }
  }

  const toggleIn = <T,>(list: T[], value: T) => (list.includes(value) ? list.filter((v) => v !== value) : [...list, value])

  return (
    <Panel>
      <form onSubmit={onSubmit} className="space-y-6">
        <fieldset className="space-y-4">
          <legend className="mb-2 font-semibold text-ink">Configuration</legend>
          <div className="grid gap-4 md:grid-cols-3">
            <Field label="What to evaluate">
              <Select value={mode} onChange={(e) => setMode(e.target.value as 'retrieval' | 'full')}>
                <option value="retrieval">Retrieval only (free, no LLM)</option>
                <option value="full">Retrieval, answers and judge</option>
              </Select>
            </Field>
            <Field label="Embedding model">
              <Select value={embedding} disabled={vary.embedding} onChange={(e) => setEmbedding(e.target.value)}>
                {models.data?.embedding_models.map((m) => <option key={m.key} value={m.key}>{m.key}</option>)}
              </Select>
            </Field>
            <Field label="Chunk size / overlap">
              <Select value={chunking} disabled={vary.chunking} onChange={(e) => setChunking(Number(e.target.value))}>
                {CHUNKINGS.map((c, i) => <option key={i} value={i}>{c.chunk_size} / {c.chunk_overlap}</option>)}
              </Select>
            </Field>
            <Field label="Chunks retrieved (top K)">
              <TextInput type="number" min={1} max={50} value={topK} disabled={vary.top_k} onChange={(e) => setTopK(Number(e.target.value))} />
            </Field>
            <div className="space-y-2 pt-6">
              <Checkbox label="Rerank with a cross-encoder" checked={rerank} disabled={vary.rerank} onChange={(e) => setRerank(e.target.checked)} />
            </div>
            {rerank && !vary.rerank && (
              <Field label="Reranker">
                <Select value={reranker} onChange={(e) => setReranker(e.target.value)}>
                  <option value="">Default ({models.data?.default_reranker_model})</option>
                  {models.data?.reranker_models.map((m) => <option key={m.key} value={m.key}>{m.key}</option>)}
                </Select>
              </Field>
            )}
          </div>
          <Checkbox
            label="Verified questions only"
            hint="Leave unverified questions out of the scores."
            checked={verifiedOnly}
            onChange={(e) => setVerifiedOnly(e.target.checked)}
          />
          {mode === 'full' && (
            <div className="grid gap-4 md:grid-cols-3">
              <Field label="Answer model" hint="Empty: the server’s GROQ_MODEL">
                <TextInput value={llmModel} placeholder="server default" onChange={(e) => setLlmModel(e.target.value)} />
              </Field>
              <Field label="Prompt version">
                <Select value={promptVersion} onChange={(e) => setPromptVersion(e.target.value)}>
                  <option value="">Server default</option>
                  {prompts.data?.map((p) => <option key={p.version} value={p.version}>{p.version}: {p.description}</option>)}
                </Select>
              </Field>
              <div className="pt-6">
                <Checkbox
                  label="Reuse cached answers"
                  hint="Identical temperature-0 requests are not sent again."
                  checked={useCache}
                  onChange={(e) => setUseCache(e.target.checked)}
                />
              </div>
            </div>
          )}
        </fieldset>

        <fieldset className="space-y-3 border-t border-rule pt-5">
          <legend className="mb-1 font-semibold text-ink">Vary one setting (controlled experiment)</legend>
          <p className="text-sm text-muted">
            Tick a setting to run every level of it with everything else fixed. Ticking two crosses them; the comparison will then attribute differences to neither alone.
          </p>
          <div className="grid gap-4 md:grid-cols-2">
            <div className="space-y-2">
              <Checkbox label="Embedding model" checked={vary.embedding} onChange={(e) => setVary({ ...vary, embedding: e.target.checked })} />
              {vary.embedding && (
                <div className="ml-6 space-y-1">
                  {models.data?.embedding_models.map((m) => (
                    <Checkbox key={m.key} label={m.key} checked={varyModels.includes(m.key)} onChange={() => setVaryModels(toggleIn(varyModels, m.key))} />
                  ))}
                </div>
              )}
            </div>
            <div className="space-y-2">
              <Checkbox label="Chunk size" checked={vary.chunking} onChange={(e) => setVary({ ...vary, chunking: e.target.checked })} />
              {vary.chunking && (
                <div className="ml-6 space-y-1">
                  {CHUNKINGS.map((c, i) => (
                    <Checkbox key={i} label={`${c.chunk_size} / ${c.chunk_overlap}`} checked={varyChunkings.includes(i)} onChange={() => setVaryChunkings(toggleIn(varyChunkings, i))} />
                  ))}
                </div>
              )}
            </div>
            <Checkbox label="Reranking (off and on)" checked={vary.rerank} onChange={(e) => setVary({ ...vary, rerank: e.target.checked })} />
            <div className="space-y-2">
              <Checkbox label="Top K" checked={vary.top_k} onChange={(e) => setVary({ ...vary, top_k: e.target.checked })} />
              {vary.top_k && (
                <div className="ml-6 flex gap-4">
                  {TOP_KS.map((k) => (
                    <Checkbox key={k} label={String(k)} checked={varyTopKs.includes(k)} onChange={() => setVaryTopKs(toggleIn(varyTopKs, k))} />
                  ))}
                </div>
              )}
            </div>
          </div>
        </fieldset>

        <div className="space-y-3 border-t border-rule pt-5">
          {factors.length === 0 && (
            <Field label="Label (optional)" className="max-w-md">
              <TextInput value={label} maxLength={300} onChange={(e) => setLabel(e.target.value)} placeholder="e.g. baseline" />
            </Field>
          )}
          <p className="text-sm text-ink">
            {runCount} {runCount === 1 ? 'run' : 'runs'} over {questionCount} questions.
            {mode === 'full' && ` Up to ${llmCalls} LLM requests (fewer with cache hits and abstentions). ${DAILY_LIMIT_HINT}`}
          </p>
          {runCount > MAX_RUNS && <Notice tone="warning">At most {MAX_RUNS} runs per sweep; untick some levels.</Notice>}
          {mode === 'full' && llmCalls > 100 && (
            <Notice tone="warning">This may exceed today’s free quota. A run that hits the limit stops and can be resumed tomorrow.</Notice>
          )}
          {start.error && <ErrorNotice message={start.error} />}
          <Button type="submit" variant="primary" pending={start.pending} disabled={!embedding || emptyFactor || runCount > MAX_RUNS}>
            {runCount === 1 ? 'Start run' : `Start ${runCount} runs`}
          </Button>
        </div>
      </form>
    </Panel>
  )
}

/**
 * Start runs by saying what you want to find out. Each goal is a ready-made controlled
 * comparison (one setting varied, everything else fixed); "Choose every setting myself"
 * opens the full form.
 */
export function RunBuilder({
  experimentId,
  questionCount,
  llmConfigured,
  onStarted,
}: {
  experimentId: number
  questionCount: number
  llmConfigured: boolean
  onStarted: () => void
}) {
  const models = useAsync(getModels)
  const [goalId, setGoalId] = useState<string>(GOALS[0].id)
  const [verifiedOnly, setVerifiedOnly] = useState(false)
  const catalog: ModelCatalog | null = models.data
  const goal: Goal | undefined = GOALS.find((g) => g.id === goalId)
  const plan = goal && catalog ? goal.plan(catalog) : null

  const start = useAction((): Promise<Run | Run[]> => {
    const base = { ...plan!.base, verified_only: verifiedOnly }
    return plan!.factors.length ? createSweep(experimentId, base, plan!.factors) : createRun(experimentId, plan!.label, base)
  })

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault()
    if (await start.run()) onStarted()
  }

  const runs = plan ? plan.factors.reduce((n, f) => n * f.levels.length, 1) : 0
  const requests = plan?.base.mode === 'full' ? runs * questionCount * 2 : 0
  const unavailable = (g: Goal) =>
    g.needsLlm && !llmConfigured ? 'Needs an LLM key on the server (GROQ_API_KEY).'
      : catalog && g.available && !g.available(catalog) ? g.availableHint ?? 'Not available with the installed models.' : null

  return (
    <div className="space-y-4">
      <fieldset>
        <legend className="mb-3 font-semibold text-ink">What do you want to find out?</legend>
        <div className="grid gap-2 md:grid-cols-2">
          {[...GOALS, null].map((g) => {
            const id = g?.id ?? 'custom'
            const why = g ? unavailable(g) : null
            const chosen = goalId === id
            return (
              <label
                key={id}
                className={`flex cursor-pointer gap-3 rounded-lg border px-4 py-3 text-sm ${
                  chosen ? 'border-ink bg-surface shadow-sm' : 'border-rule bg-surface hover:border-rule-strong'
                } ${why ? 'cursor-not-allowed opacity-60' : ''}`}
              >
                <input
                  type="radio"
                  name="goal"
                  value={id}
                  checked={chosen}
                  disabled={!!why}
                  onChange={() => setGoalId(id)}
                  className="mt-1 h-4 w-4 accent-[var(--ink)]"
                />
                <span>
                  <span className="block font-medium text-ink">{g?.title ?? 'Choose every setting myself'}</span>
                  <span className="mt-0.5 block text-muted">
                    {why ?? g?.summary ?? 'The full form: any model, chunk size, top K, reranker, prompt and answer model, and which settings to vary.'}
                  </span>
                  {g && !why && <span className="mt-1 block text-xs text-muted">{g.cost(questionCount)}</span>}
                </span>
              </label>
            )
          })}
        </div>
      </fieldset>

      {goalId === 'custom' ? (
        <CustomRunForm experimentId={experimentId} questionCount={questionCount} onStarted={onStarted} />
      ) : (
        goal && (
          <Panel>
            <form onSubmit={onSubmit} className="space-y-4">
              <div>
                <p className="font-medium text-ink">{goal.title}</p>
                <p className="mt-1 max-w-[75ch] text-sm text-muted">{goal.explain}</p>
              </div>
              {plan && (
                <ul className="list-disc space-y-0.5 pl-5 text-sm text-ink">
                  {plan.runs.map((r) => <li key={r}>{r}</li>)}
                </ul>
              )}
              <p className="text-sm text-muted">{plan?.fixed}</p>
              <Checkbox
                label="Verified questions only"
                hint="Leave out questions nobody has checked yet."
                checked={verifiedOnly}
                onChange={(e) => setVerifiedOnly(e.target.checked)}
              />
              {requests > 100 && (
                <Notice tone="warning">
                  Up to {requests} LLM requests may exceed today’s free quota. {DAILY_LIMIT_HINT} A run that hits the limit stops and can be resumed later.
                </Notice>
              )}
              {start.error && <ErrorNotice message={start.error} />}
              <Button type="submit" variant="primary" pending={start.pending} disabled={!plan || !!unavailable(goal)}>
                {runs === 1 ? 'Start the run' : `Start ${runs} runs`}
              </Button>
            </form>
          </Panel>
        )
      )}
    </div>
  )
}
