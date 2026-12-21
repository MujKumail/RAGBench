import { useCallback, useState } from 'react'
import { useNavigate, useParams } from 'react-router'
import {
  addQuestion,
  deleteDataset,
  deleteQuestion,
  exportDataset,
  getDataset,
  listDocuments,
  newDatasetVersion,
  updateQuestion,
} from '../api/endpoints'
import type { Question, QuestionIn } from '../api/types'
import { DraftQuestions } from '../components/DraftQuestions'
import { QuestionForm } from '../components/QuestionForm'
import { isAiDraft, toQuestionIn } from '../lib/questions'
import {
  Button,
  ErrorNotice,
  Icon,
  Loading,
  Notice,
  PageHeader,
  Panel,
  ProgressBar,
  Section,
  Tag,
} from '../components/ui'
import { useAction } from '../hooks/useAction'
import { useAsync } from '../hooks/useAsync'
import { useWorkflow } from '../hooks/useWorkflow'

function downloadJson(data: unknown, filename: string) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }))
  const a = Object.assign(document.createElement('a'), { href: url, download: filename })
  a.click()
  URL.revokeObjectURL(url)
}

export function DatasetDetailPage() {
  const id = Number(useParams().id)
  const navigate = useNavigate()
  const dataset = useAsync(useCallback(() => getDataset(id), [id]))
  const documents = useAsync(listDocuments)
  const [editing, setEditing] = useState<number | 'new' | 'draft' | null>(null)
  const workflow = useWorkflow()
  const llmReady = workflow.data?.llm_configured ?? false
  const [open, setOpen] = useState<Set<number>>(new Set())

  const save = useAction((body: QuestionIn, questionId?: number) =>
    questionId ? updateQuestion(questionId, body) : addQuestion(id, body),
  )
  const toggle = useAction((q: Question) => updateQuestion(q.id, toQuestionIn(q, { verified: !q.verified })))
  const remove = useAction((q: Question) => deleteQuestion(q.id))
  const version = useAction(() => newDatasetVersion(id))
  const exporter = useAction(() => exportDataset(id))
  const destroy = useAction(() => deleteDataset(id))

  if (dataset.loading) return <Loading />
  if (dataset.error || !dataset.data) return <ErrorNotice message={dataset.error ?? 'Not found'} onRetry={dataset.reload} />
  const d = dataset.data
  const docName = (docId: number) => documents.data?.find((x) => x.id === docId)?.filename ?? `document ${docId}`
  const busy = save.pending || toggle.pending || remove.pending

  async function onSave(body: QuestionIn, questionId?: number) {
    if (await save.run(body, questionId)) {
      setEditing(null)
      dataset.reload()
    }
  }

  async function onToggle(q: Question) {
    if (await toggle.run(q)) dataset.reload()
  }

  async function onDeleteQuestion(q: Question) {
    if (!window.confirm(`Delete question ${q.question_key}?`)) return
    if ((await remove.run(q)) !== undefined) dataset.reload()
  }

  async function onNewVersion() {
    const copy = await version.run()
    if (copy) navigate(`/datasets/${copy.id}`)
  }

  async function onExport() {
    const data = await exporter.run()
    if (data) downloadJson(data, `${d.name}_v${d.version}.json`)
  }

  async function onDeleteDataset() {
    if (!window.confirm(`Delete ${d.name} v${d.version} and all its questions?`)) return
    if ((await destroy.run()) !== undefined) navigate('/datasets')
  }

  const toggleOpen = (qid: number) =>
    setOpen((s) => {
      const next = new Set(s)
      if (next.has(qid)) next.delete(qid)
      else next.add(qid)
      return next
    })

  return (
    <>
      <PageHeader
        title={`${d.name} v${d.version}`}
        back={{ to: '/datasets', label: 'Datasets' }}
        description={d.description || undefined}
        actions={
          <>
            <Button onClick={onExport} pending={exporter.pending}>Export JSON</Button>
            <Button onClick={onNewVersion} pending={version.pending}>New version</Button>
            {/* Locked versions can be deleted once no experiment uses them; the server says which do. */}
            <Button variant="danger" onClick={onDeleteDataset} pending={destroy.pending}>Delete</Button>
          </>
        }
      />

      <div className="mb-8 grid gap-6 md:grid-cols-[minmax(0,1fr)_minmax(0,1.4fr)] md:items-center">
        <div>
          <p className="text-sm text-muted">Verified (who verified is noted in the description)</p>
          <p className="mb-2 text-3xl font-semibold tracking-tight">
            {d.verified_count} <span className="text-lg font-normal text-muted">of {d.question_count} questions</span>
          </p>
          <ProgressBar value={d.verified_count} max={d.question_count} label="Verified questions" />
        </div>
        <div className="space-y-2">
          {d.locked ? (
            <Notice tone="info">
              Locked: an experiment used this version, so its questions can no longer change. Use “New version” to edit a copy.
            </Notice>
          ) : (
            <Notice tone="info">Editable. It will lock the first time an experiment runs on it.</Notice>
          )}
          {d.verified_count < d.question_count && (
            <Notice tone="warning">
              {d.question_count - d.verified_count} questions are unverified. Scores that use them are provisional.
            </Notice>
          )}
        </div>
      </div>

      {[version.error, exporter.error, destroy.error, toggle.error, remove.error].filter(Boolean).map((e) => (
        <div key={e} className="mb-3"><ErrorNotice message={e!} /></div>
      ))}

      <Section
        title="Questions"
        actions={!d.locked && editing === null && (
          <>
            <Button
              onClick={() => setEditing('draft')}
              disabled={!llmReady || !documents.data?.length}
              title={llmReady ? undefined : 'Needs an LLM key on the server (GROQ_API_KEY)'}
            >
              Draft with AI
            </Button>
            <Button variant="primary" onClick={() => { save.reset(); setEditing('new') }}>Add question</Button>
          </>
        )}
      >
        {editing === 'draft' && documents.data && (
          <DraftQuestions datasetId={id} documents={documents.data} onDone={dataset.reload} onClose={() => setEditing(null)} />
        )}
        {editing === 'new' && documents.data && (
          <Panel className="mb-6">
            <QuestionForm
              documents={documents.data}
              onSubmit={(body) => onSave(body)}
              onCancel={() => setEditing(null)}
              pending={save.pending}
              error={save.error}
              submitLabel="Add question"
            />
          </Panel>
        )}

        <ol className="divide-y divide-rule rounded-lg border border-rule bg-surface">
          {d.questions.map((q) => (
            <li key={q.id} className="px-4 py-3">
              {editing === q.id && documents.data ? (
                <QuestionForm
                  initial={q}
                  documents={documents.data}
                  onSubmit={(body) => onSave(body, q.id)}
                  onCancel={() => setEditing(null)}
                  pending={save.pending}
                  error={save.error}
                  submitLabel="Save question"
                />
              ) : (
                <>
                  <div className="flex flex-wrap items-start gap-x-4 gap-y-2">
                    <button
                      type="button"
                      onClick={() => toggleOpen(q.id)}
                      aria-expanded={open.has(q.id)}
                      className="min-w-0 flex-1 text-left"
                    >
                      <span className="mr-2 text-sm text-muted tabular">{q.question_key}</span>
                      <span className="text-ink">{q.question}</span>
                      <span className="mt-1 flex flex-wrap gap-1.5">
                        {!q.answerable && <Tag>unanswerable</Tag>}
                        {q.category && q.category !== 'unanswerable' && <Tag>{q.category}</Tag>}
                        {q.answerable && <Tag>{q.evidence.length} evidence</Tag>}
                        {isAiDraft(q.notes) && <Tag>AI draft</Tag>}
                        {q.verified ? (
                          <Tag tone="good"><Icon name="check" className="h-3 w-3" /> verified</Tag>
                        ) : (
                          <Tag tone="warning"><Icon name="alert" className="h-3 w-3" /> unverified</Tag>
                        )}
                      </span>
                    </button>
                    {!d.locked && (
                      <div className="flex gap-1">
                        <Button variant="ghost" onClick={() => onToggle(q)} disabled={busy}>
                          {q.verified ? 'Mark unverified' : 'Mark verified'}
                        </Button>
                        <Button variant="ghost" onClick={() => { save.reset(); setEditing(q.id) }} disabled={busy}>Edit</Button>
                        <Button variant="ghost" onClick={() => onDeleteQuestion(q)} disabled={busy}>Delete</Button>
                      </div>
                    )}
                  </div>
                  {open.has(q.id) && (
                    <div className="mt-3 space-y-3 border-l-2 border-rule pl-4 text-sm">
                      <p><span className="text-muted">Reference answer: </span>{q.reference_answer || '–'}</p>
                      {q.evidence.map((e) => (
                        <blockquote key={e.id} className="max-w-[80ch]">
                          <p className="text-ink">“{e.quote}”</p>
                          <footer className="mt-0.5 text-xs text-muted">
                            {docName(e.document_id)}, page {e.page_number}, characters {e.start_char}–{e.end_char}
                          </footer>
                        </blockquote>
                      ))}
                      {q.notes && <p className="text-muted">{q.notes}</p>}
                    </div>
                  )}
                </>
              )}
            </li>
          ))}
        </ol>
      </Section>
    </>
  )
}
