import { useState } from 'react'
import { draftQuestions } from '../api/endpoints'
import type { DocumentInfo, DraftResult } from '../api/types'
import { useAction } from '../hooks/useAction'
import { Button, ErrorNotice, Field, Notice, Panel, Select } from './ui'

/**
 * Ask the LLM to draft questions from one page. The server checks each evidence quote
 * against the page and saves the questions unverified; a person still has to check them.
 */
export function DraftQuestions({
  datasetId,
  documents,
  onDone,
  onClose,
}: {
  datasetId: number
  documents: DocumentInfo[]
  onDone: () => void
  onClose: () => void
}) {
  const [docId, setDocId] = useState(documents[0]?.id ?? 0)
  const [page, setPage] = useState(1)
  const [count, setCount] = useState(3)
  const [result, setResult] = useState<DraftResult | null>(null)
  const draft = useAction(() => draftQuestions(datasetId, { document_id: docId, page_number: page, count }))
  const doc = documents.find((d) => d.id === docId)

  async function run() {
    const r = await draft.run()
    if (r) {
      setResult(r)
      onDone()
    }
  }

  return (
    <Panel className="mb-6 space-y-4">
      <div>
        <h3 className="font-semibold text-ink">Draft questions with AI</h3>
        <p className="mt-1 max-w-[75ch] text-sm text-muted">
          The answer model reads one page and suggests questions, answers and the passage that holds each answer.
          Every passage is checked against the page, and the questions are saved as <strong className="font-medium text-ink">unverified</strong>:
          read each one against the PDF, add any other passages that also answer it, then mark it verified.
        </p>
      </div>
      <div className="grid gap-3 sm:grid-cols-[2fr_1fr_1fr]">
        <Field label="Document">
          <Select value={docId} onChange={(e) => { setDocId(Number(e.target.value)); setPage(1) }}>
            {documents.map((d) => <option key={d.id} value={d.id}>{d.filename}</option>)}
          </Select>
        </Field>
        <Field label="Page">
          <Select value={page} onChange={(e) => setPage(Number(e.target.value))}>
            {Array.from({ length: doc?.page_count ?? 0 }, (_, i) => <option key={i + 1} value={i + 1}>{i + 1}</option>)}
          </Select>
        </Field>
        <Field label="How many">
          <Select value={count} onChange={(e) => setCount(Number(e.target.value))}>
            {[1, 2, 3, 4, 5].map((n) => <option key={n} value={n}>{n}</option>)}
          </Select>
        </Field>
      </div>
      <div className="flex flex-wrap items-center gap-3">
        <Button variant="primary" onClick={run} pending={draft.pending} disabled={!docId}>Draft questions</Button>
        <span className="text-sm text-muted">1 LLM request. Drafting again for the same page is free while nothing changed.</span>
        <Button variant="ghost" onClick={onClose} className="ml-auto">Close</Button>
      </div>
      {draft.error && <ErrorNotice message={draft.error} />}
      {result && (
        <div className="space-y-2">
          <Notice tone={result.added.length ? 'success' : 'warning'}>
            {result.added.length
              ? `Added ${result.added.length} unverified question${result.added.length > 1 ? 's' : ''} (${result.added.map((q) => q.question_key).join(', ')}). Check each one against the PDF before marking it verified.`
              : 'No questions were added.'}
            {result.cached && ' This reply was saved earlier, so no request was sent.'}
          </Notice>
          {result.page_truncated && <Notice tone="info">The page is long; only its first part was sent to the model.</Notice>}
          {result.rejected.length > 0 && (
            <div className="text-sm">
              <p className="text-muted">Left out:</p>
              <ul className="mt-1 list-disc space-y-1 pl-5">
                {result.rejected.map((r) => (
                  <li key={r.question}><span className="text-ink">{r.question}</span> <span className="text-muted">({r.reason})</span></li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </Panel>
  )
}
