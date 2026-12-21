import { useState } from 'react'
import type { DocumentInfo, Question, QuestionIn } from '../api/types'
import { EvidencePicker } from './EvidencePicker'
import { Button, Checkbox, ErrorNotice, Field, Select, TextArea, TextInput } from './ui'

interface EvidenceRow {
  document_id: number
  page_number: number
  quote: string
}

/**
 * Add or edit a question. Evidence quotes are checked by the server against the page
 * text (must occur exactly once), so errors come back with the exact reason.
 */
export function QuestionForm({
  initial,
  documents,
  onSubmit,
  onCancel,
  pending,
  error,
  submitLabel,
}: {
  initial?: Question
  documents: DocumentInfo[]
  onSubmit: (body: QuestionIn) => void
  onCancel?: () => void
  pending: boolean
  error: string | null
  submitLabel: string
}) {
  const [key, setKey] = useState(initial?.question_key ?? '')
  const [question, setQuestion] = useState(initial?.question ?? '')
  const [reference, setReference] = useState(initial?.reference_answer ?? '')
  const [answerable, setAnswerable] = useState(initial?.answerable ?? true)
  const [category, setCategory] = useState(initial?.category ?? '')
  const [verified, setVerified] = useState(initial?.verified ?? false)
  const [notes, setNotes] = useState(initial?.notes ?? '')
  const [evidence, setEvidence] = useState<EvidenceRow[]>(
    initial?.evidence.map((e) => ({ document_id: e.document_id, page_number: e.page_number, quote: e.quote })) ?? [],
  )
  const firstDoc = documents[0]?.id ?? 0
  // New questions start with the page reader open; existing ones open it on their first passage.
  const [picking, setPicking] = useState(!initial && documents.length > 0)

  function updateRow(i: number, patch: Partial<EvidenceRow>) {
    setEvidence((rows) => rows.map((r, j) => (j === i ? { ...r, ...patch } : r)))
  }

  function submit(e: React.FormEvent) {
    e.preventDefault()
    onSubmit({
      question_key: key.trim(),
      question: question.trim(),
      reference_answer: reference.trim(),
      answerable,
      category: category.trim(),
      verified,
      notes: notes.trim(),
      evidence: answerable ? evidence.filter((r) => r.quote.trim()) : [],
    })
  }

  return (
    <form onSubmit={submit} className="space-y-4">
      <div className="grid gap-4 md:grid-cols-[160px_1fr]">
        <Field label="Key" hint="Letters, digits, . _ -">
          <TextInput required value={key} onChange={(e) => setKey(e.target.value)} pattern="[A-Za-z0-9_.\-]{1,50}" />
        </Field>
        <Field label="Question">
          <TextInput required value={question} onChange={(e) => setQuestion(e.target.value)} />
        </Field>
      </div>
      <Field label="Reference answer" hint="What a correct answer says. Used by the judge for answer correctness.">
        <TextArea rows={2} value={reference} onChange={(e) => setReference(e.target.value)} />
      </Field>
      <div className="grid gap-4 md:grid-cols-3">
        <Checkbox
          label="Answerable from the documents"
          hint="Untick for questions the system should decline."
          checked={answerable}
          onChange={(e) => setAnswerable(e.target.checked)}
        />
        <Checkbox
          label="Verified"
          hint="A person checked it against the PDF and the evidence is complete."
          checked={verified}
          onChange={(e) => setVerified(e.target.checked)}
        />
        <Field label="Category">
          <TextInput value={category} onChange={(e) => setCategory(e.target.value)} placeholder="single_fact, list, table…" />
        </Field>
      </div>

      {answerable && (
        <fieldset className="space-y-3">
          <legend className="text-sm font-medium text-ink">Evidence passages</legend>
          <p className="text-xs text-muted">
            Select each passage in the page text below (or type it exactly as extracted; whitespace may differ). Add every passage that answers the question, not just one.
          </p>
          {picking ? (
            <EvidencePicker
              documents={documents}
              initial={evidence[0] ?? initial?.evidence[0]}
              chosen={evidence}
              onAdd={(row) => setEvidence((rows) => [...rows, row])}
            />
          ) : (
            documents.length > 0 && (
              <Button onClick={() => setPicking(true)}>
                {evidence.length ? 'Check or add passages in the page text' : 'Pick a passage from the page text'}
              </Button>
            )
          )}
          {evidence.map((row, i) => (
            <div key={i} className="grid gap-3 rounded-md border border-rule p-3 md:grid-cols-[1fr_90px_auto]">
              <Field label="Document">
                <Select value={row.document_id} onChange={(e) => updateRow(i, { document_id: Number(e.target.value) })}>
                  {documents.map((d) => (
                    <option key={d.id} value={d.id}>{d.filename}</option>
                  ))}
                </Select>
              </Field>
              <Field label="Page">
                <TextInput type="number" min={1} value={row.page_number} onChange={(e) => updateRow(i, { page_number: Number(e.target.value) })} />
              </Field>
              <div className="flex items-end">
                <Button variant="ghost" onClick={() => setEvidence((rows) => rows.filter((_, j) => j !== i))}>
                  Remove
                </Button>
              </div>
              <Field label="Quote" className="md:col-span-3">
                <TextArea rows={2} value={row.quote} onChange={(e) => updateRow(i, { quote: e.target.value })} />
              </Field>
            </div>
          ))}
          <Button
            disabled={!firstDoc}
            onClick={() => setEvidence((rows) => [...rows, { document_id: firstDoc, page_number: 1, quote: '' }])}
          >
            Type a passage instead
          </Button>
        </fieldset>
      )}

      <Field label="Notes">
        <TextInput value={notes} onChange={(e) => setNotes(e.target.value)} />
      </Field>
      {error && <ErrorNotice message={error} />}
      <div className="flex gap-2">
        <Button type="submit" variant="primary" pending={pending}>{submitLabel}</Button>
        {onCancel && <Button onClick={onCancel}>Cancel</Button>}
      </div>
    </form>
  )
}
