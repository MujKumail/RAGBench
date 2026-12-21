import { useCallback, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { getPages } from '../api/endpoints'
import type { DocumentInfo } from '../api/types'
import { useAsync } from '../hooks/useAsync'
import { findQuote, pagesContaining } from '../lib/questions'
import { Button, ErrorNotice, Field, Icon, Loading, Select, TextInput } from './ui'

export interface PickedEvidence {
  document_id: number
  page_number: number
  quote: string
}

/** Page text with the given spans marked. */
function MarkedText({ text, spans }: { text: string; spans: [number, number][] }) {
  const parts: ReactNode[] = []
  let at = 0
  for (const [start, end] of [...spans].sort((a, b) => a[0] - b[0])) {
    if (start < at) continue
    parts.push(text.slice(at, start))
    parts.push(<mark key={start} className="rounded-sm bg-good-wash text-ink">{text.slice(start, end)}</mark>)
    at = end
  }
  parts.push(text.slice(at))
  return <>{parts}</>
}

/**
 * Read a document page by page and select a passage with the mouse to add it as evidence.
 * The selection is checked the way the server checks it: it must occur exactly once on
 * the page. Passages already chosen are highlighted.
 */
export function EvidencePicker({
  documents,
  initial,
  chosen,
  onAdd,
}: {
  documents: DocumentInfo[]
  initial?: { document_id: number; page_number: number }
  chosen: PickedEvidence[]
  onAdd: (evidence: PickedEvidence) => void
}) {
  const [docId, setDocId] = useState(initial?.document_id ?? documents[0]?.id ?? 0)
  const [pageNumber, setPageNumber] = useState(initial?.page_number ?? 1)
  const [selection, setSelection] = useState('')
  const [search, setSearch] = useState('')
  const box = useRef<HTMLDivElement>(null)

  const pages = useAsync(useCallback(() => getPages(docId), [docId]))
  const page = pages.data?.find((p) => p.page_number === pageNumber)
  const pageCount = pages.data?.length ?? 0
  const found = search ? pagesContaining(pages.data ?? [], search) : []
  const marks = page
    ? chosen.filter((e) => e.document_id === docId && e.page_number === pageNumber).flatMap((e) => findQuote(page.text, e.quote))
    : []
  const matches = page && selection ? findQuote(page.text, selection).length : 0

  function goTo(n: number) {
    setPageNumber(n)
    setSelection('')
    box.current?.scrollTo?.({ top: 0 })
  }

  function readSelection() {
    const sel = window.getSelection()
    if (!sel || sel.rangeCount === 0 || !box.current) return
    const range = sel.getRangeAt(0)
    if (!box.current.contains(range.commonAncestorContainer)) return
    setSelection(sel.toString().trim())
  }

  function add() {
    onAdd({ document_id: docId, page_number: pageNumber, quote: selection })
    setSelection('')
    window.getSelection()?.removeAllRanges()
  }

  return (
    <div className="space-y-3 rounded-md border border-rule bg-surface-2 p-3">
      <div className="grid gap-3 sm:grid-cols-[1fr_auto_1fr] sm:items-end">
        <Field label="Document">
          <Select value={docId} onChange={(e) => { setDocId(Number(e.target.value)); goTo(1) }}>
            {documents.map((d) => <option key={d.id} value={d.id}>{d.filename}</option>)}
          </Select>
        </Field>
        <div className="flex items-center gap-1" role="group" aria-label="Page">
          <Button variant="ghost" aria-label="Previous page" disabled={pageNumber <= 1} onClick={() => goTo(pageNumber - 1)}>←</Button>
          <span className="px-1 text-sm whitespace-nowrap tabular">Page {pageNumber} of {pageCount || '…'}</span>
          <Button variant="ghost" aria-label="Next page" disabled={pageNumber >= pageCount} onClick={() => goTo(pageNumber + 1)}>→</Button>
        </div>
        <Field label="Find the page that mentions…">
          <TextInput value={search} placeholder="e.g. dense passage retriever" onChange={(e) => setSearch(e.target.value)} />
        </Field>
      </div>
      {search.trim().length >= 3 && (
        <p className="text-sm">
          {found.length === 0 ? (
            <span className="text-muted">No page contains that exact text.</span>
          ) : (
            <>
              <span className="text-muted">Found on page{found.length > 1 ? 's' : ''} </span>
              {found.map((n, i) => (
                <span key={n}>
                  {i > 0 && ', '}
                  <button type="button" onClick={() => goTo(n)} className={`text-link hover:underline ${n === pageNumber ? 'font-semibold' : ''}`}>
                    {n}
                  </button>
                </span>
              ))}
            </>
          )}
        </p>
      )}

      {pages.loading && <Loading label="Loading pages…" />}
      {pages.error && <ErrorNotice message={pages.error} onRetry={pages.reload} />}
      {page && (
        <>
          <p className="text-xs text-muted">Select the passage that answers the question with your mouse. Passages you already added are highlighted.</p>
          <div
            ref={box}
            onMouseUp={readSelection}
            onKeyUp={readSelection}
            tabIndex={0}
            aria-label={`Text of page ${pageNumber}`}
            className="max-h-80 overflow-auto rounded border border-rule bg-surface p-3 text-sm leading-6 whitespace-pre-wrap text-ink"
          >
            {page.is_empty ? <span className="text-muted">This page has no text.</span> : <MarkedText text={page.text} spans={marks} />}
          </div>
        </>
      )}

      {selection && (
        <div className="space-y-2 rounded border border-rule bg-surface p-3 text-sm" aria-live="polite">
          <p className="line-clamp-3 text-ink">“{selection}”</p>
          {matches === 1 ? (
            <div className="flex flex-wrap items-center gap-3">
              <span className="inline-flex items-center gap-1 text-good-ink"><Icon name="check" /> Found once on this page</span>
              <Button variant="primary" onClick={add}>Add as evidence</Button>
            </div>
          ) : (
            <p className="flex items-center gap-1 text-warning-ink">
              <Icon name="alert" />
              {matches > 1
                ? `Appears ${matches} times on this page; select a longer passage so it is unique.`
                : 'Not found on this page as selected; select text from this page only.'}
            </p>
          )}
        </div>
      )}
    </div>
  )
}
