import { useRef, useState } from 'react'
import { Link } from 'react-router'
import { deleteDocument, listDocuments, uploadDocument } from '../api/endpoints'
import type { DocumentInfo } from '../api/types'
import {
  Button,
  EmptyState,
  ErrorNotice,
  Field,
  Loading,
  Notice,
  PageHeader,
  Panel,
  Section,
  TextInput
} from '../components/ui'
import { useAction } from '../hooks/useAction'
import { useAsync } from '../hooks/useAsync'
import { bytes, dateTime } from '../lib/format'
import { table } from '../lib/table'

const MAX_MB = 25

export function DocumentsPage() {
  const documents = useAsync(listDocuments)
  const fileInput = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null)
  const [chunkSize, setChunkSize] = useState(400)
  const [chunkOverlap, setChunkOverlap] = useState(80)

  const upload = useAction(
    (f: File) => uploadDocument(f, chunkSize, chunkOverlap),
    (doc: DocumentInfo) => `Uploaded ${doc.filename}: ${doc.page_count} pages, ${doc.chunk_sets[0]?.chunk_count ?? 0} chunks.`,
  )
  const remove = useAction((doc: DocumentInfo) => deleteDocument(doc.id), () => 'Document deleted.')

  async function onUpload(event: React.FormEvent) {
    event.preventDefault()
    if (!file) return
    if (await upload.run(file)) {
      setFile(null)
      if (fileInput.current) fileInput.current.value = ''
      documents.reload()
    }
  }

  async function onDelete(doc: DocumentInfo) {
    if (!window.confirm(`Delete ${doc.filename}, its chunks and its search indexes?`)) return
    if ((await remove.run(doc)) !== undefined) documents.reload()
  }

  const tooBig = file !== null && file.size > MAX_MB * 1024 * 1024

  return (
    <>
      <PageHeader
        title="Documents"
        description="PDFs the system retrieves from. Text is extracted per page and split into chunks; each chunk size gets its own search index."
      />

      <Section title="Upload a PDF">
        <Panel>
          <form onSubmit={onUpload} className="grid gap-4 md:grid-cols-[2fr_1fr_1fr_auto] md:items-end">
            <Field label="PDF file" hint={`Text-based PDFs up to ${MAX_MB} MB. Scanned pages have no text to extract.`}>
              <TextInput
                ref={fileInput}
                type="file"
                accept="application/pdf,.pdf"
                onChange={(e) => {
                  setFile(e.target.files?.[0] ?? null)
                  upload.reset()
                }}
              />
            </Field>
            <Field label="Chunk size" hint="Characters, 50–4000">
              <TextInput type="number" min={50} max={4000} value={chunkSize} onChange={(e) => setChunkSize(Number(e.target.value))} />
            </Field>
            <Field label="Overlap" hint="Characters shared by neighbours">
              <TextInput type="number" min={0} value={chunkOverlap} onChange={(e) => setChunkOverlap(Number(e.target.value))} />
            </Field>
            <Button type="submit" variant="primary" pending={upload.pending} disabled={!file || tooBig}>
              {upload.pending ? 'Uploading…' : 'Upload'}
            </Button>
          </form>
          <div className="mt-4 space-y-2">
            {tooBig && <Notice tone="warning">This file is over {MAX_MB} MB; the server will refuse it.</Notice>}
            {upload.error && <ErrorNotice message={upload.error} />}
            {upload.success && <Notice tone="success">{upload.success}</Notice>}
          </div>
        </Panel>
      </Section>

      <Section title="Library">
        {remove.error && <div className="mb-3"><ErrorNotice message={remove.error} /></div>}
        {documents.loading && <Loading />}
        {documents.error && <ErrorNotice message={documents.error} onRetry={documents.reload} />}
        {documents.data?.length === 0 && (
          <EmptyState title="No documents yet">Upload a PDF above to start building a retrieval corpus.</EmptyState>
        )}
        {documents.data && documents.data.length > 0 && (
          <div className={table.wrap}>
            <table className={table.table}>
              <thead>
                <tr>
                  <th className={table.th}>File</th>
                  <th className={table.thNum}>Pages</th>
                  <th className={table.thNum}>Size</th>
                  <th className={table.th}>Chunk sets</th>
                  <th className={table.th}>Uploaded</th>
                  <th className={table.th}><span className="sr-only">Actions</span></th>
                </tr>
              </thead>
              <tbody>
                {documents.data.map((doc) => (
                  <tr key={doc.id}>
                    <td className={table.td}>
                      <Link to={`/documents/${doc.id}`} className="font-medium text-link hover:underline">
                        {doc.filename}
                      </Link>
                    </td>
                    <td className={table.tdNum}>
                      {doc.page_count}
                      {doc.empty_page_count > 0 && <span className="text-muted"> ({doc.empty_page_count} empty)</span>}
                    </td>
                    <td className={table.tdNum}>{bytes(doc.file_size_bytes)}</td>
                    <td className={`${table.td} tabular`}>
                      {doc.chunk_sets.map((c) => `${c.chunk_size}/${c.chunk_overlap}`).join(', ')}
                    </td>
                    <td className={`${table.td} whitespace-nowrap text-muted`}>{dateTime(doc.created_at)}</td>
                    <td className={`${table.td} text-right`}>
                      <Button variant="danger" onClick={() => onDelete(doc)} pending={remove.pending}>
                        Delete
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Section>
    </>
  )
}
