import { useCallback, useState } from 'react'
import { useParams } from 'react-router'
import { buildIndex, createChunkSet, getDocument, getModels, getPages, listIndexes } from '../api/endpoints'
import type { IndexInfo } from '../api/types'
import {
  Button,
  ErrorNotice,
  Field,
  Loading,
  Notice,
  PageHeader,
  Panel,
  Section,
  Select,
  TextInput
} from '../components/ui'
import { useAction } from '../hooks/useAction'
import { useAsync } from '../hooks/useAsync'
import { bytes, dateTime } from '../lib/format'
import { table } from '../lib/table'

export function DocumentDetailPage() {
  const id = Number(useParams().id)
  const doc = useAsync(useCallback(() => getDocument(id), [id]))
  const indexes = useAsync(useCallback(() => listIndexes(id), [id]))
  const pages = useAsync(useCallback(() => getPages(id), [id]))
  const models = useAsync(getModels)

  const [chunkSize, setChunkSize] = useState(200)
  const [chunkOverlap, setChunkOverlap] = useState(40)
  const [indexModel, setIndexModel] = useState('')
  const [indexChunkSet, setIndexChunkSet] = useState('')
  const [pageNumber, setPageNumber] = useState(1)

  const addChunkSet = useAction(
    () => createChunkSet(id, chunkSize, chunkOverlap),
    () => `Chunk set ${chunkSize}/${chunkOverlap} is ready.`,
  )
  const build = useAction(buildIndex, (r: IndexInfo) =>
    r.built_now
      ? `Built ${r.embedding_model} index over ${r.num_vectors} chunks in ${r.build_seconds.toFixed(1)} s.`
      : `That index already exists (${r.num_vectors} chunks).`,
  )

  if (doc.loading) return <Loading />
  if (doc.error || !doc.data) return <ErrorNotice message={doc.error ?? 'Not found'} onRetry={doc.reload} />
  const d = doc.data
  const model = indexModel || models.data?.embedding_models[0]?.key || ''
  const chunkSetKey = indexChunkSet || (d.chunk_sets[0] ? `${d.chunk_sets[0].chunk_size}/${d.chunk_sets[0].chunk_overlap}` : '')
  const page = pages.data?.find((p) => p.page_number === pageNumber)

  async function onAddChunkSet(e: React.FormEvent) {
    e.preventDefault()
    if ((await addChunkSet.run()) !== undefined) doc.reload()
  }

  async function onBuild(e: React.FormEvent) {
    e.preventDefault()
    const [size, overlap] = chunkSetKey.split('/').map(Number)
    const result = await build.run({ document_id: id, embedding_model: model, chunk_size: size, chunk_overlap: overlap })
    if (result) indexes.reload()
  }

  return (
    <>
      <PageHeader
        title={d.filename}
        back={{ to: '/documents', label: 'Documents' }}
        description={`${d.page_count} pages, ${bytes(d.file_size_bytes)}, uploaded ${dateTime(d.created_at)}.`}
      />

      <Section
        title="Chunk sets"
        description="The same text split at different sizes. Experiments create missing chunk sets automatically; adding one here lets you inspect it first."
      >
        <div className="grid gap-6 lg:grid-cols-[1fr_320px]">
          <div className={table.wrap}>
            <table className={table.table}>
              <thead>
                <tr>
                  <th className={table.th}>Size / overlap</th>
                  <th className={table.thNum}>Chunks</th>
                  <th className={table.th}>Strategy</th>
                  <th className={table.th}>Created</th>
                </tr>
              </thead>
              <tbody>
                {d.chunk_sets.map((c) => (
                  <tr key={c.id}>
                    <td className={`${table.td} tabular`}>{c.chunk_size} / {c.chunk_overlap}</td>
                    <td className={table.tdNum}>{c.chunk_count}</td>
                    <td className={`${table.td} text-muted`}>{c.strategy}</td>
                    <td className={`${table.td} text-muted`}>{dateTime(c.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Panel>
            <form onSubmit={onAddChunkSet} className="space-y-3">
              <div className="grid grid-cols-2 gap-3">
                <Field label="Chunk size">
                  <TextInput type="number" min={50} max={4000} value={chunkSize} onChange={(e) => setChunkSize(Number(e.target.value))} />
                </Field>
                <Field label="Overlap">
                  <TextInput type="number" min={0} value={chunkOverlap} onChange={(e) => setChunkOverlap(Number(e.target.value))} />
                </Field>
              </div>
              <Button type="submit" pending={addChunkSet.pending}>Add chunk set</Button>
              {addChunkSet.error && <ErrorNotice message={addChunkSet.error} />}
              {addChunkSet.success && <Notice tone="success">{addChunkSet.success}</Notice>}
            </form>
          </Panel>
        </div>
      </Section>

      <Section
        title="Search indexes"
        description="One FAISS index per chunk set and embedding model. Building one embeds every chunk on the CPU, which can take a minute."
      >
        <div className="grid gap-6 lg:grid-cols-[1fr_320px]">
          <div>
            {indexes.loading && <Loading />}
            {indexes.error && <ErrorNotice message={indexes.error} onRetry={indexes.reload} />}
            {indexes.data && indexes.data.length === 0 && <p className="text-sm text-muted">No indexes yet.</p>}
            {indexes.data && indexes.data.length > 0 && (
              <div className={table.wrap}>
                <table className={table.table}>
                  <thead>
                    <tr>
                      <th className={table.th}>Embedding model</th>
                      <th className={table.th}>Chunks</th>
                      <th className={table.thNum}>Vectors</th>
                      <th className={table.thNum}>Build time</th>
                    </tr>
                  </thead>
                  <tbody>
                    {indexes.data.map((ix) => (
                      <tr key={ix.id}>
                        <td className={table.td}>
                          {ix.embedding_model}
                          <span className="block text-xs text-muted">revision {ix.model_revision.slice(0, 10)}</span>
                        </td>
                        <td className={`${table.td} tabular`}>{ix.chunk_size} / {ix.chunk_overlap}</td>
                        <td className={table.tdNum}>{ix.num_vectors}</td>
                        <td className={table.tdNum}>{ix.build_seconds.toFixed(1)} s</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
          <Panel>
            <form onSubmit={onBuild} className="space-y-3">
              <Field label="Embedding model">
                <Select value={model} onChange={(e) => setIndexModel(e.target.value)}>
                  {models.data?.embedding_models.map((m) => (
                    <option key={m.key} value={m.key}>{m.key} ({m.dimension} dims)</option>
                  ))}
                </Select>
              </Field>
              <Field label="Chunk set">
                <Select value={chunkSetKey} onChange={(e) => setIndexChunkSet(e.target.value)}>
                  {d.chunk_sets.map((c) => (
                    <option key={c.id} value={`${c.chunk_size}/${c.chunk_overlap}`}>
                      {c.chunk_size} / {c.chunk_overlap}
                    </option>
                  ))}
                </Select>
              </Field>
              <Button type="submit" pending={build.pending} disabled={!model || !chunkSetKey}>
                {build.pending ? 'Building…' : 'Build index'}
              </Button>
              {build.error && <ErrorNotice message={build.error} />}
              {build.success && <Notice tone="success">{build.success}</Notice>}
            </form>
          </Panel>
        </div>
      </Section>

      <Section title="Extracted text" description="What retrieval actually sees. Use it to copy exact quotes for ground-truth evidence.">
        {pages.loading && <Loading />}
        {pages.error && <ErrorNotice message={pages.error} onRetry={pages.reload} />}
        {pages.data && (
          <>
            <div className="mb-3 flex items-center gap-3">
              <Field label="Page" className="w-32">
                <Select value={pageNumber} onChange={(e) => setPageNumber(Number(e.target.value))}>
                  {pages.data.map((p) => (
                    <option key={p.page_number} value={p.page_number}>
                      {p.page_number}{p.is_empty ? ' (empty)' : ''}
                    </option>
                  ))}
                </Select>
              </Field>
              {page && <span className="mt-5 text-sm text-muted">{page.char_count} characters</span>}
            </div>
            <Panel className="max-h-[420px] overflow-y-auto">
              <p className="max-w-[80ch] text-[0.9375rem] leading-relaxed whitespace-pre-wrap">
                {page?.text || <span className="text-muted">No text on this page.</span>}
              </p>
            </Panel>
          </>
        )}
      </Section>
    </>
  )
}
