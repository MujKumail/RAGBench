import { useState } from 'react'
import { Link, useNavigate } from 'react-router'
import { createDataset, importDataset, listDatasets } from '../api/endpoints'
import type { Dataset } from '../api/types'
import {
  Button,
  EmptyState,
  ErrorNotice,
  Field,
  Icon,
  Loading,
  PageHeader,
  Panel,
  ProgressBar,
  Section,
  TextInput
} from '../components/ui'
import { useAction } from '../hooks/useAction'
import { useAsync } from '../hooks/useAsync'
import { dateTime } from '../lib/format'
import { table } from '../lib/table'

async function readJsonFile(file: File): Promise<unknown> {
  try {
    return JSON.parse(await file.text())
  } catch {
    throw new Error('That file is not valid JSON.')
  }
}

export function DatasetsPage() {
  const navigate = useNavigate()
  const datasets = useAsync(listDatasets)
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')

  const create = useAction(() => createDataset(name.trim(), description.trim()))
  const importer = useAction(async (file: File) => importDataset(await readJsonFile(file)))

  async function onCreate(e: React.FormEvent) {
    e.preventDefault()
    const ds = await create.run()
    if (ds) navigate(`/datasets/${ds.id}`)
  }

  async function onImport(file: File | undefined) {
    if (!file) return
    const ds: Dataset | undefined = await importer.run(file)
    if (ds) navigate(`/datasets/${ds.id}`)
  }

  const importError = importer.error

  return (
    <>
      <PageHeader
        title="Evaluation datasets"
        description="Questions with evidence passages checked against the PDF. A version used by an experiment is locked so its scores stay meaningful; edit a new version instead."
      />

      <Section title="Versions">
        {datasets.loading && <Loading />}
        {datasets.error && <ErrorNotice message={datasets.error} onRetry={datasets.reload} />}
        {datasets.data?.length === 0 && (
          <EmptyState title="No datasets yet">Create one below, or import a dataset JSON file.</EmptyState>
        )}
        {datasets.data && datasets.data.length > 0 && (
          <div className={table.wrap}>
            <table className={table.table}>
              <thead>
                <tr>
                  <th className={table.th}>Dataset</th>
                  <th className={table.thNum}>Questions</th>
                  <th className={`${table.th} w-56`}>Verified</th>
                  <th className={table.th}>State</th>
                  <th className={table.th}>Created</th>
                </tr>
              </thead>
              <tbody>
                {datasets.data.map((d) => (
                  <tr key={d.id}>
                    <td className={table.td}>
                      <Link to={`/datasets/${d.id}`} className="font-medium text-link hover:underline">
                        {d.name} v{d.version}
                      </Link>
                    </td>
                    <td className={table.tdNum}>{d.question_count}</td>
                    <td className={table.td}>
                      <div className="flex items-center gap-3">
                        <span className="tabular w-12 text-right">{d.verified_count}/{d.question_count}</span>
                        <ProgressBar value={d.verified_count} max={d.question_count} label={`Verified questions in ${d.name} v${d.version}`} />
                      </div>
                    </td>
                    <td className={table.td}>
                      {d.locked ? (
                        <span className="inline-flex items-center gap-1 text-muted"><Icon name="clock" /> Locked</span>
                      ) : (
                        <span className="text-ink">Editable</span>
                      )}
                    </td>
                    <td className={`${table.td} whitespace-nowrap text-muted`}>{dateTime(d.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Section>

      <div className="grid gap-8 lg:grid-cols-2">
        <Section title="Create a dataset">
          <Panel>
            <form onSubmit={onCreate} className="space-y-3">
              <Field label="Name">
                <TextInput required maxLength={200} value={name} onChange={(e) => setName(e.target.value)} />
              </Field>
              <Field label="Description">
                <TextInput value={description} onChange={(e) => setDescription(e.target.value)} />
              </Field>
              {create.error && <ErrorNotice message={create.error} />}
              <Button type="submit" variant="primary" pending={create.pending} disabled={!name.trim()}>
                Create dataset
              </Button>
            </form>
          </Panel>
        </Section>
        <Section title="Import a JSON file">
          <Panel>
            <p className="mb-3 text-sm text-muted">
              The format of “Export JSON”. Evidence refers to PDFs by their SHA-256, so upload the PDFs first. Importing a name that exists creates its next version. Nothing is saved if any quote fails to match.
            </p>
            <Field label="Dataset file">
              <TextInput type="file" accept="application/json,.json" disabled={importer.pending} onChange={(e) => onImport(e.target.files?.[0])} />
            </Field>
            {importer.pending && <Loading label="Importing and checking every quote…" />}
            {importError && <div className="mt-3"><ErrorNotice message={importError} /></div>}
          </Panel>
        </Section>
      </div>
    </>
  )
}
