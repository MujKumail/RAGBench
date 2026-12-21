import { useState } from 'react'
import { Link, useNavigate } from 'react-router'
import { createExperiment, listDatasets, listExperiments } from '../api/endpoints'
import {
  Button,
  EmptyState,
  ErrorNotice,
  Field,
  Loading,
  PageHeader,
  Panel,
  Section,
  Select,
  TextInput
} from '../components/ui'
import { useAction } from '../hooks/useAction'
import { useAsync } from '../hooks/useAsync'
import { dateTime } from '../lib/format'
import { table } from '../lib/table'

export function ExperimentsPage() {
  const navigate = useNavigate()
  const experiments = useAsync(listExperiments)
  const datasets = useAsync(listDatasets)
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [datasetChoice, setDatasetChoice] = useState<number | null>(null)

  // Default to the dataset version with the most verified questions.
  const best = datasets.data?.slice().sort((a, b) => b.verified_count - a.verified_count)[0]
  const datasetId = datasetChoice ?? best?.id ?? null

  const create = useAction(() =>
    createExperiment({ name: name.trim(), description: description.trim(), dataset_id: datasetId! }),
  )

  async function onCreate(e: React.FormEvent) {
    e.preventDefault()
    const exp = await create.run()
    if (exp) navigate(`/experiments/${exp.id}`)
  }

  return (
    <>
      <PageHeader
        title="Experiments"
        description="An experiment is one question about the pipeline (for example, “does reranking help?”), answered by runs that differ only in the setting being studied."
      />

      <Section title="All experiments">
        {experiments.loading && <Loading />}
        {experiments.error && <ErrorNotice message={experiments.error} onRetry={experiments.reload} />}
        {experiments.data?.length === 0 && <EmptyState title="No experiments yet">Create one below.</EmptyState>}
        {experiments.data && experiments.data.length > 0 && (
          <div className={table.wrap}>
            <table className={table.table}>
              <thead>
                <tr>
                  <th className={table.th}>Experiment</th>
                  <th className={table.th}>Dataset</th>
                  <th className={table.thNum}>Runs</th>
                  <th className={table.th}>Created</th>
                </tr>
              </thead>
              <tbody>
                {experiments.data.map((e) => (
                  <tr key={e.id}>
                    <td className={table.td}>
                      <Link to={`/experiments/${e.id}`} className="font-medium text-link hover:underline">{e.name}</Link>
                      {e.description && <p className="mt-0.5 max-w-[70ch] text-sm text-muted">{e.description}</p>}
                    </td>
                    <td className={`${table.td} whitespace-nowrap`}>{e.dataset_name} v{e.dataset_version}</td>
                    <td className={table.tdNum}>{e.run_count}</td>
                    <td className={`${table.td} whitespace-nowrap text-muted`}>{dateTime(e.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Section>

      <Section title="New experiment" description="Runs are added on the experiment’s page. Its dataset version locks when the first run starts.">
        <Panel className="max-w-2xl">
          <form onSubmit={onCreate} className="space-y-3">
            <Field label="Name">
              <TextInput required maxLength={200} value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. chunk size study" />
            </Field>
            <Field label="Research question" hint="What this experiment should find out.">
              <TextInput value={description} onChange={(e) => setDescription(e.target.value)} />
            </Field>
            <Field label="Dataset version">
              <Select value={datasetId ?? ''} onChange={(e) => setDatasetChoice(Number(e.target.value))}>
                {datasets.data?.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} v{d.version} ({d.verified_count}/{d.question_count} verified)
                  </option>
                ))}
              </Select>
            </Field>
            {create.error && <ErrorNotice message={create.error} />}
            <Button type="submit" variant="primary" pending={create.pending} disabled={!name.trim() || !datasetId}>
              Create experiment
            </Button>
          </form>
        </Panel>
      </Section>
    </>
  )
}
