/**
 * Smoke test: every page renders real API responses (captured from the dev backend into
 * src/test/fixtures) without crashing, without an error notice and without React warnings.
 */
import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import * as api from './api/endpoints'
import * as health from './api/health'
import { AppRoutes } from './App'
import comparison from './test/fixtures/comparison.json'
import dataset from './test/fixtures/dataset.json'
import datasets from './test/fixtures/datasets.json'
import document from './test/fixtures/document.json'
import documents from './test/fixtures/documents.json'
import experiment from './test/fixtures/experiment.json'
import experiments from './test/fixtures/experiments.json'
import healthFixture from './test/fixtures/health.json'
import indexes from './test/fixtures/indexes.json'
import models from './test/fixtures/models.json'
import pages from './test/fixtures/pages.json'
import prompts from './test/fixtures/prompts.json'
import results from './test/fixtures/results.json'
import run from './test/fixtures/run.json'
import workflow from './test/fixtures/workflow.json'

vi.mock('./api/endpoints')
vi.mock('./api/health')

// The JSON fixtures are real API responses; cast them to what each endpoint returns.
type Returns<F extends (...args: never[]) => unknown> = Awaited<ReturnType<F>>

beforeEach(() => {
  vi.mocked(health.getHealth).mockResolvedValue(healthFixture as Returns<typeof health.getHealth>)
  vi.mocked(api.listDocuments).mockResolvedValue(documents as Returns<typeof api.listDocuments>)
  vi.mocked(api.getDocument).mockResolvedValue(document as Returns<typeof api.getDocument>)
  vi.mocked(api.getPages).mockResolvedValue(pages as Returns<typeof api.getPages>)
  vi.mocked(api.getModels).mockResolvedValue(models as Returns<typeof api.getModels>)
  vi.mocked(api.listPrompts).mockResolvedValue(prompts as Returns<typeof api.listPrompts>)
  vi.mocked(api.listIndexes).mockResolvedValue(indexes as Returns<typeof api.listIndexes>)
  vi.mocked(api.listDatasets).mockResolvedValue(datasets as Returns<typeof api.listDatasets>)
  vi.mocked(api.getDataset).mockResolvedValue(dataset as Returns<typeof api.getDataset>)
  vi.mocked(api.listExperiments).mockResolvedValue(experiments as Returns<typeof api.listExperiments>)
  // Only experiment 3 was captured; the others come back without runs (run ids are unique).
  vi.mocked(api.getExperiment).mockImplementation(async (id: number) =>
    (id === experiment.id ? experiment : { ...experiment, id, runs: [] }) as Returns<typeof api.getExperiment>)
  vi.mocked(api.getRun).mockResolvedValue(run as Returns<typeof api.getRun>)
  vi.mocked(api.getRunResults).mockResolvedValue(results as Returns<typeof api.getRunResults>)
  vi.mocked(api.compareRuns).mockResolvedValue(comparison as Returns<typeof api.compareRuns>)
  vi.mocked(api.runResultsCsvUrl).mockReturnValue('http://localhost:8000/api/runs/28/results.csv')
  vi.mocked(api.getWorkflow).mockResolvedValue(workflow as Returns<typeof api.getWorkflow>)
})

let consoleErrors: unknown[][] = []
beforeEach(() => {
  consoleErrors = []
  vi.spyOn(console, 'error').mockImplementation((...args) => { consoleErrors.push(args) })
})
afterEach(() => {
  // React reports key, nesting and update-after-unmount problems through console.error.
  expect(consoleErrors.map((a) => String(a[0]).slice(0, 200))).toEqual([])
})

const routes: [path: string, expectedText: RegExp][] = [
  ['/', /Your progress/],
  ['/', /Recently finished/],
  ['/documents', /rag_paper\.pdf/],
  ['/documents/1', /rag_paper\.pdf/],
  ['/datasets', /rag-paper/],
  ['/datasets/3', /What retriever does RAG use\?/],
  ['/experiments', /reranking-answer-quality/],
  ['/experiments/3', /reranking-answer-quality/],
  ['/runs/28', /Per question/],
  ['/analytics?experiment=3&runs=27,28&metric=answer_correctness', /All metrics against/],
  ['/analytics?experiment=3&runs=27,28&metric=reciprocal_rank', /is better than/],
  ['/documents', /Next: See the result/],
  ['/try', /Follow one question through the whole pipeline/],
  ['/try?run=28&question=31', /Settings copied from run/],
  ['/no-such-page', /Page not found/],
]

describe('every page renders real API data', () => {
  it.each(routes)('%s', async (path, expected) => {
    render(
      <MemoryRouter initialEntries={[path]}>
        <AppRoutes />
      </MemoryRouter>,
    )
    expect((await screen.findAllByText(expected, {}, { timeout: 4000 })).length).toBeGreaterThan(0)
    expect(screen.queryByRole('alert')).toBeNull()
  })
})
