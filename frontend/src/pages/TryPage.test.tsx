import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import * as api from '../api/endpoints'
import type { Trace, WorkflowStatus } from '../api/types'
import dataset from '../test/fixtures/dataset.json'
import datasets from '../test/fixtures/datasets.json'
import models from '../test/fixtures/models.json'
import run from '../test/fixtures/run.json'
import traceFixture from '../test/fixtures/trace.json'
import workflow from '../test/fixtures/workflow.json'
import { TryPage } from './TryPage'

vi.mock('../api/endpoints')

type Returns<F extends (...args: never[]) => unknown> = Awaited<ReturnType<F>>
const trace = traceFixture as Trace

function renderPage(url = '/try') {
  return render(<MemoryRouter initialEntries={[url]}><TryPage /></MemoryRouter>)
}

function setWorkflow(patch: Partial<WorkflowStatus> = {}) {
  vi.mocked(api.getWorkflow).mockResolvedValue({ ...(workflow as WorkflowStatus), ...patch })
}

describe('Try a question', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    setWorkflow()
    vi.mocked(api.getModels).mockResolvedValue(models as Returns<typeof api.getModels>)
    vi.mocked(api.listDatasets).mockResolvedValue(datasets as Returns<typeof api.listDatasets>)
    vi.mocked(api.getDataset).mockResolvedValue(dataset as Returns<typeof api.getDataset>)
    vi.mocked(api.getRun).mockResolvedValue(run as Returns<typeof api.getRun>)
    vi.mocked(api.traceQuestion).mockResolvedValue(trace)
  })

  it('runs a typed question and shows every stage', async () => {
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole('option', { name: 'bge-small-en-v1.5' })
    // Before anything runs, the strip says what each stage will do.
    expect(screen.getByText('Find the chunks closest in meaning')).toBeInTheDocument()

    await user.type(screen.getByRole('textbox', { name: 'Question' }), 'What retriever does RAG use?')
    expect(screen.getByText(/Sends up to 1 LLM request; saved answers are reused for free/)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Run this question' }))

    expect(api.traceQuestion).toHaveBeenCalledWith(expect.objectContaining({
      question: 'What retriever does RAG use?', question_id: null, chunk_size: 400, chunk_overlap: 80,
      top_k: 5, rerank: true, generate: true, grade: false, use_cache: true,
    }))
    const strip = await screen.findByRole('navigation', { name: 'Pipeline stages' })
    expect(within(strip).getByText('265 chunks')).toBeInTheDocument()
    expect(within(strip).getByText('Cites S1, S4')).toBeInTheDocument()
    for (const title of ['Split', 'Search', 'Rerank', 'Prompt', 'Answer', 'Grade']) {
      expect(screen.getByRole('heading', { level: 2, name: title })).toBeInTheDocument()
    }
    // The answer key, and the evidence chunk reranking pushed out of the top 5.
    expect(screen.getByRole('heading', { name: 'Answer key for q01' })).toBeInTheDocument()
    expect(screen.getByText(/the search ranked in its top 5 but reranking left out/)).toBeInTheDocument()
    expect(screen.getByText('including answer evidence')).toBeInTheDocument()
    expect(screen.getAllByText('↑ from 3rd').length).toBeGreaterThan(0)
    expect(screen.getByText(/LLM requests sent: 0/)).toBeInTheDocument()
  })

  it('shows the source behind a citation', async () => {
    const user = userEvent.setup()
    renderPage()
    await user.type(screen.getByRole('textbox', { name: 'Question' }), 'What retriever does RAG use?')
    await user.click(screen.getByRole('button', { name: 'Run this question' }))

    const answer = await screen.findByRole('region', { name: 'Answer' })
    await user.click(within(answer).getByRole('button', { name: 'S4' }))
    const s4 = trace.prompt!.sources.find((s) => s.number === 4)!
    const chunk = trace.search.candidates.find((c) => c.chunk_id === s4.chunk_id)!
    expect(within(answer).getByText(chunk.content.slice(0, 40), { exact: false })).toBeInTheDocument()
    expect(within(answer).getByRole('button', { name: 'S4' })).toHaveAttribute('aria-pressed', 'true')
  })

  it('picks a dataset question, which sends its id', async () => {
    const user = userEvent.setup()
    renderPage()
    await user.selectOptions(await screen.findByRole('combobox', { name: /Or pick one from a dataset/ }), '3')
    const picker = screen.getByRole('combobox', { name: 'Dataset question' })
    await screen.findByRole('option', { name: /q01: What retriever does RAG use\?/ })
    await user.selectOptions(picker, '31')
    expect(screen.getByRole('textbox', { name: 'Question' })).toHaveValue('What retriever does RAG use?')
    // Only the newest version of each dataset is offered.
    expect(screen.queryByRole('option', { name: 'rag-paper (version 1)' })).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Run this question' }))
    expect(api.traceQuestion).toHaveBeenCalledWith(expect.objectContaining({ question_id: 31 }))
  })

  it('keeps answer options off when no LLM key is set', async () => {
    setWorkflow({ llm_configured: false })
    const user = userEvent.setup()
    renderPage()
    expect(await screen.findByText(/No LLM key is set on the server/)).toBeInTheDocument()
    expect(screen.getByRole('checkbox', { name: /Write an answer/ })).toBeDisabled()
    expect(screen.getByText(/No LLM requests/)).toBeInTheDocument()

    await user.type(screen.getByRole('textbox', { name: 'Question' }), 'Anything')
    await user.click(screen.getByRole('button', { name: 'Run this question' }))
    expect(api.traceQuestion).toHaveBeenCalledWith(expect.objectContaining({ generate: false, grade: false }))
  })

  it('copies a run’s settings and question from the link on its results', async () => {
    const user = userEvent.setup()
    renderPage('/try?run=28&question=31')
    expect(await screen.findByText(/Settings copied from run/)).toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: 'Question' })).toHaveValue('What retriever does RAG use?')
    expect(screen.getByRole('checkbox', { name: /Grade the answer/ })).toBeChecked()

    await user.click(screen.getByRole('button', { name: 'Run this question' }))
    expect(api.traceQuestion).toHaveBeenCalledWith(expect.objectContaining({
      question_id: 31, embedding_model: 'bge-small-en-v1.5', candidate_k: 20, document_ids: [1],
      reranker_model: 'ms-marco-MiniLM-L6-v2', llm_model: 'openai/gpt-oss-20b', reasoning_effort: 'low',
      judge_model: 'openai/gpt-oss-120b', generate: true, grade: true,
    }))
  })

  it('points to the upload page when there are no documents', async () => {
    setWorkflow({ documents: 0 })
    renderPage()
    expect(await screen.findByRole('link', { name: 'Upload a PDF' })).toHaveAttribute('href', '/documents')
    expect(screen.getByRole('button', { name: 'Run this question' })).toBeDisabled()
  })
})
