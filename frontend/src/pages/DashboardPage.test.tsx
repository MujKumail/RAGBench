import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import * as api from '../api/endpoints'
import * as health from '../api/health'
import type { WorkflowStatus } from '../api/types'
import { DashboardPage } from './DashboardPage'

vi.mock('../api/endpoints')
vi.mock('../api/health')

const NEW_INSTALL: WorkflowStatus = {
  documents: 0, pages: 0, datasets: 0, questions: 0, verified_questions: 0, experiments: 0,
  runs: 0, active_runs: 0, completed_runs: 0, latest_experiment_id: null,
  compare_experiment_id: null, compare_run_ids: [], llm_configured: false, sample_loaded: false,
}

function renderPage() {
  return render(<MemoryRouter><DashboardPage /></MemoryRouter>)
}

describe('Home page', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    vi.mocked(health.getHealth).mockResolvedValue({ status: 'ok', app: 'RAGBench', environment: 'test', database: 'ok' })
    vi.mocked(api.listExperiments).mockResolvedValue([])
    vi.mocked(api.getWorkflow).mockResolvedValue(NEW_INSTALL)
  })

  it('guides a new user to the first step and offers the sample project', async () => {
    renderPage()
    expect(await screen.findByRole('heading', { name: /New here\? Start with the sample project/ })).toBeInTheDocument()
    const current = screen.getByText('Next step').closest('[aria-current="step"]') as HTMLElement
    expect(within(current).getByRole('heading', { name: /Add a document/ })).toBeInTheDocument()
    expect(within(current).getByRole('link', { name: 'Upload a PDF' })).toHaveAttribute('href', '/documents')
    expect(screen.getByText(/No LLM key/)).toBeInTheDocument()
  })

  it('loads the sample project and says what to do next', async () => {
    vi.mocked(api.loadSample).mockResolvedValue({
      title: 'RAG paper', document_id: 1, dataset_id: 3, document_created: true, dataset_created: true,
    })
    renderPage()
    await userEvent.click(await screen.findByRole('button', { name: 'Load the sample project' }))

    expect(api.loadSample).toHaveBeenCalledTimes(1)
    expect(await screen.findByText(/The sample project is ready/)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'See the questions' })).toHaveAttribute('href', '/datasets/3')
  })

  it('shows why the sample could not be loaded', async () => {
    vi.mocked(api.loadSample).mockRejectedValue(new Error('Could not download the sample paper from arXiv.'))
    renderPage()
    await userEvent.click(await screen.findByRole('button', { name: 'Load the sample project' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Could not download the sample paper from arXiv.')
  })

  it('hides the sample offer once it is loaded and links the last step to the comparison', async () => {
    vi.mocked(api.getWorkflow).mockResolvedValue({
      ...NEW_INSTALL, documents: 1, pages: 19, datasets: 1, questions: 15, verified_questions: 15,
      experiments: 1, latest_experiment_id: 3, runs: 2, completed_runs: 2,
      compare_experiment_id: 3, compare_run_ids: [27, 28], llm_configured: true, sample_loaded: true,
    })
    renderPage()
    expect(await screen.findByRole('link', { name: 'See the result' })).toHaveAttribute(
      'href', '/analytics?experiment=3&runs=27,28',
    )
    expect(screen.queryByRole('button', { name: 'Load the sample project' })).toBeNull()
    expect(screen.getByText('15 of 15 questions checked')).toBeInTheDocument()
    expect(screen.getByText('LLM key set')).toBeInTheDocument()
  })
})
