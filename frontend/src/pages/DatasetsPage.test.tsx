import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import * as api from '../api/endpoints'
import { DatasetsPage } from './DatasetsPage'

vi.mock('../api/endpoints')

function renderPage() {
  return render(<MemoryRouter><DatasetsPage /></MemoryRouter>)
}

describe('DatasetsPage', () => {
  beforeEach(() => vi.resetAllMocks())

  it('lists dataset versions with their verification state', async () => {
    vi.mocked(api.listDatasets).mockResolvedValue([
      { id: 3, name: 'rag-paper', version: 2, description: '', question_count: 15, verified_count: 15, locked: true, created_at: '2026-12-18T18:00:00Z' },
    ] as Awaited<ReturnType<typeof api.listDatasets>>)
    renderPage()
    expect(await screen.findByRole('link', { name: /rag-paper/ })).toHaveAttribute('href', '/datasets/3')
    expect(screen.getByText(/15\s*\/\s*15|15 of 15/)).toBeInTheDocument()
  })

  it('shows the API error with a retry that reloads', async () => {
    vi.mocked(api.listDatasets)
      .mockRejectedValueOnce(new Error('Cannot reach the backend. Is the API server running?'))
      .mockResolvedValueOnce([])
    renderPage()
    expect(await screen.findByText(/Cannot reach the backend/)).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByText('No datasets yet')).toBeInTheDocument()
  })

  it('rejects an import file that is not JSON without calling the API', async () => {
    vi.mocked(api.listDatasets).mockResolvedValue([])
    renderPage()
    const input = await screen.findByLabelText('Dataset file')
    await userEvent.upload(input, new File(['not json {'], 'ds.json', { type: 'application/json' }))
    expect(await screen.findByText('That file is not valid JSON.')).toBeInTheDocument()
    expect(api.importDataset).not.toHaveBeenCalled()
  })
})
