import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import * as api from '../api/endpoints'
import type { ModelCatalog, Run } from '../api/types'
import models from '../test/fixtures/models.json'
import { RunBuilder } from './RunBuilder'

vi.mock('../api/endpoints')

function setup(llmConfigured = true) {
  const onStarted = vi.fn()
  render(<RunBuilder experimentId={7} questionCount={15} llmConfigured={llmConfigured} onStarted={onStarted} />)
  return onStarted
}

describe('RunBuilder goals', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    vi.mocked(api.getModels).mockResolvedValue(models as ModelCatalog)
    vi.mocked(api.listPrompts).mockResolvedValue([])
    vi.mocked(api.createSweep).mockResolvedValue([] as Run[])
    vi.mocked(api.createRun).mockResolvedValue({} as Run)
  })

  it('starts the reranking comparison as a two-run sweep with everything else fixed', async () => {
    const onStarted = setup()
    const user = userEvent.setup()
    expect(screen.getByRole('radio', { name: /Does reranking help find the right passages\?/ })).toBeChecked()
    expect(await screen.findByText(/Reranking on \(ms-marco-MiniLM-L6-v2\)/)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Start 2 runs' }))

    expect(api.createSweep).toHaveBeenCalledWith(
      7,
      { mode: 'retrieval', embedding_model: 'all-MiniLM-L6-v2', chunk_size: 400, chunk_overlap: 80, top_k: 5, rerank: false, verified_only: false },
      [{ name: 'reranking', levels: [{ rerank: false }, { rerank: true }] }],
    )
    expect(onStarted).toHaveBeenCalled()
  })

  it('starts a single full run for “How good are the answers?”', async () => {
    setup()
    const user = userEvent.setup()
    await user.click(screen.getByRole('radio', { name: /How good are the answers\?/ }))
    expect(screen.getByText(/1 run, up to 30 LLM requests/)).toBeInTheDocument()
    await user.click(screen.getByLabelText(/Verified questions only/))
    await user.click(await screen.findByRole('button', { name: 'Start the run' }))
    expect(api.createRun).toHaveBeenCalledWith(7, 'answers', expect.objectContaining({ mode: 'full', rerank: true, verified_only: true }))
  })

  it('needs an LLM key for answer goals, and still offers the full form', async () => {
    setup(false)
    const user = userEvent.setup()
    expect(screen.getByRole('radio', { name: /How good are the answers\?/ })).toBeDisabled()
    expect(screen.getAllByText(/Needs an LLM key on the server/)).toHaveLength(2)
    await user.click(screen.getByRole('radio', { name: /Choose every setting myself/ }))
    expect(await screen.findByText('Vary one setting (controlled experiment)')).toBeInTheDocument()
  })
})
