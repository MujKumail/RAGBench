import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import type { DocumentInfo } from '../api/types'
import { QuestionForm } from './QuestionForm'

const docs = [{ id: 1, filename: 'rag_paper.pdf' }] as DocumentInfo[]

function setup() {
  const onSubmit = vi.fn()
  render(<QuestionForm documents={docs} onSubmit={onSubmit} pending={false} error={null} submitLabel="Add question" />)
  return onSubmit
}

describe('QuestionForm', () => {
  it('submits trimmed fields and only non-empty evidence quotes', async () => {
    const onSubmit = setup()
    const user = userEvent.setup()
    await user.type(screen.getByLabelText(/^Key/), 'q13')
    await user.type(screen.getByLabelText(/^Question/), '  What index does RAG use?  ')
    await user.click(screen.getByRole('button', { name: 'Add evidence passage' }))
    await user.click(screen.getByRole('button', { name: 'Add evidence passage' }))
    const [quote] = screen.getAllByLabelText(/^Quote/)
    await user.type(quote, 'a FAISS index')
    await user.click(screen.getByRole('button', { name: 'Add question' }))

    expect(onSubmit).toHaveBeenCalledTimes(1)
    const body = onSubmit.mock.calls[0][0]
    expect(body.question).toBe('What index does RAG use?')
    expect(body.verified).toBe(false)
    expect(body.evidence).toEqual([{ document_id: 1, page_number: 1, quote: 'a FAISS index' }])
  })

  it('drops evidence for unanswerable questions', async () => {
    const onSubmit = setup()
    const user = userEvent.setup()
    await user.type(screen.getByLabelText(/^Key/), 'u9')
    await user.type(screen.getByLabelText(/^Question/), 'What did it cost?')
    await user.click(screen.getByRole('button', { name: 'Add evidence passage' }))
    await user.type(screen.getByLabelText(/^Quote/), 'irrelevant')
    await user.click(screen.getByLabelText(/Answerable from the documents/))
    await user.click(screen.getByRole('button', { name: 'Add question' }))
    expect(onSubmit.mock.calls[0][0]).toMatchObject({ answerable: false, evidence: [] })
  })

  it('shows the server error message', () => {
    render(<QuestionForm documents={docs} onSubmit={vi.fn()} pending={false} error="Quote not found on page 3" submitLabel="Save" />)
    expect(screen.getByText('Quote not found on page 3')).toBeInTheDocument()
  })
})
