import { fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import * as api from '../api/endpoints'
import type { DocumentInfo, PageText } from '../api/types'
import { QuestionForm } from './QuestionForm'

vi.mock('../api/endpoints')

const docs = [{ id: 1, filename: 'rag_paper.pdf' }] as DocumentInfo[]
const PAGES: PageText[] = [
  { page_number: 1, char_count: 0, is_empty: false, text: 'RAG combines a retriever with a generator. The retriever is DPR.\nIt uses a FAISS index. It uses a FAISS index.' },
  { page_number: 2, char_count: 0, is_empty: false, text: 'The generator is BART-large, a seq2seq model.' },
]

/** Select `text` inside the page reader with the mouse, as a user would. */
function selectInPage(text: string) {
  const box = screen.getByLabelText(/^Text of page/)
  const node = box.firstChild!
  const start = node.textContent!.indexOf(text)
  const range = document.createRange()
  range.setStart(node, start)
  range.setEnd(node, start + text.length)
  const selection = window.getSelection()!
  selection.removeAllRanges()
  selection.addRange(range)
  fireEvent.mouseUp(box)
}

beforeEach(() => {
  vi.mocked(api.getPages).mockResolvedValue(PAGES)
})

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
    await user.click(screen.getByRole('button', { name: 'Type a passage instead' }))
    await user.click(screen.getByRole('button', { name: 'Type a passage instead' }))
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
    await user.click(screen.getByRole('button', { name: 'Type a passage instead' }))
    await user.type(screen.getByLabelText(/^Quote/), 'irrelevant')
    await user.click(screen.getByLabelText(/Answerable from the documents/))
    await user.click(screen.getByRole('button', { name: 'Add question' }))
    expect(onSubmit.mock.calls[0][0]).toMatchObject({ answerable: false, evidence: [] })
  })

  it('adds a passage selected in the page text, after checking it is unique', async () => {
    const onSubmit = setup()
    const user = userEvent.setup()
    await user.type(screen.getByLabelText(/^Key/), 'q14')
    await user.type(screen.getByLabelText(/^Question/), 'Which retriever does RAG use?')
    await screen.findByLabelText('Text of page 1')

    selectInPage('It uses a FAISS index.')  // appears twice on the page
    expect(await screen.findByText(/Appears 2 times on this page/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Add as evidence' })).not.toBeInTheDocument()

    selectInPage('The retriever is DPR.')
    expect(await screen.findByText('Found once on this page')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Add as evidence' }))
    // The chosen passage is now highlighted in the page and listed as an evidence row.
    expect(screen.getByText('The retriever is DPR.', { selector: 'mark' })).toBeInTheDocument()
    expect(screen.getByLabelText(/^Quote/)).toHaveValue('The retriever is DPR.')

    await user.click(screen.getByRole('button', { name: 'Add question' }))
    expect(onSubmit.mock.calls[0][0].evidence).toEqual([{ document_id: 1, page_number: 1, quote: 'The retriever is DPR.' }])
  })

  it('finds which page mentions a phrase', async () => {
    setup()
    const user = userEvent.setup()
    await screen.findByLabelText('Text of page 1')
    await user.type(screen.getByLabelText(/Find the page that mentions/), 'bart-large')
    await user.click(screen.getByRole('button', { name: '2' }))
    expect(screen.getByLabelText('Text of page 2')).toHaveTextContent('The generator is BART-large')
    expect(screen.getByText('Page 2 of 2')).toBeInTheDocument()
  })

  it('shows the server error message', () => {
    render(<QuestionForm documents={docs} onSubmit={vi.fn()} pending={false} error="Quote not found on page 3" submitLabel="Save" />)
    expect(screen.getByText('Quote not found on page 3')).toBeInTheDocument()
  })
})
