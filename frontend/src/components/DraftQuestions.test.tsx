import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, it, vi } from 'vitest'
import * as api from '../api/endpoints'
import type { DocumentInfo, Question } from '../api/types'
import { DraftQuestions } from './DraftQuestions'

vi.mock('../api/endpoints')

const docs = [{ id: 1, filename: 'rag_paper.pdf', page_count: 19 }] as DocumentInfo[]

it('drafts from the chosen page and says the questions still need checking', async () => {
  vi.mocked(api.draftQuestions).mockResolvedValue({
    added: [{ question_key: 'ai_p5_1' }, { question_key: 'ai_p5_2' }] as Question[],
    rejected: [{ question: 'What does Table 9 show?', reason: 'Its evidence quote failed the check: Quote not found on this page' }],
    model: 'openai/gpt-oss-20b', cached: false, page_truncated: false,
  })
  const onDone = vi.fn()
  const user = userEvent.setup()
  render(<DraftQuestions datasetId={4} documents={docs} onDone={onDone} onClose={vi.fn()} />)

  await user.selectOptions(screen.getByLabelText('Page'), '5')
  await user.selectOptions(screen.getByLabelText('How many'), '2')
  await user.click(screen.getByRole('button', { name: 'Draft questions' }))

  expect(api.draftQuestions).toHaveBeenCalledWith(4, { document_id: 1, page_number: 5, count: 2 })
  expect(await screen.findByText(/Added 2 unverified questions \(ai_p5_1, ai_p5_2\)\. Check each one against the PDF/)).toBeInTheDocument()
  expect(screen.getByText('What does Table 9 show?')).toBeInTheDocument()
  expect(onDone).toHaveBeenCalled()
})
