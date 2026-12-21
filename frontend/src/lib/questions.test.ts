import { describe, expect, it } from 'vitest'
import type { Question } from '../api/types'
import { toQuestionIn } from './questions'

describe('toQuestionIn', () => {
  const stored = {
    id: 7, dataset_id: 3, question_key: 'q01', question: 'What retriever does RAG use?',
    reference_answer: 'DPR', answerable: true, category: 'single_fact', verified: false, notes: '',
    evidence: [{ id: 1, document_id: 1, page_number: 2, quote: 'dense passage retriever', start_char: 5, end_char: 28 }],
  } as unknown as Question

  it('keeps only the fields the API accepts', () => {
    const body = toQuestionIn(stored)
    expect(body).not.toHaveProperty('id')
    expect(body.evidence).toEqual([{ document_id: 1, page_number: 2, quote: 'dense passage retriever' }])
  })

  it('applies overrides, e.g. marking a question verified', () => {
    expect(toQuestionIn(stored, { verified: true }).verified).toBe(true)
  })
})
