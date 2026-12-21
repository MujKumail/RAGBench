import type { Question, QuestionIn } from '../api/types'

/** Turn a stored question back into the request body the API expects. */
export function toQuestionIn(q: Question, overrides: Partial<QuestionIn> = {}): QuestionIn {
  return {
    question_key: q.question_key,
    question: q.question,
    reference_answer: q.reference_answer,
    answerable: q.answerable,
    category: q.category,
    verified: q.verified,
    notes: q.notes,
    evidence: q.evidence.map((e) => ({ document_id: e.document_id, page_number: e.page_number, quote: e.quote })),
    ...overrides,
  }
}
