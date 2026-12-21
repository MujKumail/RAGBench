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

const escapeRegExp = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

/**
 * Where a quote occurs in a page, matched like the server does: any run of whitespace in
 * the quote matches any run of whitespace in the page. Returns [start, end) spans.
 */
export function findQuote(pageText: string, quote: string): [number, number][] {
  const words = quote.split(/\s+/).filter(Boolean)
  if (!words.length) return []
  const pattern = new RegExp(words.map(escapeRegExp).join('\\s+'), 'g')
  return [...pageText.matchAll(pattern)].map((m) => [m.index!, m.index! + m[0].length])
}

/** Words of `term` found on each page (case-insensitive), for "which page says X?". */
export function pagesContaining(pages: { page_number: number; text: string }[], term: string): number[] {
  const needle = term.trim().toLowerCase().split(/\s+/).join(' ')
  if (needle.length < 3) return []
  return pages.filter((p) => p.text.toLowerCase().split(/\s+/).join(' ').includes(needle)).map((p) => p.page_number)
}

/** Questions an LLM drafted carry a note from the server that starts like this. */
export const isAiDraft = (notes: string) => notes.startsWith('Drafted by ')
