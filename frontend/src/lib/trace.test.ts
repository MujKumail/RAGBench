import { describe, expect, it } from 'vitest'
import type { TraceChunk } from '../api/types'
import { droppedByRerank, finalChunks, movement, ordinal, splitCitations } from './trace'

const chunk = (id: string, search_rank: number, final_rank: number | null): TraceChunk => ({
  chunk_id: id, document_id: 1, filename: 'a.pdf', page_number: 1, content: '', similarity: 0.5,
  search_rank, rerank_score: 0, final_rank, relevant: null,
})

describe('splitCitations', () => {
  it('finds single and grouped citations, in either bracket style', () => {
    expect(splitCitations('RAG uses DPR [S1]. It is fine-tuned [S2, S3]【S4】', 'S{n}')).toEqual([
      { text: 'RAG uses DPR ' },
      { raw: '[S1]', numbers: [1] },
      { text: '. It is fine-tuned ' },
      { raw: '[S2, S3]', numbers: [2, 3] },
      { raw: '【S4】', numbers: [4] },
    ])
  })

  it('works with plain numbered labels and leaves other brackets alone', () => {
    expect(splitCitations('See [2] and [note]', '{n}')).toEqual([
      { text: 'See ' },
      { raw: '[2]', numbers: [2] },
      { text: ' and [note]' },
    ])
  })

  it('returns the whole text when nothing is cited', () => {
    expect(splitCitations('No citations here.', 'S{n}')).toEqual([{ text: 'No citations here.' }])
  })
})

describe('rank movement', () => {
  const candidates = [chunk('a', 1, 2), chunk('b', 2, null), chunk('c', 3, 1), chunk('d', 4, null)]

  it('says how far reranking moved each kept chunk', () => {
    expect(movement(candidates[0])).toEqual({ kind: 'down', by: 1 })
    expect(movement(candidates[2])).toEqual({ kind: 'up', by: 2 })
    expect(movement(chunk('e', 1, 1))).toEqual({ kind: 'same', by: 0 })
    expect(movement(candidates[1])).toBeNull()
  })

  it('lists the final order and what reranking left out of the search top K', () => {
    expect(finalChunks(candidates).map((c) => c.chunk_id)).toEqual(['c', 'a'])
    expect(droppedByRerank(candidates, 2).map((c) => c.chunk_id)).toEqual(['b'])
  })
})

it('writes ordinals', () => {
  expect([1, 2, 3, 4, 11, 12, 13, 21, 22, 101].map(ordinal)).toEqual(
    ['1st', '2nd', '3rd', '4th', '11th', '12th', '13th', '21st', '22nd', '101st'])
})
