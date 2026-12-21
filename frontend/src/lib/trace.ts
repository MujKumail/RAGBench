/** Pure helpers for the step-by-step view: citations in an answer, and rank movement. */
import type { TraceChunk } from '../api/types'

export type AnswerPart = { text: string } | { raw: string; numbers: number[] }

const escape = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

/**
 * Split an answer into text and citation groups such as "[S1]" or "[S1, S3]", the way the
 * backend reads them (full-width brackets 【S1】 count too). sourceLabel is e.g. "S{n}".
 */
export function splitCitations(answer: string, sourceLabel: string): AnswerPart[] {
  const [prefix, suffix = ''] = sourceLabel.split('{n}')
  const one = `${escape(prefix)}\\d+${escape(suffix)}`
  const pattern = new RegExp(`[\\[【]\\s*(${one}(?:\\s*,\\s*${one})*)\\s*[\\]】]`, 'g')
  const parts: AnswerPart[] = []
  let last = 0
  for (const match of answer.matchAll(pattern)) {
    const start = match.index ?? 0
    if (start > last) parts.push({ text: answer.slice(last, start) })
    const numbers = match[1].split(',').map((item) => Number(item.trim().slice(prefix.length).replace(suffix, '')))
    parts.push({ raw: match[0], numbers })
    last = start + match[0].length
  }
  if (last < answer.length) parts.push({ text: answer.slice(last) })
  return parts
}

export type Movement = { kind: 'up' | 'down' | 'same'; by: number }

/** How far reranking moved a chunk that was kept, compared with its search position. */
export function movement(chunk: TraceChunk): Movement | null {
  if (chunk.final_rank === null) return null
  const by = chunk.search_rank - chunk.final_rank
  return { kind: by > 0 ? 'up' : by < 0 ? 'down' : 'same', by: Math.abs(by) }
}

/** The chunks given to the model, in their final order. */
export function finalChunks(candidates: TraceChunk[]): TraceChunk[] {
  return candidates.filter((c) => c.final_rank !== null).sort((a, b) => a.final_rank! - b.final_rank!)
}

/** Chunks the search alone would have kept (its top K) that reranking left out. */
export function droppedByRerank(candidates: TraceChunk[], topK: number): TraceChunk[] {
  return candidates.filter((c) => c.final_rank === null && c.search_rank <= topK)
}

export const ordinal = (n: number) => {
  const s = ['th', 'st', 'nd', 'rd']
  const v = n % 100
  return `${n}${s[(v - 20) % 10] ?? s[v] ?? s[0]}`
}
