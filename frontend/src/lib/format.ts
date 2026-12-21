/** Display helpers shared by every page. */
import type { RunConfig, RunConfigIn } from '../api/types'

/**
 * Metric names in plain words. The technical name (as used in papers and the API) is kept
 * alongside, so experts can still find what they know: see MetricName in components.
 */
export const METRIC_LABELS: Record<string, string> = {
  evidence_recall_at_k: 'Found the evidence',
  reciprocal_rank: 'Right passage near the top',
  recall_at_k: 'Relevant chunks found',
  precision_at_k: 'Results that are relevant',
  faithfulness: 'Sticks to the sources',
  answer_correctness: 'Correct answer',
  answer_relevance: 'Answers the question',
  context_relevance: 'Useful sources',
  abstention_accuracy: 'Knows when to say “I don’t know”',
}

export const METRIC_TECHNICAL: Record<string, string> = {
  precision_at_k: 'Precision@K',
  recall_at_k: 'Recall@K',
  evidence_recall_at_k: 'Evidence recall@K',
  reciprocal_rank: 'MRR (mean reciprocal rank)',
  faithfulness: 'Faithfulness',
  answer_relevance: 'Answer relevance',
  context_relevance: 'Context relevance',
  answer_correctness: 'Answer correctness',
  abstention_accuracy: 'Abstention accuracy',
}

export const METRIC_HELP: Record<string, string> = {
  evidence_recall_at_k:
    'How many of the passages that answer the question were among the retrieved chunks. The fairest measure for comparing chunk sizes.',
  reciprocal_rank:
    'How high the first chunk with the answer appears: 1 if it is first, 0.5 if second, 0 if it was not retrieved.',
  recall_at_k: 'How many of the relevant chunks were retrieved. Depends on chunk size, so compare chunk sizes with “Found the evidence” instead.',
  precision_at_k: 'How many of the retrieved chunks actually contain answer evidence.',
  faithfulness: 'How many of the answer’s statements the judge model found backed by the retrieved sources. Low means made-up content.',
  answer_correctness: 'How well the answer matches the reference answer, as rated by the judge model (1 to 5, shown as 0 to 1).',
  answer_relevance: 'How directly the answer addresses the question, as rated by the judge model (1 to 5, shown as 0 to 1).',
  context_relevance: 'How many of the sources given to the model the judge found useful for the question.',
  abstention_accuracy: 'Answered when the document has the answer, and declined when it does not.',
}

export const RETRIEVAL_METRICS = ['evidence_recall_at_k', 'reciprocal_rank', 'recall_at_k', 'precision_at_k']
export const ANSWER_METRICS = [
  'faithfulness',
  'answer_correctness',
  'answer_relevance',
  'context_relevance',
  'abstention_accuracy',
]

export const metricLabel = (metric: string) => METRIC_LABELS[metric] ?? metric
export const metricTechnical = (metric: string) => METRIC_TECHNICAL[metric] ?? metric

/** Run settings in plain words, for “what differs between these runs”. */
export const SETTING_LABELS: Record<string, string> = {
  mode: 'what is evaluated',
  embedding_model: 'embedding model',
  chunk_size: 'chunk size',
  chunk_overlap: 'chunk overlap',
  top_k: 'chunks retrieved',
  rerank: 'reranking',
  reranker_model: 'reranker model',
  candidate_k: 'candidates before reranking',
  llm_model: 'answer model',
  prompt_version: 'prompt version',
  temperature: 'temperature',
  judge_model: 'judge model',
  judge_prompt_version: 'judge prompt version',
  document_ids: 'documents',
}

/** The chunk size / overlap pairs offered in forms (characters). */
export const CHUNKINGS = [
  { chunk_size: 200, chunk_overlap: 40 },
  { chunk_size: 400, chunk_overlap: 80 },
  { chunk_size: 600, chunk_overlap: 120 },
  { chunk_size: 800, chunk_overlap: 160 },
]

export const settingLabel = (key: string) => SETTING_LABELS[key] ?? key.replaceAll('_', ' ')

export function score(value: number | null | undefined, digits = 3): string {
  return value === null || value === undefined ? '–' : value.toFixed(digits)
}

export function signed(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined) return '–'
  return `${value > 0 ? '+' : value < 0 ? '−' : '±'}${Math.abs(value).toFixed(digits)}`
}

export function bytes(n: number): string {
  if (n < 1024) return `${n} B`
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(0)} KB`
  return `${(n / 1024 ** 2).toFixed(1)} MB`
}

export function ms(value: number | null | undefined): string {
  if (value === null || value === undefined) return '–'
  return value >= 1000 ? `${(value / 1000).toFixed(1)} s` : `${Math.round(value)} ms`
}

export function dateTime(iso: string | null | undefined): string {
  if (!iso) return '–'
  return new Date(iso).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

export function shortModel(name: string | null | undefined): string {
  if (!name) return '–'
  return name.replace(/^openai\//, '')
}

/** A compact, readable description of what a configuration does. */
export function describeConfig(config: RunConfig | RunConfigIn): string {
  const parts = [
    shortModel(config.embedding_model),
    `chunks ${config.chunk_size}/${config.chunk_overlap}`,
    `top ${config.top_k}`,
    config.rerank ? `rerank ${config.reranker_model ?? ''}`.trim() : 'no rerank',
  ]
  if (config.mode === 'full') parts.push(`LLM ${shortModel(config.llm_model)}`)
  return parts.join(', ')
}
