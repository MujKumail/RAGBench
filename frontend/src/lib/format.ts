/** Display helpers shared by every page. */
import type { RunConfig, RunConfigIn } from '../api/types'

export const METRIC_LABELS: Record<string, string> = {
  precision_at_k: 'Precision@K',
  recall_at_k: 'Recall@K',
  evidence_recall_at_k: 'Evidence recall@K',
  reciprocal_rank: 'MRR',
  faithfulness: 'Faithfulness',
  answer_relevance: 'Answer relevance',
  context_relevance: 'Context relevance',
  answer_correctness: 'Answer correctness',
  abstention_accuracy: 'Abstention accuracy',
}

export const METRIC_HELP: Record<string, string> = {
  precision_at_k: 'Share of the top K chunks that contain labelled evidence.',
  recall_at_k: 'Share of all relevant chunks that appear in the top K.',
  evidence_recall_at_k:
    'Share of evidence passages found in the top K. Fair across chunk sizes; the one to compare chunking with.',
  reciprocal_rank: 'Mean of 1 / rank of the first relevant chunk (0 if none in the top K).',
  faithfulness: 'Share of the answer’s claims the judge found supported by the retrieved sources.',
  answer_relevance: 'Judge rating of how directly the answer addresses the question (1–5, scaled to 0–1).',
  context_relevance: 'Share of the sources given to the model that the judge found useful.',
  answer_correctness: 'Judge rating against the reference answer (1–5, scaled to 0–1).',
  abstention_accuracy: 'Answered when the paper has the answer, declined when it does not.',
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
