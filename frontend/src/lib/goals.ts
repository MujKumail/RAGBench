/**
 * Ready-made experiments, named by the question they answer. Each varies one setting and
 * keeps everything else fixed, so the comparison can attribute a difference to it.
 */
import type { ModelCatalog, RunConfigIn, SweepFactor } from '../api/types'
import { CHUNKINGS } from './format'

export interface GoalPlan {
  base: RunConfigIn
  factors: SweepFactor[]
  /** Label for a single run (sweeps label their runs themselves). */
  label: string
  /** One line per run, in plain words. */
  runs: string[]
  /** What stays the same. */
  fixed: string
}

export interface Goal {
  id: string
  title: string
  summary: string
  explain: string
  needsLlm: boolean
  available?: (catalog: ModelCatalog) => boolean
  availableHint?: string
  cost: (questions: number) => string
  plan: (catalog: ModelCatalog) => GoalPlan
}

const DEFAULT_CHUNK = { chunk_size: 400, chunk_overlap: 80 }
const TOP_K = 5

function baseConfig(catalog: ModelCatalog, patch: RunConfigIn = {}): RunConfigIn {
  return {
    mode: 'retrieval',
    embedding_model: catalog.embedding_models[0]?.key,
    ...DEFAULT_CHUNK,
    top_k: TOP_K,
    rerank: false,
    ...patch,
  }
}

const describeFixed = (parts: string[]) => `Everything else stays the same: ${parts.join(', ')}.`
const chunkText = (c: { chunk_size: number; chunk_overlap: number }) =>
  `chunks of ${c.chunk_size} characters (${c.chunk_overlap} shared with the next)`
const free = (runs: number) => `${runs} run${runs === 1 ? '' : 's'}, free: no LLM requests`
const paid = (runs: number, questions: number) =>
  `${runs} run${runs === 1 ? '' : 's'}, up to ${runs * questions * 2} LLM requests (saved answers are reused)`

export const GOALS: Goal[] = [
  {
    id: 'rerank',
    title: 'Does reranking help find the right passages?',
    summary: 'Search with and without a second model that reorders the results.',
    explain:
      'Reranking reads each search result together with the question and puts the most useful ones first. These two runs do the same search with reranking off and on; the result tells you whether the passages that hold the answer end up nearer the top.',
    needsLlm: false,
    cost: () => free(2),
    plan: (catalog) => ({
      base: baseConfig(catalog),
      factors: [{ name: 'reranking', levels: [{ rerank: false }, { rerank: true }] }],
      label: '',
      runs: ['Reranking off', `Reranking on (${catalog.default_reranker_model})`],
      fixed: describeFixed([catalog.embedding_models[0]?.key ?? 'the first embedding model', chunkText(DEFAULT_CHUNK), `${TOP_K} chunks per question`]),
    }),
  },
  {
    id: 'chunking',
    title: 'Which chunk size works best?',
    summary: 'Cut the documents into small, medium and large pieces and compare.',
    explain:
      'Small chunks are precise but can cut an answer in half; large chunks keep context but bring in unrelated text. These runs search the same questions with four chunk sizes.',
    needsLlm: false,
    cost: () => free(CHUNKINGS.length),
    plan: (catalog) => ({
      base: baseConfig(catalog),
      factors: [{ name: 'chunking', levels: CHUNKINGS }],
      label: '',
      runs: CHUNKINGS.map((c) => `Chunks of ${c.chunk_size} characters (${c.chunk_overlap} shared)`),
      fixed: describeFixed([catalog.embedding_models[0]?.key ?? 'the first embedding model', `${TOP_K} chunks per question`, 'no reranking']),
    }),
  },
  {
    id: 'embedding',
    title: 'Which embedding model works best?',
    summary: 'Compare the models that turn text into numbers for the search.',
    explain:
      'The embedding model decides which chunks count as “close” to a question. These runs search the same questions with each installed model.',
    needsLlm: false,
    available: (catalog) => catalog.embedding_models.length >= 2,
    availableHint: 'Only one embedding model is installed.',
    cost: () => 'One run per installed model, free: no LLM requests',
    plan: (catalog) => ({
      base: baseConfig(catalog),
      factors: [{ name: 'embedding', levels: catalog.embedding_models.map((m) => ({ embedding_model: m.key })) }],
      label: '',
      runs: catalog.embedding_models.map((m) => `${m.key} (${m.dimension} numbers per chunk)`),
      fixed: describeFixed([chunkText(DEFAULT_CHUNK), `${TOP_K} chunks per question`, 'no reranking']),
    }),
  },
  {
    id: 'answers',
    title: 'How good are the answers?',
    summary: 'Have the model answer every question, and a judge model score each answer.',
    explain:
      'For each question: search with reranking, let the answer model write an answer from the 5 best chunks, then let a larger judge model score it: does it stick to the sources, is it correct, and does it decline questions the documents cannot answer.',
    needsLlm: true,
    cost: (q) => paid(1, q),
    plan: (catalog) => ({
      base: baseConfig(catalog, { mode: 'full', rerank: true, use_cache: true }),
      factors: [],
      label: 'answers',
      runs: ['Search with reranking, then answer and grade every question'],
      fixed: describeFixed([catalog.embedding_models[0]?.key ?? 'the first embedding model', chunkText(DEFAULT_CHUNK), `${TOP_K} chunks per question`, 'the server’s answer and judge models']),
    }),
  },
  {
    id: 'rerank_answers',
    title: 'Does reranking give better answers?',
    summary: 'Answer and grade every question twice: reranking off and on.',
    explain:
      'Better passages near the top should lead to better answers, but not always. These two runs answer and grade the same questions with reranking off and on, so you can see whether the answers themselves improve.',
    needsLlm: true,
    cost: (q) => paid(2, q),
    plan: (catalog) => ({
      base: baseConfig(catalog, { mode: 'full', use_cache: true }),
      factors: [{ name: 'reranking', levels: [{ rerank: false }, { rerank: true }] }],
      label: '',
      runs: ['Reranking off, then answer and grade', `Reranking on (${catalog.default_reranker_model}), then answer and grade`],
      fixed: describeFixed([catalog.embedding_models[0]?.key ?? 'the first embedding model', chunkText(DEFAULT_CHUNK), `${TOP_K} chunks per question`]),
    }),
  },
]
