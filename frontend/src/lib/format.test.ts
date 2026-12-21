import { describe, expect, it } from 'vitest'
import type { RunConfig } from '../api/types'
import {
  METRIC_HELP,
  METRIC_LABELS,
  METRIC_TECHNICAL,
  bytes,
  describeConfig,
  metricLabel,
  metricTechnical,
  ms,
  score,
  settingLabel,
  shortModel,
  signed,
} from './format'

describe('number formatting', () => {
  it('shows a dash for missing scores instead of 0', () => {
    expect(score(null)).toBe('–')
    expect(score(undefined)).toBe('–')
    expect(score(0)).toBe('0.000')
    expect(score(0.70833, 2)).toBe('0.71')
  })

  it('signs differences with a true minus and ± for zero', () => {
    expect(signed(0.34)).toBe('+0.340')
    expect(signed(-0.0333)).toBe('−0.033')
    expect(signed(0)).toBe('±0.000')
    expect(signed(null)).toBe('–')
  })

  it('formats sizes and durations', () => {
    expect(bytes(512)).toBe('512 B')
    expect(bytes(865 * 1024)).toBe('865 KB')
    expect(bytes(3.5 * 1024 ** 2)).toBe('3.5 MB')
    expect(ms(481.2)).toBe('481 ms')
    expect(ms(1530)).toBe('1.5 s')
    expect(ms(null)).toBe('–')
  })

  it('labels metrics in plain words, keeps the technical name, and falls back to the raw key', () => {
    expect(metricLabel('reciprocal_rank')).toBe('Right passage near the top')
    expect(metricTechnical('reciprocal_rank')).toMatch(/^MRR/)
    expect(metricLabel('new_metric')).toBe('new_metric')
    // Every metric has all three: a plain name, a technical name and an explanation.
    expect(Object.keys(METRIC_TECHNICAL).sort()).toEqual(Object.keys(METRIC_LABELS).sort())
    expect(Object.keys(METRIC_HELP).sort()).toEqual(Object.keys(METRIC_LABELS).sort())
    expect(settingLabel('candidate_k')).toBe('candidates before reranking')
    expect(settingLabel('some_new_setting')).toBe('some new setting')
    expect(shortModel('openai/gpt-oss-20b')).toBe('gpt-oss-20b')
  })
})

describe('describeConfig', () => {
  const base = {
    embedding_model: 'bge-small-en-v1.5', chunk_size: 400, chunk_overlap: 80, top_k: 5,
    rerank: false, reranker_model: null, mode: 'retrieval', llm_model: null,
  } as unknown as RunConfig

  it('summarises a retrieval run', () => {
    expect(describeConfig(base)).toBe('bge-small-en-v1.5, chunks 400/80, top 5, no rerank')
  })

  it('names the reranker and the LLM in a full run', () => {
    const full = { ...base, rerank: true, reranker_model: 'ms-marco-MiniLM-L6-v2', mode: 'full', llm_model: 'openai/gpt-oss-20b' } as RunConfig
    expect(describeConfig(full)).toBe('bge-small-en-v1.5, chunks 400/80, top 5, rerank ms-marco-MiniLM-L6-v2, LLM gpt-oss-20b')
  })
})
