import { describe, expect, it } from 'vitest'
import type { PairedComparison } from '../api/types'
import { verdict } from './verdict'

const pair = (p: Partial<PairedComparison>): PairedComparison => ({
  run_id: 2, n_pairs: 12, mean_difference: 0, ci_low: 0, ci_high: 0, wins: 0, losses: 0, ties: 12, ...p,
})

describe('verdict', () => {
  it('calls a difference real only when the whole interval is above zero', () => {
    const v = verdict(pair({ mean_difference: 0.34, ci_low: 0.09, ci_high: 0.59, wins: 7, losses: 1, ties: 4 }),
      'Right passage near the top', '#28 rerank', '#27 no rerank')
    expect(v.tone).toBe('better')
    expect(v.headline).toBe('#28 rerank is better than #27 no rerank at “Right passage near the top”')
    expect(v.detail).toContain('Better on 7 of 12 questions, worse on 1, the same on 4.')
    expect(v.detail).toContain('+0.090 to +0.590')
    expect(v.detail).toContain('probably a real improvement')
  })

  it('reports a drop when the whole interval is below zero', () => {
    const v = verdict(pair({ mean_difference: -0.2, ci_low: -0.3, ci_high: -0.05, wins: 1, losses: 6, ties: 5 }), 'M', 'B', 'A')
    expect(v.tone).toBe('worse')
    expect(v.word).toBe('Worse')
    expect(v.detail).toContain('below zero')
  })

  it("says it can't tell when the interval includes zero, even if the average went up", () => {
    const v = verdict(pair({ mean_difference: 0.063, ci_low: -0.042, ci_high: 0.188, wins: 2, losses: 1, ties: 9 }), 'M', 'B', 'A')
    expect(v.tone).toBe('unclear')
    expect(v.word).toBe('Can’t tell yet')
    expect(v.detail).toContain('could be chance')
  })

  it('reports no difference when every question tied, and nothing when nothing was measured', () => {
    expect(verdict(pair({}), 'M', 'B', 'A').tone).toBe('same')
    expect(verdict(pair({ n_pairs: 0, mean_difference: null, ci_low: null, ci_high: null }), 'M', 'B', 'A').tone).toBe('none')
  })
})
