import { describe, expect, it } from 'vitest'
import type { Run } from '../api/types'
import { duration, progressText } from './progress'

const T0 = Date.parse('2026-12-21T10:00:00Z')
const run = (patch: Partial<Run>): Run => ({
  id: 1, status: 'running', completed_questions: 0, total_questions: 15, cancel_requested: false,
  started_at: '2026-12-21T10:00:00Z', finished_at: null, ...patch,
} as Run)

describe('progressText', () => {
  it('estimates the time left from the pace so far', () => {
    // 5 questions in 2 minutes: 10 left take about 4 minutes.
    expect(progressText(run({ completed_questions: 5 }), T0 + 120_000)).toBe('5 of 15 questions done, about 4 minutes left.')
    expect(progressText(run({ completed_questions: 14 }), T0 + 140_000)).toBe('14 of 15 questions done, almost finished.')
  })

  it('explains the first question, stopping and waiting', () => {
    expect(progressText(run({}), T0)).toMatch(/^Starting: loading the models/)
    expect(progressText(run({ completed_questions: 3, cancel_requested: true }), T0)).toBe('Stopping after the current question.')
    expect(progressText(run({ status: 'queued', started_at: null }), T0, 2)).toBe(
      'Waiting: runs go one at a time, and 2 other runs are queued or running.')
    expect(progressText(run({ status: 'queued', started_at: null }), T0, 0)).toBe('Waiting to start.')
  })

  it('says how a run ended and what to do about it', () => {
    expect(progressText(run({ status: 'completed', completed_questions: 15, finished_at: '2026-12-21T10:03:10Z' }), T0))
      .toBe('Finished all 15 questions in 3 minutes.')
    expect(progressText(run({ status: 'interrupted', completed_questions: 6 }), T0))
      .toBe('Stopped when the server restarted after 6 of 15 questions. Resume to do the other 9; finished ones are kept.')
    expect(progressText(run({ status: 'cancelled', completed_questions: 15 }), T0)).toBe('Cancelled.')
  })
})

it('formats durations in words', () => {
  expect([30_000, 60_000, 150_000, 3_600_000, 4_500_000].map(duration)).toEqual(
    ['less than a minute', '1 minute', '3 minutes', '1 hour', '1 hour 15 minutes'])
})
