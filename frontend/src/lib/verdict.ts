/**
 * Plain-language verdicts for a paired comparison of two runs on one metric.
 *
 * The rule is the one the statistics table uses: a difference counts as real only when the
 * whole 95% interval lies on one side of zero. Every metric here is "higher is better".
 */
import type { PairedComparison } from '../api/types'
import { signed } from './format'

export type VerdictTone = 'better' | 'worse' | 'unclear' | 'same' | 'none'

export interface Verdict {
  tone: VerdictTone
  /** One or two words for lists: "Better", "Can't tell yet", ... */
  word: string
  headline: string
  detail: string
}

const WORDS: Record<VerdictTone, string> = {
  better: 'Better',
  worse: 'Worse',
  unclear: 'Can’t tell yet',
  same: 'No difference',
  none: 'Not measured',
}

function counts(p: PairedComparison): string {
  return `Better on ${p.wins} of ${p.n_pairs} questions, worse on ${p.losses}, the same on ${p.ties}.`
}

export function verdict(p: PairedComparison, metric: string, run: string, baseline: string): Verdict {
  const make = (tone: VerdictTone, headline: string, detail: string): Verdict => ({
    tone, word: WORDS[tone], headline, detail,
  })
  if (p.n_pairs === 0 || p.mean_difference === null) {
    return make('none', `“${metric}” was not measured for both runs`, 'There are no questions with a score in both runs.')
  }
  if (p.wins === 0 && p.losses === 0) {
    return make('same', `No difference in “${metric}”`, `All ${p.n_pairs} questions scored the same in both runs.`)
  }
  const range = p.ci_low !== null && p.ci_high !== null ? `${signed(p.ci_low)} to ${signed(p.ci_high)}` : null
  const change = `The average change is ${signed(p.mean_difference)}`
  if (p.ci_low !== null && p.ci_low > 0) {
    return make(
      'better',
      `${run} is better than ${baseline} at “${metric}”`,
      `${counts(p)} ${change}, and its likely range (${range}) is entirely above zero, so this is probably a real improvement, not chance.`,
    )
  }
  if (p.ci_high !== null && p.ci_high < 0) {
    return make(
      'worse',
      `${run} is worse than ${baseline} at “${metric}”`,
      `${counts(p)} ${change}, and its likely range (${range}) is entirely below zero, so this is probably a real drop, not chance.`,
    )
  }
  return make(
    'unclear',
    `Can’t tell yet whether ${run} is better than ${baseline} at “${metric}”`,
    `${counts(p)} ${change}${range ? `, but its likely range (${range}) includes zero` : ''}, so the difference could be chance. More questions would make the test more sensitive.`,
  )
}
