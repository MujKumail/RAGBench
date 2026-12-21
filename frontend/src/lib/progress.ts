/** Where a run stands, in words: what it is doing, how long is left, what to do next. */
import type { Run } from '../api/types'

export function duration(ms: number): string {
  const minutes = Math.round(ms / 60_000)
  if (ms < 45_000) return 'less than a minute'
  if (minutes < 60) return `${Math.max(1, minutes)} minute${minutes === 1 ? '' : 's'}`
  const h = Math.floor(minutes / 60)
  const m = minutes % 60
  return `${h} hour${h === 1 ? '' : 's'}${m ? ` ${m} minute${m === 1 ? '' : 's'}` : ''}`
}

/**
 * One sentence for the run's state. `now` is the current time (ms); `others` is how many
 * other runs are queued or running, when known (runs execute one at a time).
 */
export function progressText(run: Run, now: number, others?: number): string {
  const done = run.completed_questions
  const total = run.total_questions
  const left = total - done
  switch (run.status) {
    case 'queued':
      if (others) return `Waiting: runs go one at a time, and ${others} other run${others === 1 ? ' is' : 's are'} queued or running.`
      return 'Waiting to start.'
    case 'running': {
      if (run.cancel_requested) return 'Stopping after the current question.'
      if (done === 0) return `Starting: loading the models and the index. The first question can take a minute.`
      const started = run.started_at ? Date.parse(run.started_at) : NaN
      const perQuestion = (now - started) / done
      if (!Number.isFinite(perQuestion) || perQuestion <= 0) return `${done} of ${total} questions done.`
      const eta = perQuestion * left
      return `${done} of ${total} questions done, ${eta < 45_000 ? 'almost finished' : `about ${duration(eta)} left`}.`
    }
    case 'completed': {
      const took = run.started_at && run.finished_at ? Date.parse(run.finished_at) - Date.parse(run.started_at) : NaN
      return `Finished all ${total} questions${Number.isFinite(took) ? ` in ${duration(took)}` : ''}.`
    }
    case 'failed':
    case 'cancelled':
    case 'interrupted': {
      const why = { failed: 'Stopped by an error', cancelled: 'Cancelled', interrupted: 'Stopped when the server restarted' }[run.status]
      if (left <= 0) return `${why}.`
      return `${why} after ${done} of ${total} questions. Resume to do the other ${left}; finished ones are kept.`
    }
  }
}
