import type { Run } from '../api/types'
import { useNow } from '../hooks/useNow'
import { progressText } from '../lib/progress'
import { ProgressBar } from './ui'

const isActive = (r: Run) => r.status === 'queued' || r.status === 'running'

/**
 * A run's progress bar (while it runs) and one sentence saying where it stands: time left,
 * waiting for other runs, or how it ended and what to do. `activeRuns` is the number of
 * queued or running runs on the server, from GET /workflow.
 */
export function RunProgress({ run, activeRuns, compact = false }: { run: Run; activeRuns?: number; compact?: boolean }) {
  const active = isActive(run)
  const now = useNow(5000, active)
  const others = activeRuns === undefined ? undefined : Math.max(0, activeRuns - 1)
  const bad = run.status === 'failed' || run.status === 'interrupted'
  return (
    <div className="space-y-1">
      {active && (
        <ProgressBar value={run.completed_questions} max={run.total_questions} label={`Progress of run ${run.id}`} />
      )}
      {(active || !compact || bad || run.status === 'cancelled') && (
        <p aria-live={active ? 'polite' : undefined} className={`text-xs ${bad ? 'text-warning-ink' : 'text-muted'}`}>
          {progressText(run, now, others)}
        </p>
      )}
    </div>
  )
}
