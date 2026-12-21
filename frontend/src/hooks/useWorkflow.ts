import { useEffect, useState } from 'react'
import { useLocation } from 'react-router'
import { DATA_CHANGED_EVENT } from '../api/client'
import { getWorkflow } from '../api/endpoints'
import type { WorkflowStatus } from '../api/types'
import { useAsync } from './useAsync'

const hasActiveRuns = (s: WorkflowStatus) => s.active_runs > 0

/**
 * The workflow status, kept current: refetched on every page change and after every
 * successful change made through the API, and polled while runs are in progress.
 */
export function useWorkflow() {
  const { pathname } = useLocation()
  const [changes, setChanges] = useState(0)

  useEffect(() => {
    const onChange = () => setChanges((n) => n + 1)
    window.addEventListener(DATA_CHANGED_EVENT, onChange)
    return () => window.removeEventListener(DATA_CHANGED_EVENT, onChange)
  }, [])

  return useAsync(getWorkflow, {
    refreshKey: `${pathname}#${changes}`,
    pollMs: 4000,
    shouldPoll: hasActiveRuns,
  })
}
