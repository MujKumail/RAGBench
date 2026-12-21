import { useCallback, useEffect, useRef, useState } from 'react'
import { getErrorMessage } from '../api/client'

export interface AsyncState<T> {
  data: T | null
  error: string | null
  /** True only for the first load (nothing to show yet). */
  loading: boolean
  /** True while refetching with data already on screen. */
  refreshing: boolean
  /** Refetch, keeping the current data visible until the new data arrives. */
  reload: () => void
}

interface Options<T> {
  /** Poll every pollMs while shouldPoll(data) is true (e.g. while a run is active). */
  pollMs?: number
  shouldPoll?: (data: T) => boolean
  /** Refetch (keeping current data on screen) whenever this value changes. */
  refreshKey?: unknown
}

/**
 * Run an async loader on mount (and whenever `loader` changes) with consistent
 * loading / error / data state. Pass a stable function (module-level, or useCallback).
 */
export function useAsync<T>(loader: () => Promise<T>, options: Options<T> = {}): AsyncState<T> {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [attempt, setAttempt] = useState(0)
  // Counts finished loads. Polling keys on this, not on `data`: an unchanged result keeps
  // the same state value, which would otherwise stop polling silently.
  const [loads, setLoads] = useState(0)
  const { pollMs, shouldPoll, refreshKey } = options
  const shouldPollRef = useRef(shouldPoll)

  useEffect(() => {
    shouldPollRef.current = shouldPoll
  }, [shouldPoll])

  useEffect(() => {
    let cancelled = false
    loader()
      .then((result) => {
        if (cancelled) return
        setData(result)
        setError(null)
        setLoads((n) => n + 1)
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(getErrorMessage(err))
      })
      .finally(() => {
        if (cancelled) return
        setLoading(false)
        setRefreshing(false)
      })
    return () => {
      cancelled = true
    }
  }, [loader, attempt, refreshKey])

  const reload = useCallback(() => {
    setRefreshing(true)
    setAttempt((n) => n + 1)
  }, [])

  // Polling: schedule the next refetch after each successful load while still active.
  useEffect(() => {
    if (!pollMs || data === null || !shouldPollRef.current?.(data)) return
    const timer = window.setTimeout(reload, pollMs)
    return () => window.clearTimeout(timer)
  }, [data, loads, pollMs, reload])

  return { data, error, loading, refreshing, reload }
}
