import { useEffect, useState } from 'react'

/** The current time, updated every `intervalMs` while `active` (for "time left" estimates). */
export function useNow(intervalMs = 5000, active = true): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!active) return
    const timer = window.setInterval(() => setNow(Date.now()), intervalMs)
    return () => window.clearInterval(timer)
  }, [intervalMs, active])
  return now
}
