import { useCallback, useState } from 'react'
import { getErrorMessage } from '../api/client'

export interface ActionState<A extends unknown[], R> {
  run: (...args: A) => Promise<R | undefined>
  pending: boolean
  error: string | null
  /** Message from the last successful run (via the success formatter), for a confirmation line. */
  success: string | null
  reset: () => void
}

/**
 * Wrap a user-triggered call (save, upload, delete...) with pending / error / success
 * state. Errors are caught and shown, never thrown into the component tree.
 */
export function useAction<A extends unknown[], R>(
  action: (...args: A) => Promise<R>,
  successMessage?: (result: R) => string,
): ActionState<A, R> {
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [success, setSuccess] = useState<string | null>(null)

  const run = useCallback(
    async (...args: A) => {
      setPending(true)
      setError(null)
      setSuccess(null)
      try {
        const result = await action(...args)
        if (successMessage) setSuccess(successMessage(result))
        return result
      } catch (err) {
        setError(getErrorMessage(err))
        return undefined
      } finally {
        setPending(false)
      }
    },
    [action, successMessage],
  )

  const reset = useCallback(() => {
    setError(null)
    setSuccess(null)
  }, [])

  return { run, pending, error, success, reset }
}
