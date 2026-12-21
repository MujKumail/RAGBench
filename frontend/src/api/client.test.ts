import { AxiosError, AxiosHeaders, type AxiosAdapter } from 'axios'
import { describe, expect, it, vi } from 'vitest'
import { DATA_CHANGED_EVENT, apiClient, getErrorMessage } from './client'

function axiosError(status?: number, data?: unknown) {
  const config = { headers: new AxiosHeaders() }
  const response = status === undefined ? undefined : { status, statusText: '', headers: {}, config, data }
  return new AxiosError('failed', 'ERR', config, null, response)
}

describe('getErrorMessage', () => {
  it('shows the backend error message', () => {
    const err = axiosError(422, { error: { code: 'invalid_input', message: 'Quote not found on page 3' } })
    expect(getErrorMessage(err)).toBe('Quote not found on page 3')
  })

  it('explains when the backend cannot be reached', () => {
    expect(getErrorMessage(axiosError())).toMatch(/Cannot reach the backend/)
  })

  it('falls back to the status code for unexpected bodies', () => {
    expect(getErrorMessage(axiosError(502, '<html>Bad gateway</html>'))).toBe('Request failed with status 502')
  })

  it('keeps messages from our own errors and hides anything else', () => {
    expect(getErrorMessage(new Error('That file is not valid JSON.'))).toBe('That file is not valid JSON.')
    expect(getErrorMessage({ weird: true })).toBe('Unexpected error')
  })
})

describe('data-changed signal', () => {
  it('fires after a successful change, but not after a read', async () => {
    const listener = vi.fn()
    window.addEventListener(DATA_CHANGED_EVENT, listener)
    // Answer every request locally instead of sending it.
    const adapter: AxiosAdapter = async (config) => ({ data: {}, status: 200, statusText: 'OK', headers: {}, config })
    try {
      await apiClient.get('/documents', { adapter })
      expect(listener).not.toHaveBeenCalled()
      await apiClient.post('/datasets', {}, { adapter })
      await apiClient.delete('/documents/1', { adapter })
      expect(listener).toHaveBeenCalledTimes(2)
    } finally {
      window.removeEventListener(DATA_CHANGED_EVENT, listener)
    }
  })
})
