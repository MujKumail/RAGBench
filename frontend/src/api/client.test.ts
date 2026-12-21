import { AxiosError, AxiosHeaders } from 'axios'
import { describe, expect, it } from 'vitest'
import { getErrorMessage } from './client'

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
