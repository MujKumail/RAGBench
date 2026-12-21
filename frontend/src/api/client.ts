import axios, { AxiosError } from 'axios'

/** One shared HTTP client. Every API module in src/api uses it; components never call axios directly. */
export const apiClient = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000/api',
  timeout: 30_000,
})

/** Fired after every successful change (upload, create, delete, start a run, ...). */
export const DATA_CHANGED_EVENT = 'ragbench:data-changed'

// Lets parts of the page that summarise everything (the step tracker) refresh themselves
// without each page having to tell them.
apiClient.interceptors.response.use((response) => {
  const method = (response.config.method ?? 'get').toLowerCase()
  if (method !== 'get' && typeof window !== 'undefined') {
    window.dispatchEvent(new Event(DATA_CHANGED_EVENT))
  }
  return response
})

/** Shape of every error body the backend returns (see backend/app/core/errors.py). */
interface ApiErrorBody {
  error?: { code?: string; message?: string }
}

/** Turn any thrown value into a message that is safe and useful to show in the UI. */
export function getErrorMessage(error: unknown): string {
  if (error instanceof AxiosError) {
    const body = error.response?.data as ApiErrorBody | undefined
    if (body?.error?.message) return body.error.message
    if (!error.response) return 'Cannot reach the backend. Is the API server running?'
    return `Request failed with status ${error.response.status}`
  }
  // Errors thrown by our own code (e.g. "That file is not valid JSON.") carry a readable message.
  if (error instanceof Error && error.message) return error.message
  return 'Unexpected error'
}
