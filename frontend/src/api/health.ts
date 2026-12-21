import { apiClient } from './client'

export interface HealthResponse {
  status: 'ok' | 'degraded'
  app: string
  environment: string
  database: 'ok' | 'unavailable'
}

export async function getHealth(): Promise<HealthResponse> {
  // A 503 still carries a useful health body (database unavailable), so accept it.
  const response = await apiClient.get<HealthResponse>('/health', {
    validateStatus: (s) => s === 200 || s === 503,
  })
  return response.data
}
