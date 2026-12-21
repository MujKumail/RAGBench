import { describe, expect, it, vi } from 'vitest'
import { apiClient } from './client'
import { compareRuns } from './endpoints'

describe('compareRuns', () => {
  it('sends each run id as a repeated query parameter, in order', async () => {
    const get = vi.spyOn(apiClient, 'get').mockResolvedValue({ data: { runs: [] } })
    await compareRuns([27, 28, 3])
    expect(get).toHaveBeenCalledWith('/runs/compare?run_ids=27&run_ids=28&run_ids=3')
  })
})
