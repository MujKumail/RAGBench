import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { useAsync } from './useAsync'

afterEach(() => vi.useRealTimers())

describe('useAsync', () => {
  it('loads data and clears the loading flag', async () => {
    const loader = vi.fn().mockResolvedValue(['a'])
    const { result } = renderHook(() => useAsync(loader))
    expect(result.current.loading).toBe(true)
    await waitFor(() => expect(result.current.data).toEqual(['a']))
    expect(result.current.loading).toBe(false)
    expect(result.current.error).toBeNull()
  })

  it('turns failures into a readable message', async () => {
    const loader = vi.fn().mockRejectedValue(new Error('Dataset not found'))
    const { result } = renderHook(() => useAsync(loader))
    await waitFor(() => expect(result.current.error).toBe('Dataset not found'))
    expect(result.current.data).toBeNull()
  })

  it('keeps the current data on screen while reloading', async () => {
    let resolveSecond: (v: string) => void = () => {}
    const loader = vi.fn()
      .mockResolvedValueOnce('first')
      .mockImplementationOnce(() => new Promise<string>((r) => { resolveSecond = r }))
    const { result } = renderHook(() => useAsync(loader))
    await waitFor(() => expect(result.current.data).toBe('first'))

    act(() => result.current.reload())
    await waitFor(() => expect(result.current.refreshing).toBe(true))
    expect(result.current.data).toBe('first')
    expect(result.current.loading).toBe(false)

    await act(async () => resolveSecond('second'))
    expect(result.current.data).toBe('second')
    expect(result.current.refreshing).toBe(false)
  })

  it('polls while shouldPoll is true and stops when it turns false', async () => {
    vi.useFakeTimers()
    const statuses = ['running', 'running', 'completed']
    const loader = vi.fn(() => Promise.resolve(statuses.shift() ?? 'completed'))
    renderHook(() => useAsync(loader, { pollMs: 1000, shouldPoll: (s) => s === 'running' }))

    await act(async () => { await vi.advanceTimersByTimeAsync(0) })
    expect(loader).toHaveBeenCalledTimes(1)
    await act(async () => { await vi.advanceTimersByTimeAsync(1000) })
    expect(loader).toHaveBeenCalledTimes(2)
    await act(async () => { await vi.advanceTimersByTimeAsync(1000) })
    expect(loader).toHaveBeenCalledTimes(3) // returned 'completed'
    await act(async () => { await vi.advanceTimersByTimeAsync(5000) })
    expect(loader).toHaveBeenCalledTimes(3)
  })

  it('ignores a slow response that arrives after the loader changed', async () => {
    let resolveOld: (v: string) => void = () => {}
    const oldLoader = () => new Promise<string>((r) => { resolveOld = r })
    const newLoader = () => Promise.resolve('new')
    const { result, rerender } = renderHook(({ loader }) => useAsync(loader), { initialProps: { loader: oldLoader } })
    rerender({ loader: newLoader })
    await waitFor(() => expect(result.current.data).toBe('new'))
    await act(async () => resolveOld('old'))
    expect(result.current.data).toBe('new')
  })
})
