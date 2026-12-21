import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import { DifferenceChart, MetricBarChart } from './charts'

describe('MetricBarChart', () => {
  const rows = [
    { id: 27, label: '#27 no rerank', value: 0.424, n: 12 },
    { id: 28, label: '#28 rerank', value: 0.764, n: 12 },
    { id: 29, label: '#29 broken', value: null, n: 0 },
  ]

  it('offers the same numbers as a table, including runs without a score', async () => {
    render(<MetricBarChart rows={rows} metricLabel="MRR" />)
    expect(screen.getByRole('img', { name: /MRR/ })).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Show as table' }))
    const bodyRows = within(screen.getByRole('table')).getAllByRole('row').slice(1)
    expect(bodyRows.map((r) => r.textContent)).toEqual(['#27 no rerank0.42412', '#28 rerank0.76412', '#29 broken–0'])
  })
})

describe('DifferenceChart', () => {
  it('lists each difference with its interval and win/loss counts', async () => {
    render(
      <DifferenceChart
        metricLabel="MRR"
        baselineLabel="#27 no rerank"
        rows={[{ label: '#28 rerank', diff: 0.34, low: 0.09, high: 0.59, wins: 7, losses: 1, ties: 4, n: 12 }]}
      />,
    )
    await userEvent.click(screen.getByRole('button', { name: 'Show as table' }))
    const table = screen.getByRole('table')
    expect(table).toHaveTextContent('+0.340')
    expect(table).toHaveTextContent('+0.090 to +0.590')
    expect(table).toHaveTextContent('7 / 1 / 4')
  })
})
