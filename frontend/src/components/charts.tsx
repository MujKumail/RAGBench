/**
 * Charts (Recharts), following the data-viz rules used across RAGBench:
 * one series colour (validated palette slot 1), thin bars with a rounded data end,
 * hairline grid, values at bar tips, a tooltip on every mark, and a table view so
 * nothing depends on hovering or on colour.
 */
import { useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { score, signed } from '../lib/format'
import { table } from '../lib/table'

const AXIS_TICK = { fill: 'var(--chart-muted)', fontSize: 12 }
const ROW_HEIGHT = 36

function TooltipBox({ children }: { children: React.ReactNode }) {
  return (
    <div className="rounded-md border border-rule bg-surface px-3 py-2 text-sm shadow-sm">{children}</div>
  )
}

function TableToggle({ children }: { children: React.ReactNode }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="mt-2">
      <button type="button" className="text-sm text-link hover:underline" aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? 'Hide table' : 'Show as table'}
      </button>
      {open && <div className="mt-2">{children}</div>}
    </div>
  )
}

// ---- metric by configuration -------------------------------------------------------

export interface BarRow {
  id: number
  label: string
  value: number | null
  n: number
}

export function MetricBarChart({ rows, metricLabel }: { rows: BarRow[]; metricLabel: string }) {
  const data = rows.filter((r) => r.value !== null).sort((a, b) => (b.value ?? 0) - (a.value ?? 0))
  const missing = rows.length - data.length
  return (
    <figure>
      <div role="img" aria-label={`${metricLabel} by configuration, highest first`}>
        <ResponsiveContainer width="100%" height={data.length * ROW_HEIGHT + 40}>
          <BarChart data={data} layout="vertical" margin={{ top: 4, right: 56, bottom: 4, left: 8 }}>
            <CartesianGrid horizontal={false} stroke="var(--grid)" />
            <XAxis
              type="number"
              domain={[0, 1]}
              ticks={[0, 0.25, 0.5, 0.75, 1]}
              tick={AXIS_TICK}
              axisLine={{ stroke: 'var(--axis)' }}
              tickLine={false}
            />
            <YAxis type="category" dataKey="label" width={280} tick={CategoryTick} axisLine={{ stroke: 'var(--axis)' }} tickLine={false} />
            <Tooltip
              cursor={{ fill: 'var(--surface-2)' }}
              content={({ active, payload }) => {
                const row = active && payload?.[0] ? (payload[0].payload as BarRow) : null
                return row ? (
                  <TooltipBox>
                    <p className="font-semibold tabular">{score(row.value)}</p>
                    <p className="text-muted">{row.label}</p>
                    <p className="text-xs text-muted">mean over {row.n} questions</p>
                  </TooltipBox>
                ) : null
              }}
            />
            <Bar dataKey="value" fill="var(--series-1)" maxBarSize={24} radius={[0, 4, 4, 0]} isAnimationActive={false}>
              <LabelList
                dataKey="value"
                position="right"
                formatter={(v: unknown) => score(v as number)}
                style={{ fill: 'var(--chart-ink)', fontSize: 12 }}
              />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      {missing > 0 && <figcaption className="text-xs text-muted">{missing} runs have no value for this metric.</figcaption>}
      <TableToggle>
        <table className={table.table}>
          <thead>
            <tr>
              <th className={table.th}>Configuration</th>
              <th className={table.thNum}>{metricLabel}</th>
              <th className={table.thNum}>n</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.id}>
                <td className={table.td}>{r.label}</td>
                <td className={table.tdNum}>{score(r.value)}</td>
                <td className={table.tdNum}>{r.n}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableToggle>
    </figure>
  )
}

// ---- paired differences (forest plot) ---------------------------------------------

export interface DiffRow {
  label: string
  diff: number
  low: number | null
  high: number | null
  wins: number
  losses: number
  ties: number
  n: number
}

/** Run labels on one line (Recharts would wrap them at an arbitrary width). */
function CategoryTick({ x, y, payload }: { x?: number | string; y?: number | string; payload?: { value?: unknown } }) {
  return (
    <text x={x} y={y} dy={4} textAnchor="end" fill={AXIS_TICK.fill} fontSize={AXIS_TICK.fontSize}>
      {String(payload?.value ?? '')}
    </text>
  )
}

function IntervalEnd({ cx, cy }: { cx?: number; cy?: number }) {
  if (cx === undefined || cy === undefined) return <g />
  return <line x1={cx} x2={cx} y1={cy - 5} y2={cy + 5} stroke="var(--series-1)" strokeWidth={2} />
}

export function DifferenceChart({ rows, metricLabel, baselineLabel }: { rows: DiffRow[]; metricLabel: string; baselineLabel: string }) {
  // Recharts' ErrorBar mis-scales x-direction offsets on this chart, so each interval
  // is drawn as its own two-point series joined by a line, positioned by the x scale.
  const means = rows.map((r) => ({ ...r, x: r.diff }))
  const intervals = rows
    .filter((r) => r.low !== null && r.high !== null)
    .map((r) => [{ ...r, x: r.low as number }, { ...r, x: r.high as number }])
  const extent = Math.max(0.1, ...rows.flatMap((r) => [Math.abs(r.low ?? r.diff), Math.abs(r.high ?? r.diff)]))
  const bound = Math.ceil(extent * 10) / 10
  return (
    <figure>
      <div role="img" aria-label={`Difference in ${metricLabel} versus ${baselineLabel}, with 95% intervals`}>
        <ResponsiveContainer width="100%" height={rows.length * 44 + 72}>
          <ScatterChart margin={{ top: 24, right: 24, bottom: 24, left: 8 }}>
            <CartesianGrid horizontal={false} stroke="var(--grid)" />
            <XAxis
              type="number"
              dataKey="x"
              domain={[-bound, bound]}
              tick={AXIS_TICK}
              tickFormatter={(v: number) => signed(v, 2)}
              axisLine={{ stroke: 'var(--axis)' }}
              tickLine={false}
              label={{ value: `${metricLabel}: run minus baseline`, position: 'insideBottom', offset: -16, fill: 'var(--chart-muted)', fontSize: 12 }}
            />
            <YAxis type="category" dataKey="label" width={280} tick={CategoryTick} axisLine={false} tickLine={false} allowDuplicatedCategory={false} />
            <ReferenceLine
              x={0}
              stroke="var(--chart-muted)"
              strokeWidth={1.5}
              strokeDasharray="6 4"
              label={{ value: 'no difference', position: 'top', fill: 'var(--chart-muted)', fontSize: 11 }}
            />
            <Tooltip
              cursor={false}
              content={({ active, payload }) => {
                const row = active && payload?.[0] ? (payload[0].payload as DiffRow) : null
                return row ? (
                  <TooltipBox>
                    <p className="font-semibold tabular">{signed(row.diff)}</p>
                    <p className="text-muted">{row.label}</p>
                    <p className="text-xs text-muted tabular">
                      95% interval {signed(row.low)} to {signed(row.high)}
                    </p>
                    <p className="text-xs text-muted tabular">
                      better on {row.wins}, worse on {row.losses}, tied on {row.ties} of {row.n} questions
                    </p>
                  </TooltipBox>
                ) : null
              }}
            />
            {intervals.map((points) => (
              <Scatter
                key={points[0].label}
                data={points}
                line={{ stroke: 'var(--series-1)', strokeWidth: 2 }}
                shape={IntervalEnd}
                legendType="none"
                isAnimationActive={false}
              />
            ))}
            <Scatter data={means} fill="var(--series-1)" stroke="var(--surface)" strokeWidth={2} isAnimationActive={false} shape="circle" />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <figcaption className="mt-1 max-w-[80ch] text-xs text-muted">
        Dot: mean per-question difference from {baselineLabel}. Line: 95% bootstrap interval. An interval that crosses the dashed line means this dataset cannot tell the two apart.
      </figcaption>
      <TableToggle>
        <table className={table.table}>
          <thead>
            <tr>
              <th className={table.th}>Run</th>
              <th className={table.thNum}>Difference</th>
              <th className={table.thNum}>95% interval</th>
              <th className={table.thNum}>Better / worse / tied</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.label}>
                <td className={table.td}>{r.label}</td>
                <td className={table.tdNum}>{signed(r.diff)}</td>
                <td className={table.tdNum}>{signed(r.low)} to {signed(r.high)}</td>
                <td className={table.tdNum}>{r.wins} / {r.losses} / {r.ties}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableToggle>
    </figure>
  )
}
