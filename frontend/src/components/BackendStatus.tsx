import { getHealth } from '../api/health'
import { useAsync } from '../hooks/useAsync'
import { Icon } from './ui'

function StatusLine({ ok, label }: { ok: boolean; label: string }) {
  return (
    <span className={`inline-flex items-center gap-1.5 text-sm ${ok ? 'text-good-ink' : 'text-critical-ink'}`}>
      <Icon name={ok ? 'check' : 'x'} />
      {label}
    </span>
  )
}

/** One line: is the API reachable, and can it reach PostgreSQL? */
export function BackendStatus() {
  const { data, error, loading, refreshing, reload } = useAsync(getHealth)

  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-sm">
      {loading && <span className="text-muted">Checking backend…</span>}
      {!loading && error && <StatusLine ok={false} label={`API unreachable: ${error}`} />}
      {!loading && data && (
        <>
          <StatusLine ok label="API connected" />
          <StatusLine
            ok={data.database === 'ok'}
            label={data.database === 'ok' ? 'Database connected' : 'Database unavailable'}
          />
          <span className="text-muted">Environment: {data.environment}</span>
        </>
      )}
      <button
        type="button"
        onClick={reload}
        disabled={refreshing}
        className="text-link hover:underline disabled:opacity-50"
      >
        {refreshing ? 'Checking…' : 'Recheck'}
      </button>
    </div>
  )
}
