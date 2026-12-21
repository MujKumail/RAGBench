/**
 * Small, shared UI building blocks. Pages compose these; styling lives here so every
 * page looks and behaves the same (loading, errors, empty states, focus, dark mode).
 */
import { useId } from 'react'
import type {
  ButtonHTMLAttributes,
  ComponentProps,
  InputHTMLAttributes,
  ReactNode,
  SelectHTMLAttributes,
  TextareaHTMLAttributes,
} from 'react'
import { Link } from 'react-router'
import type { RunStatus } from '../api/types'

// ---- icons (decorative; meaning always also carried by text) -----------------------

type IconName = 'check' | 'x' | 'alert' | 'clock' | 'dot' | 'info'

export function Icon({ name, className = 'h-4 w-4' }: { name: IconName; className?: string }) {
  const common = {
    className,
    viewBox: '0 0 16 16',
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth: 1.75,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    'aria-hidden': true,
  }
  switch (name) {
    case 'check':
      return <svg {...common}><path d="M3 8.5l3 3 7-7" /></svg>
    case 'x':
      return <svg {...common}><path d="M4 4l8 8M12 4l-8 8" /></svg>
    case 'alert':
      return <svg {...common}><path d="M8 2.5l6 11H2l6-11z" /><path d="M8 7v3M8 12h.01" /></svg>
    case 'clock':
      return <svg {...common}><circle cx="8" cy="8" r="5.5" /><path d="M8 5v3l2 1.5" /></svg>
    case 'info':
      return <svg {...common}><circle cx="8" cy="8" r="5.5" /><path d="M8 7.5V11M8 5h.01" /></svg>
    case 'dot':
      return (
        <svg className={className} viewBox="0 0 16 16" aria-hidden>
          <circle cx="8" cy="8" r="3.5" fill="currentColor" />
        </svg>
      )
  }
}

// ---- layout ------------------------------------------------------------------------

export function PageHeader({
  title,
  description,
  back,
  actions,
}: {
  title: ReactNode
  description?: ReactNode
  back?: { to: string; label: string }
  actions?: ReactNode
}) {
  return (
    <header className="mb-8">
      {back && (
        <Link to={back.to} className="mb-3 inline-block text-sm text-link hover:underline">
          ← {back.label}
        </Link>
      )}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          <h1 className="text-[1.75rem] leading-tight font-semibold tracking-[-0.01em] text-ink">{title}</h1>
          {description && <div className="mt-2 max-w-[70ch] text-[0.9375rem] text-muted">{description}</div>}
        </div>
        {actions && <div className="flex flex-wrap gap-2">{actions}</div>}
      </div>
    </header>
  )
}

export function Section({
  title,
  description,
  actions,
  children,
  className = '',
}: {
  title: ReactNode
  description?: ReactNode
  actions?: ReactNode
  children: ReactNode
  className?: string
}) {
  return (
    <section className={`mb-10 ${className}`}>
      <div className="mb-3 flex flex-wrap items-end justify-between gap-3 border-b border-rule pb-2">
        <div>
          <h2 className="text-lg font-semibold text-ink">{title}</h2>
          {description && <p className="mt-0.5 max-w-[75ch] text-sm text-muted">{description}</p>}
        </div>
        {actions && <div className="flex flex-wrap gap-2">{actions}</div>}
      </div>
      {children}
    </section>
  )
}

/** A bordered surface, used only where grouping a form or a figure helps. */
export function Panel({ children, className = '' }: { children: ReactNode; className?: string }) {
  return <div className={`rounded-lg border border-rule bg-surface p-5 ${className}`}>{children}</div>
}

// ---- feedback ----------------------------------------------------------------------

const NOTICE_STYLES = {
  info: { wash: 'bg-info-wash', ink: 'text-ink', icon: 'info' as const },
  success: { wash: 'bg-good-wash', ink: 'text-good-ink', icon: 'check' as const },
  warning: { wash: 'bg-warning-wash', ink: 'text-warning-ink', icon: 'alert' as const },
  error: { wash: 'bg-critical-wash', ink: 'text-critical-ink', icon: 'x' as const },
}

export function Notice({
  tone,
  children,
  action,
}: {
  tone: keyof typeof NOTICE_STYLES
  children: ReactNode
  action?: ReactNode
}) {
  const s = NOTICE_STYLES[tone]
  return (
    <div
      role={tone === 'error' ? 'alert' : 'status'}
      className={`flex items-start gap-2.5 rounded-md px-3.5 py-2.5 text-sm ${s.wash}`}
    >
      <span className={`mt-0.5 shrink-0 ${s.ink}`}>
        <Icon name={s.icon} />
      </span>
      <div className="min-w-0 flex-1 text-ink">{children}</div>
      {action}
    </div>
  )
}

export function ErrorNotice({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <Notice
      tone="error"
      action={
        onRetry && (
          <button type="button" onClick={onRetry} className="text-sm font-medium text-link hover:underline">
            Try again
          </button>
        )
      }
    >
      {message}
    </Notice>
  )
}

export function Loading({ label = 'Loading…' }: { label?: string }) {
  return (
    <p className="flex items-center gap-2 py-6 text-sm text-muted" role="status">
      <span className="h-3 w-3 animate-spin rounded-full border-2 border-rule-strong border-t-ink" />
      {label}
    </p>
  )
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-lg border border-dashed border-rule-strong px-6 py-8 text-center">
      <p className="font-medium text-ink">{title}</p>
      {children && <div className="mx-auto mt-1 max-w-[60ch] text-sm text-muted">{children}</div>}
    </div>
  )
}

// ---- controls ----------------------------------------------------------------------

type ButtonVariant = 'primary' | 'secondary' | 'danger' | 'ghost'

const BUTTON_STYLES: Record<ButtonVariant, string> = {
  primary: 'bg-primary text-primary-ink hover:opacity-90',
  secondary: 'border border-rule-strong bg-surface text-ink hover:bg-surface-2',
  danger: 'border border-rule-strong bg-surface text-critical-ink hover:bg-critical-wash',
  ghost: 'text-link hover:bg-surface-2',
}

export function Button({
  variant = 'secondary',
  pending = false,
  children,
  className = '',
  disabled,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: ButtonVariant; pending?: boolean }) {
  return (
    <button
      type="button"
      {...rest}
      disabled={disabled || pending}
      aria-busy={pending || undefined}
      className={`inline-flex items-center justify-center gap-2 rounded-md px-3.5 py-1.5 text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${BUTTON_STYLES[variant]} ${className}`}
    >
      {pending && (
        <span className="h-3 w-3 animate-spin rounded-full border-2 border-current border-t-transparent" />
      )}
      {children}
    </button>
  )
}

/** A link styled as a button, for actions that move to another page. */
export function ButtonLink({
  to,
  variant = 'secondary',
  children,
  className = '',
}: {
  to: string
  variant?: ButtonVariant
  children: ReactNode
  className?: string
}) {
  return (
    <Link
      to={to}
      className={`inline-flex items-center justify-center gap-2 rounded-md px-3.5 py-1.5 text-sm font-medium transition-colors ${BUTTON_STYLES[variant]} ${className}`}
    >
      {children}
    </Link>
  )
}

export function Field({
  label,
  hint,
  children,
  className = '',
}: {
  label: string
  hint?: ReactNode
  children: ReactNode
  className?: string
}) {
  return (
    <label className={`block text-sm ${className}`}>
      <span className="mb-1 block font-medium text-ink">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-xs text-muted">{hint}</span>}
    </label>
  )
}

const INPUT =
  'w-full rounded-md border border-rule-strong bg-surface px-2.5 py-1.5 text-sm text-ink placeholder:text-muted disabled:opacity-60'

export function TextInput(props: ComponentProps<'input'>) {
  return <input {...props} className={`${INPUT} ${props.className ?? ''}`} />
}

export function TextArea(props: TextareaHTMLAttributes<HTMLTextAreaElement>) {
  return <textarea {...props} className={`${INPUT} ${props.className ?? ''}`} />
}

export function Select({
  children,
  ...props
}: SelectHTMLAttributes<HTMLSelectElement> & { children: ReactNode }) {
  return (
    <select {...props} className={`${INPUT} ${props.className ?? ''}`}>
      {children}
    </select>
  )
}

export function Checkbox({
  label,
  hint,
  ...props
}: InputHTMLAttributes<HTMLInputElement> & { label: string; hint?: string }) {
  return (
    <label className="flex items-start gap-2 text-sm">
      <input type="checkbox" {...props} className="mt-0.5 h-4 w-4 accent-[var(--ink)]" />
      <span>
        <span className="text-ink">{label}</span>
        {hint && <span className="block text-xs text-muted">{hint}</span>}
      </span>
    </label>
  )
}

// ---- status ------------------------------------------------------------------------

const STATUS: Record<RunStatus, { label: string; icon: IconName; ink: string }> = {
  queued: { label: 'Queued', icon: 'clock', ink: 'text-muted' },
  running: { label: 'Running', icon: 'dot', ink: 'text-link' },
  completed: { label: 'Completed', icon: 'check', ink: 'text-good-ink' },
  failed: { label: 'Failed', icon: 'x', ink: 'text-critical-ink' },
  cancelled: { label: 'Cancelled', icon: 'x', ink: 'text-muted' },
  interrupted: { label: 'Interrupted', icon: 'alert', ink: 'text-warning-ink' },
}

export function RunStatusBadge({ status }: { status: RunStatus }) {
  const s = STATUS[status]
  return (
    <span className={`inline-flex items-center gap-1 text-sm font-medium ${s.ink}`}>
      <Icon name={s.icon} className={`h-4 w-4 ${status === 'running' ? 'animate-pulse' : ''}`} />
      {s.label}
    </span>
  )
}

export function Tag({ children, tone = 'neutral' }: { children: ReactNode; tone?: 'neutral' | 'good' | 'warning' }) {
  const styles = {
    neutral: 'bg-surface-2 text-muted',
    good: 'bg-good-wash text-good-ink',
    warning: 'bg-warning-wash text-warning-ink',
  }
  return (
    <span className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-xs font-medium ${styles[tone]}`}>
      {children}
    </span>
  )
}

export function ProgressBar({ value, max, label }: { value: number; max: number; label: string }) {
  const pct = max > 0 ? Math.min(100, (value / max) * 100) : 0
  return (
    <div
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={max}
      aria-valuenow={value}
      className="h-1.5 w-full overflow-hidden rounded-full bg-surface-2"
    >
      <div className="h-full rounded-full bg-[var(--series-1)] transition-[width]" style={{ width: `${pct}%` }} />
    </div>
  )
}

// ---- explanations ------------------------------------------------------------------

/**
 * A small ⓘ button that explains a term. The text shows on hover and on keyboard focus
 * (Escape hides it), and screen readers get it as the button's description.
 */
export function InfoTip({ label, children }: { label: string; children: ReactNode }) {
  const id = useId()
  return (
    <span className="group/tip relative inline-flex align-middle">
      <button
        type="button"
        aria-label={label}
        aria-describedby={id}
        onKeyDown={(e) => { if (e.key === 'Escape') e.currentTarget.blur() }}
        className="rounded-full text-muted hover:text-ink focus-visible:text-ink"
      >
        <Icon name="info" className="h-3.5 w-3.5" />
      </button>
      <span
        role="tooltip"
        id={id}
        className="pointer-events-none invisible absolute top-full left-1/2 z-30 mt-1.5 w-64 -translate-x-1/2 rounded-md bg-ink px-3 py-2 text-left text-xs leading-snug font-normal whitespace-normal text-paper opacity-0 shadow-lg transition-opacity group-hover/tip:visible group-hover/tip:opacity-100 group-focus-within/tip:visible group-focus-within/tip:opacity-100"
      >
        {children}
      </span>
    </span>
  )
}

