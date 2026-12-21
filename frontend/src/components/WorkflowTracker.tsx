import { Link, useLocation } from 'react-router'
import { buildSteps, currentStep, type StepState, type WorkflowStep } from '../lib/workflow'
import { useWorkflow } from '../hooks/useWorkflow'
import { ButtonLink, Icon } from './ui'

/** The step's marker: a tick when done, its number otherwise. Shared with the Home page. */
export function StepMarker({ step, size = 'sm' }: { step: WorkflowStep; size?: 'sm' | 'lg' }) {
  const dims = size === 'lg' ? 'h-8 w-8 text-sm' : 'h-5 w-5 text-[0.6875rem]'
  const look: Record<StepState, string> = {
    done: 'bg-good-wash text-good-ink',
    current: 'bg-primary text-primary-ink',
    upcoming: 'border border-rule-strong text-muted',
  }
  return (
    <span
      aria-hidden
      className={`inline-flex shrink-0 items-center justify-center rounded-full font-semibold tabular ${dims} ${look[step.state]}`}
    >
      {step.state === 'done' ? <Icon name="check" className={size === 'lg' ? 'h-4 w-4' : 'h-3 w-3'} /> : step.number}
    </span>
  )
}

const STATE_TEXT: Record<StepState, string> = { done: 'done', current: 'current step', upcoming: 'not started' }

/** A compact "where am I, what's next" bar shown above every page except Home. */
export function WorkflowTracker() {
  const { pathname } = useLocation()
  const { data } = useWorkflow()
  if (!data) return null

  const steps = buildSteps(data)
  const next = currentStep(steps)
  const nextPath = next.action.to.split('?')[0]
  const alreadyThere = pathname === nextPath

  return (
    <nav aria-label="Workflow progress" className="mb-8 flex flex-wrap items-center justify-between gap-x-6 gap-y-3 border-b border-rule pb-4">
      <ol className="hidden flex-wrap items-center gap-x-1 gap-y-2 text-sm lg:flex">
        {steps.map((step, i) => (
          <li key={step.key} className="flex items-center gap-1">
            <Link
              to={step.action.to}
              aria-current={step.state === 'current' ? 'step' : undefined}
              className={`inline-flex items-center gap-1.5 rounded-md px-1.5 py-1 hover:bg-surface-2 ${
                step.state === 'current' ? 'font-semibold text-ink' : 'text-muted'
              }`}
            >
              <StepMarker step={step} />
              {step.title}
              <span className="sr-only">({STATE_TEXT[step.state]})</span>
            </Link>
            {i < steps.length - 1 && <span aria-hidden className="h-px w-5 bg-rule-strong" />}
          </li>
        ))}
      </ol>
      <p className="text-sm text-muted lg:hidden">
        Step {next.number} of {steps.length}: <span className="font-semibold text-ink">{next.title}</span>
      </p>
      {alreadyThere ? (
        <p className="text-sm text-muted">
          Next: <span className="text-ink">{next.action.label.toLowerCase()} on this page</span>
        </p>
      ) : (
        <ButtonLink to={next.action.to} variant="primary">
          Next: {next.action.label}
        </ButtonLink>
      )}
    </nav>
  )
}
