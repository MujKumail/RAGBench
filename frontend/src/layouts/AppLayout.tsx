import { Suspense } from 'react'
import { NavLink, Outlet, useLocation } from 'react-router'
import { Loading } from '../components/ui'
import { WorkflowTracker } from '../components/WorkflowTracker'

/** Ordered as the workflow: material, questions, runs, conclusions. "Try a question" sits
 * apart: it needs only a document, and shows what the pipeline does with one question. */
const NAV_ITEMS = [
  { to: '/', label: 'Home' },
  { to: '/documents', label: 'Documents' },
  { to: '/datasets', label: 'Datasets' },
  { to: '/experiments', label: 'Experiments' },
  { to: '/analytics', label: 'Results' },
]
const TOOL_ITEMS = [{ to: '/try', label: 'Try a question' }]

const navClass = ({ isActive }: { isActive: boolean }) =>
  `whitespace-nowrap rounded-md px-3 py-2 text-sm transition-colors ${
    isActive
      ? 'bg-nav-active font-medium text-nav-ink shadow-[inset_2px_0_0_var(--nav-ink)]'
      : 'text-nav-muted hover:bg-nav-active hover:text-nav-ink'
  }`

export function AppLayout() {
  const { pathname } = useLocation()
  return (
    <div className="min-h-screen md:flex">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-3 focus:top-3 focus:z-10 focus:rounded focus:bg-surface focus:px-3 focus:py-2"
      >
        Skip to content
      </a>
      <aside className="shrink-0 bg-nav text-nav-ink md:sticky md:top-0 md:h-screen md:w-56">
        <div className="flex items-baseline gap-2 px-5 pt-5 pb-4">
          <span className="text-lg font-semibold tracking-tight">RAGBench</span>
          <span className="text-xs text-nav-muted">evaluation lab</span>
        </div>
        <nav aria-label="Main" className="flex gap-1 overflow-x-auto px-3 pb-3 md:flex-col md:pb-0">
          {NAV_ITEMS.map((item) => (
            <NavLink key={item.to} to={item.to} end={item.to === '/'} className={navClass}>
              {item.label}
            </NavLink>
          ))}
          <span aria-hidden className="mx-1 w-px shrink-0 bg-nav-active md:mx-3 md:my-2 md:h-px md:w-auto" />
          {TOOL_ITEMS.map((item) => (
            <NavLink key={item.to} to={item.to} className={navClass}>
              {item.label}
            </NavLink>
          ))}
        </nav>
      </aside>
      <main id="main" className="min-w-0 flex-1 px-5 py-8 md:px-10 md:py-10">
        <div className="mx-auto max-w-[1200px]">
          {/* Home shows the full step guide; the workflow pages get the compact version. */}
          {pathname !== '/' && pathname !== '/try' && <WorkflowTracker />}
          <Suspense fallback={<Loading label="Loading page…" />}>
            <Outlet />
          </Suspense>
        </div>
      </main>
    </div>
  )
}
