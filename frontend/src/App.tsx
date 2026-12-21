import { lazy } from 'react'
import { BrowserRouter, Link, Route, Routes } from 'react-router'
import { AppLayout } from './layouts/AppLayout'

// Each page is its own chunk, so the first screen does not wait for every page (and for
// the charting library, which only the run and analytics pages use).
const AnalyticsPage = lazy(() => import('./pages/AnalyticsPage').then((m) => ({ default: m.AnalyticsPage })))
const DashboardPage = lazy(() => import('./pages/DashboardPage').then((m) => ({ default: m.DashboardPage })))
const DatasetDetailPage = lazy(() => import('./pages/DatasetDetailPage').then((m) => ({ default: m.DatasetDetailPage })))
const DatasetsPage = lazy(() => import('./pages/DatasetsPage').then((m) => ({ default: m.DatasetsPage })))
const DocumentDetailPage = lazy(() => import('./pages/DocumentDetailPage').then((m) => ({ default: m.DocumentDetailPage })))
const DocumentsPage = lazy(() => import('./pages/DocumentsPage').then((m) => ({ default: m.DocumentsPage })))
const ExperimentDetailPage = lazy(() => import('./pages/ExperimentDetailPage').then((m) => ({ default: m.ExperimentDetailPage })))
const ExperimentsPage = lazy(() => import('./pages/ExperimentsPage').then((m) => ({ default: m.ExperimentsPage })))
const TryPage = lazy(() => import('./pages/TryPage').then((m) => ({ default: m.TryPage })))
const RunDetailPage = lazy(() => import('./pages/RunDetailPage').then((m) => ({ default: m.RunDetailPage })))

function NotFound() {
  return (
    <div className="space-y-2">
      <h1 className="text-2xl font-semibold">Page not found</h1>
      <p className="text-muted">
        <Link to="/" className="text-link hover:underline">Go to the overview</Link>
      </p>
    </div>
  )
}

/** The route table, separate from the router so tests can render it in a MemoryRouter. */
export function AppRoutes() {
  return (
    <Routes>
      <Route element={<AppLayout />}>
        <Route index element={<DashboardPage />} />
        <Route path="documents" element={<DocumentsPage />} />
        <Route path="documents/:id" element={<DocumentDetailPage />} />
        <Route path="datasets" element={<DatasetsPage />} />
        <Route path="datasets/:id" element={<DatasetDetailPage />} />
        <Route path="experiments" element={<ExperimentsPage />} />
        <Route path="experiments/:id" element={<ExperimentDetailPage />} />
        <Route path="runs/:id" element={<RunDetailPage />} />
        <Route path="analytics" element={<AnalyticsPage />} />
        <Route path="try" element={<TryPage />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <AppRoutes />
    </BrowserRouter>
  )
}
