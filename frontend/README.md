# RAGBench dashboard

React 19 + TypeScript + Vite + Tailwind CSS 4 + Recharts + React Router. See the
[project README](../README.md) for setup and the [architecture](../docs/architecture.md) for how
it fits together.

```powershell
Copy-Item .env.example .env   # VITE_API_BASE_URL; only VITE_* values reach the browser
npm install
npm run dev                   # http://localhost:5173
npm test                      # Vitest
npm run lint                  # oxlint
npm run build                 # type-check + production build into dist/
```

* `src/api/`: the only code that talks to the backend (typed endpoint functions).
* `src/pages/`: one lazily loaded chunk per page.
* `src/test/fixtures/`: real API responses used by the page smoke test (`src/App.test.tsx`).
  Refresh them from a running backend when the API changes.
