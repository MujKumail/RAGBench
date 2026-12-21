import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// Standalone (not merged with vite.config.ts): merging the app config made Vitest 5.1 load
// its runtime twice, so hooks in the setup file failed with "failed to find the current suite".
export default defineConfig({
  plugins: [react()],
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    include: ['src/**/*.test.{ts,tsx}'],
    restoreMocks: true,
    coverage: {
      provider: 'v8',
      include: ['src/**/*.{ts,tsx}'],
      exclude: ['src/**/*.test.*', 'src/test/**', 'src/main.tsx', 'src/api/types.ts'],
    },
  },
})
