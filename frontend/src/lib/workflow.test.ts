import { describe, expect, it } from 'vitest'
import type { WorkflowStatus } from '../api/types'
import { buildSteps, currentStep } from './workflow'

const EMPTY: WorkflowStatus = {
  documents: 0, pages: 0, datasets: 0, questions: 0, verified_questions: 0, experiments: 0,
  runs: 0, active_runs: 0, completed_runs: 0, latest_experiment_id: null,
  compare_experiment_id: null, compare_run_ids: [], llm_configured: false, sample_loaded: false,
}
const status = (changes: Partial<WorkflowStatus>) => ({ ...EMPTY, ...changes })
const states = (s: WorkflowStatus) => buildSteps(s).map((step) => step.state)

describe('buildSteps', () => {
  it('starts a new installation at step 1 with an upload action', () => {
    const steps = buildSteps(EMPTY)
    expect(steps.map((s) => s.number)).toEqual([1, 2, 3, 4, 5])
    expect(states(EMPTY)).toEqual(['current', 'upcoming', 'upcoming', 'upcoming', 'upcoming'])
    expect(currentStep(steps).action).toEqual({ label: 'Upload a PDF', to: '/documents' })
  })

  it('asks for checking when questions exist but none is verified', () => {
    const s = status({ documents: 1, pages: 19, datasets: 1, questions: 15 })
    const step = currentStep(buildSteps(s))
    expect(step.key).toBe('questions')
    expect(step.status).toBe('15 questions written, none checked against the PDF yet')
    expect(step.action.label).toBe('Check your questions')
  })

  it('moves on once a question is verified, and links runs to the latest experiment', () => {
    const s = status({ documents: 1, pages: 19, datasets: 1, questions: 15, verified_questions: 15,
      experiments: 1, latest_experiment_id: 7 })
    expect(states(s)).toEqual(['done', 'done', 'done', 'current', 'upcoming'])
    expect(currentStep(buildSteps(s)).action).toEqual({ label: 'Start a run', to: '/experiments/7' })
  })

  it('shows runs in progress and asks for a second run before there is anything to compare', () => {
    const s = status({ documents: 1, verified_questions: 1, questions: 1, experiments: 1,
      latest_experiment_id: 2, runs: 2, active_runs: 1, completed_runs: 1 })
    const steps = buildSteps(s)
    expect(steps[3].status).toBe('1 run in progress, 1 finished')
    expect(steps[3].action.label).toBe('Watch progress')
    expect(currentStep(steps).key).toBe('result')
    expect(currentStep(steps).action).toEqual({ label: 'Start another run', to: '/experiments/2' })
  })

  it('links the last step straight to a comparison of the runs', () => {
    const s = status({ documents: 1, verified_questions: 3, questions: 3, experiments: 2,
      latest_experiment_id: 4, runs: 3, completed_runs: 3, compare_experiment_id: 4, compare_run_ids: [18, 29, 30] })
    expect(states(s)).toEqual(['done', 'done', 'done', 'done', 'current'])
    expect(currentStep(buildSteps(s)).action).toEqual({
      label: 'See the result', to: '/analytics?experiment=4&runs=18,29,30',
    })
  })

  it('points at the earliest unfinished step even when later ones are done', () => {
    // e.g. experiments were run on questions that were later edited and are unverified again
    const s = status({ documents: 1, questions: 4, experiments: 1, completed_runs: 2, runs: 2 })
    expect(states(s)).toEqual(['done', 'current', 'done', 'done', 'upcoming'])
  })
})
