/**
 * The five-step workflow, worked out from the server's counts (GET /workflow).
 * Pure functions, so the Home page and the step tracker always agree.
 */
import type { WorkflowStatus } from '../api/types'

export type StepState = 'done' | 'current' | 'upcoming'

export interface WorkflowStep {
  key: 'document' | 'questions' | 'experiment' | 'run' | 'result'
  number: number
  title: string
  /** What the step is for, in one or two plain sentences. */
  explanation: string
  state: StepState
  /** Where things stand for this step, e.g. "12 of 15 questions checked". */
  status: string
  /** The button that moves the user forward from this step. */
  action: { label: string; to: string }
}

const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`

export function buildSteps(s: WorkflowStatus): WorkflowStep[] {
  const experimentPage = s.latest_experiment_id ? `/experiments/${s.latest_experiment_id}` : '/experiments'
  const resultPage =
    s.compare_experiment_id !== null
      ? `/analytics?experiment=${s.compare_experiment_id}&runs=${s.compare_run_ids.join(',')}`
      : '/analytics'

  const done = {
    document: s.documents > 0,
    questions: s.verified_questions > 0,
    experiment: s.experiments > 0,
    run: s.completed_runs > 0,
    result: false, // reading the result is where the workflow leads; it is never "done"
  }

  const steps: Omit<WorkflowStep, 'number' | 'state'>[] = [
    {
      key: 'document',
      title: 'Add a document',
      explanation: 'Upload the PDF that your RAG system should answer questions from.',
      status: done.document
        ? `${plural(s.documents, 'document')}, ${plural(s.pages, 'page')}`
        : 'No document yet',
      action: { label: done.document ? 'See documents' : 'Upload a PDF', to: '/documents' },
    },
    {
      key: 'questions',
      title: 'Write questions',
      explanation:
        'Write questions about the document and paste the exact sentence that answers each one. ' +
        'This answer key is what every test is scored against.',
      status:
        s.questions === 0
          ? 'No questions yet'
          : s.verified_questions === 0
            ? `${plural(s.questions, 'question')} written, none checked against the PDF yet`
            : `${s.verified_questions} of ${plural(s.questions, 'question')} checked`,
      action: {
        label: s.questions === 0 ? 'Write questions' : done.questions ? 'See questions' : 'Check your questions',
        to: '/datasets',
      },
    },
    {
      key: 'experiment',
      title: 'Set up an experiment',
      explanation:
        'Pick a question set. An experiment holds the settings you want to compare, ' +
        'such as with and without reranking.',
      status: done.experiment ? plural(s.experiments, 'experiment') : 'No experiment yet',
      action: { label: done.experiment ? 'See experiments' : 'Set up an experiment', to: '/experiments' },
    },
    {
      key: 'run',
      title: 'Run it',
      explanation:
        'RAGBench asks every question with each setting and scores what comes back. ' +
        'Retrieval-only runs are free; runs that also write answers use the LLM.',
      status:
        s.active_runs > 0
          ? `${plural(s.active_runs, 'run')} in progress, ${s.completed_runs} finished`
          : done.run
            ? `${plural(s.completed_runs, 'run')} finished`
            : 'Nothing run yet',
      action: { label: s.active_runs > 0 ? 'Watch progress' : 'Start a run', to: experimentPage },
    },
    {
      key: 'result',
      title: 'Read the result',
      explanation: 'See which setting did better, and whether the difference is real or could be chance.',
      status:
        s.compare_experiment_id !== null
          ? 'Ready to compare'
          : s.completed_runs > 0
            ? 'Run a second setting to have something to compare'
            : 'Waiting for finished runs',
      action:
        s.compare_experiment_id !== null
          ? { label: 'See the result', to: resultPage }
          : { label: 'Start another run', to: experimentPage },
    },
  ]

  // The current step is the first one not done; the last step is current once all others are.
  const firstOpen = steps.findIndex((step) => !done[step.key])
  return steps.map((step, i) => ({
    ...step,
    number: i + 1,
    state: done[step.key] ? 'done' : i === firstOpen ? 'current' : 'upcoming',
  }))
}

export const currentStep = (steps: WorkflowStep[]) => steps.find((s) => s.state === 'current') ?? steps[steps.length - 1]
