/**
 * Every backend call the UI makes, typed. Components import these functions and never
 * build URLs or call axios themselves.
 */
import { apiClient } from './client'
import type {
  Comparison,
  Dataset,
  DatasetSummary,
  DocumentInfo,
  DraftResult,
  Experiment,
  ExperimentSummary,
  IndexInfo,
  ModelCatalog,
  PageText,
  PromptInfo,
  Question,
  QuestionIn,
  Run,
  RunConfigIn,
  RunResult,
  SampleResult,
  SweepFactor,
  Trace,
  TraceRequest,
  WorkflowStatus,
} from './types'

/** Model loading, indexing and PDF parsing can take a while on CPU. */
const SLOW = { timeout: 180_000 }

const get = async <T>(url: string, params?: object): Promise<T> =>
  (await apiClient.get<T>(url, { params })).data

// ---- documents ---------------------------------------------------------------------

export const listDocuments = () => get<DocumentInfo[]>('/documents')
export const getDocument = (id: number) => get<DocumentInfo>(`/documents/${id}`)
export const getPages = (id: number) => get<PageText[]>(`/documents/${id}/pages`)

export async function uploadDocument(file: File, chunkSize: number, chunkOverlap: number) {
  const form = new FormData()
  form.append('file', file)
  const response = await apiClient.post<DocumentInfo>('/documents/upload', form, {
    ...SLOW,
    params: { chunk_size: chunkSize, chunk_overlap: chunkOverlap },
  })
  return response.data
}

export const deleteDocument = (id: number) => apiClient.delete(`/documents/${id}`)

export const createChunkSet = async (id: number, chunk_size: number, chunk_overlap: number) =>
  (await apiClient.post(`/documents/${id}/chunk-sets`, { chunk_size, chunk_overlap }, SLOW)).data

// ---- models, indexes, prompts ------------------------------------------------------

export const getModels = () => get<ModelCatalog>('/models')
export const listPrompts = () => get<PromptInfo[]>('/prompts')
export const listIndexes = (documentId?: number) =>
  get<IndexInfo[]>('/indexes', documentId ? { document_id: documentId } : undefined)

export const buildIndex = async (body: {
  document_id: number
  embedding_model: string
  chunk_size: number
  chunk_overlap: number
}) => (await apiClient.post<IndexInfo>('/indexes', body, SLOW)).data

// ---- datasets ----------------------------------------------------------------------

export const listDatasets = () => get<DatasetSummary[]>('/datasets')
export const getDataset = (id: number) => get<Dataset>(`/datasets/${id}`)

export const createDataset = async (name: string, description: string) =>
  (await apiClient.post<Dataset>('/datasets', { name, description })).data

/** The import body is the export JSON file, passed through as parsed. */
export const importDataset = async (body: unknown) =>
  (await apiClient.post<Dataset>('/datasets/import', body, SLOW)).data

export const exportDataset = (id: number) => get<unknown>(`/datasets/${id}/export`)
export const newDatasetVersion = async (id: number) =>
  (await apiClient.post<Dataset>(`/datasets/${id}/versions`)).data
export const deleteDataset = (id: number) => apiClient.delete(`/datasets/${id}`)

export const addQuestion = async (datasetId: number, body: QuestionIn) =>
  (await apiClient.post<Question>(`/datasets/${datasetId}/questions`, body)).data
export const updateQuestion = async (questionId: number, body: QuestionIn) =>
  (await apiClient.put<Question>(`/questions/${questionId}`, body)).data
/** The LLM drafts up to 5 questions from one page; they are saved unverified. One LLM request. */
export const draftQuestions = async (datasetId: number, body: { document_id: number; page_number: number; count: number }) =>
  (await apiClient.post<DraftResult>(`/datasets/${datasetId}/draft-questions`, body, SLOW)).data
export const deleteQuestion = (questionId: number) => apiClient.delete(`/questions/${questionId}`)

// ---- experiments -------------------------------------------------------------------

export const listExperiments = () => get<ExperimentSummary[]>('/experiments')
export const getExperiment = (id: number) => get<Experiment>(`/experiments/${id}`)

export const createExperiment = async (body: {
  name: string
  description: string
  dataset_id: number
}) => (await apiClient.post<Experiment>('/experiments', body)).data

export const deleteExperiment = (id: number) => apiClient.delete(`/experiments/${id}`)

export const createRun = async (experimentId: number, label: string, config: RunConfigIn) =>
  (await apiClient.post<Run>(`/experiments/${experimentId}/runs`, { label, config }, SLOW)).data

export const createSweep = async (experimentId: number, base: RunConfigIn, factors: SweepFactor[]) =>
  (await apiClient.post<Run[]>(`/experiments/${experimentId}/sweep`, { base, factors }, SLOW)).data

export const getRun = (id: number) => get<Run>(`/runs/${id}`)
export const getRunResults = (id: number) => get<RunResult[]>(`/runs/${id}/results`)
export const cancelRun = async (id: number) => (await apiClient.post<Run>(`/runs/${id}/cancel`)).data
export const resumeRun = async (id: number) => (await apiClient.post<Run>(`/runs/${id}/resume`)).data

/** Repeated query parameter (run_ids=1&run_ids=2), as FastAPI expects for lists. */
export const compareRuns = async (runIds: number[]) => {
  const params = new URLSearchParams()
  runIds.forEach((id) => params.append('run_ids', String(id)))
  return (await apiClient.get<Comparison>(`/runs/compare?${params.toString()}`)).data
}

/** A plain link for downloads (the browser handles the CSV file). */
export const runResultsCsvUrl = (id: number) => `${apiClient.defaults.baseURL}/runs/${id}/results.csv`

// ---- guidance -----------------------------------------------------------------------

export const getWorkflow = () => get<WorkflowStatus>('/workflow')

/** Downloads the sample paper on the server, so it can take a while. */
export const loadSample = async () => (await apiClient.post<SampleResult>('/sample', null, SLOW)).data

// ---- step by step --------------------------------------------------------------------

/** One question through every pipeline stage. Up to 2 LLM requests (saved answers are reused). */
export const traceQuestion = async (body: TraceRequest) =>
  (await apiClient.post<Trace>('/rag/trace', body, SLOW)).data
