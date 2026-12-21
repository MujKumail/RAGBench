/**
 * Types mirroring the backend's response/request schemas (backend/app/schemas).
 * Keep in sync with the OpenAPI schema at http://localhost:8000/docs.
 */

// ---- documents & retrieval ---------------------------------------------------------

export interface ChunkSet {
  id: number
  strategy: string
  chunk_size: number
  chunk_overlap: number
  chunk_count: number
  created_at: string
}

export interface DocumentInfo {
  id: number
  filename: string
  file_size_bytes: number
  page_count: number
  empty_page_count: number
  created_at: string
  chunk_sets: ChunkSet[]
}

export interface PageText {
  page_number: number
  char_count: number
  is_empty: boolean
  text: string
}

export interface IndexInfo {
  id: number
  document_id: number
  chunk_set_id: number
  chunk_size: number
  chunk_overlap: number
  embedding_model: string
  model_revision: string
  dimension: number
  num_vectors: number
  build_seconds: number
  built_at: string
  built_now?: boolean
}

export interface EmbeddingModel {
  key: string
  hf_name: string
  revision: string
  dimension: number
  max_seq_length: number
  query_prefix: string
}

export interface RerankerModel {
  key: string
  hf_name: string
  revision: string
}

export interface ModelCatalog {
  embedding_models: EmbeddingModel[]
  reranker_models: RerankerModel[]
  default_reranker_model: string
}

export interface PromptInfo {
  version: string
  description: string
  sha256: string
  system: string
  user: string
}

// ---- datasets ----------------------------------------------------------------------

export interface Evidence {
  id: number
  document_id: number
  page_number: number
  quote: string
  start_char: number
  end_char: number
}

export interface Question {
  id: number
  dataset_id: number
  question_key: string
  question: string
  reference_answer: string
  answerable: boolean
  category: string
  verified: boolean
  notes: string
  evidence: Evidence[]
}

export interface DatasetSummary {
  id: number
  name: string
  version: number
  description: string
  locked: boolean
  created_at: string
  question_count: number
  verified_count: number
}

export interface Dataset extends DatasetSummary {
  questions: Question[]
}

export interface EvidenceIn {
  document_id?: number | null
  document_sha256?: string | null
  page_number: number
  quote: string
}

export interface QuestionIn {
  question_key: string
  question: string
  reference_answer?: string
  answerable?: boolean
  category?: string
  verified?: boolean
  notes?: string
  evidence?: EvidenceIn[]
}

// ---- experiments -------------------------------------------------------------------

export type RunMode = 'retrieval' | 'full'
export type RunStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled' | 'interrupted'

/** A run as requested; omitted values use the server's defaults. */
export interface RunConfigIn {
  mode?: RunMode
  chunk_size?: number
  chunk_overlap?: number
  document_ids?: number[] | null
  embedding_model?: string
  top_k?: number
  rerank?: boolean
  reranker_model?: string | null
  candidate_k?: number | null
  verified_only?: boolean
  question_keys?: string[] | null
  llm_model?: string | null
  prompt_version?: string | null
  temperature?: number | null
  max_completion_tokens?: number | null
  seed?: number | null
  reasoning_effort?: 'low' | 'medium' | 'high' | null
  judge_model?: string | null
  judge_prompt_version?: string | null
  use_cache?: boolean
}

export interface MetricStat {
  mean: number | null
  n: number
}

export interface RunSummary {
  questions: number
  errors: number
  unverified_questions: number
  metrics: Record<string, MetricStat>
  pre_rerank_metrics?: Record<string, MetricStat>
  mean_retrieval_ms: number | null
  partial?: boolean
  abstention?: Record<string, MetricStat>
  judge_errors?: number
  llm?: {
    generation_calls: number
    judge_calls: number
    cache_hits: number
    prompt_tokens: number
    completion_tokens: number
    mean_generation_latency_ms: number | null
  }
}

export interface RunEnvironment {
  dataset: { id: number; name: string; version: number }
  embedding_model: { hf_name: string; revision: string }
  reranker_model: { hf_name: string; revision: string } | null
  prompts: Record<string, { version: string; sha256: string }> | null
  python: string
  packages: Record<string, string | null>
  estimated_max_llm_calls: number
  warnings: string[]
}

/** The stored, fully resolved configuration (every value explicit). */
export type RunConfig = Required<Omit<RunConfigIn, 'document_ids' | 'question_keys'>> & {
  document_ids: number[]
  question_keys: string[] | null
  chunking_strategy: string
  candidate_k: number
}

export interface Run {
  id: number
  experiment_id: number
  label: string
  mode: RunMode
  status: RunStatus
  error: string | null
  cancel_requested: boolean
  total_questions: number
  completed_questions: number
  config: RunConfig
  config_hash: string
  environment: RunEnvironment
  summary: RunSummary | null
  created_at: string
  started_at: string | null
  finished_at: string | null
}

export interface ExperimentSummary {
  id: number
  name: string
  description: string
  dataset_id: number
  dataset_name: string
  dataset_version: number
  run_count: number
  created_at: string
}

export interface Experiment extends ExperimentSummary {
  runs: Run[]
}

export interface JudgeDetails {
  claims: { claim: string; supported: boolean; sources: string[] }[]
  context_judgements: { source: string; relevant: boolean }[]
  reasoning: string
  error: string | null
  model: string
  prompt_version: string
  cached?: boolean
}

export interface RunResult {
  id: number
  run_id: number
  question_id: number
  question_key: string
  answerable: boolean
  verified: boolean
  retrieved_chunk_ids: string[]
  relevant_chunk_ids: string[]
  precision_at_k: number | null
  recall_at_k: number | null
  evidence_recall_at_k: number | null
  reciprocal_rank: number | null
  pre_rerank_scores: Record<string, number | null> | null
  retrieval_ms: number | null
  answer: string | null
  abstained: boolean | null
  abstention_correct: boolean | null
  generation: Record<string, unknown> | null
  faithfulness: number | null
  answer_relevance: number | null
  context_relevance: number | null
  answer_correctness: number | null
  judge: JudgeDetails | null
  error: string | null
}

export interface SweepFactor {
  name: string
  levels: Partial<RunConfigIn>[]
}

export interface PairedComparison {
  run_id: number
  n_pairs: number
  mean_difference: number | null
  ci_low: number | null
  ci_high: number | null
  wins: number
  losses: number
  ties: number
}

export interface MetricComparison {
  metric: string
  runs: { run_id: number; mean: number | null; n: number }[]
  vs_baseline: PairedComparison[]
}

export interface Comparison {
  baseline_run_id: number
  runs: { id: number; label: string; mode: RunMode; config: RunConfig }[]
  varied_settings: Record<string, unknown[]>
  warnings: string[]
  metrics: MetricComparison[]
  questions: {
    question_id: number
    question_key: string
    values: Record<string, Record<string, number | null>>
  }[]
}

/** Where the user stands in the five-step workflow (GET /workflow). */
export interface WorkflowStatus {
  documents: number
  pages: number
  datasets: number
  questions: number
  verified_questions: number
  experiments: number
  runs: number
  active_runs: number
  completed_runs: number
  latest_experiment_id: number | null
  compare_experiment_id: number | null
  compare_run_ids: number[]
  /** Whether an LLM key is configured on the server. The key itself is never sent. */
  llm_configured: boolean
  sample_loaded: boolean
}

export interface SampleResult {
  title: string
  document_id: number
  dataset_id: number
  document_created: boolean
  dataset_created: boolean
}

// ---- step-by-step trace (POST /rag/trace) -------------------------------------------

export interface TraceRequest {
  question?: string
  question_id?: number | null
  document_ids?: number[]
  chunk_size?: number
  chunk_overlap?: number
  embedding_model?: string
  top_k?: number
  rerank?: boolean
  reranker_model?: string | null
  candidate_k?: number | null
  generate?: boolean
  grade?: boolean
  use_cache?: boolean
  llm_model?: string | null
  prompt_version?: string | null
  reasoning_effort?: 'low' | 'medium' | 'high' | null
  judge_model?: string | null
  judge_prompt_version?: string | null
}

export interface TraceChunk {
  chunk_id: string
  document_id: number
  filename: string
  page_number: number
  content: string
  similarity: number
  /** Position in the similarity search (1 = most similar). */
  search_rank: number
  rerank_score: number | null
  /** Position among the chunks given to the model; null when left out. */
  final_rank: number | null
  /** Whether the chunk holds answer evidence; null when the question has no answer key. */
  relevant: boolean | null
}

export interface Trace {
  question: string
  split: {
    documents: { id: number; filename: string; page_count: number; chunk_count: number }[]
    chunk_size: number
    chunk_overlap: number
    chunk_count: number
    indexes_built: number
    embedding_model: string
    dimensions: number
  }
  search: {
    embedding_model: string
    candidate_k: number
    top_k: number
    embed_ms: number
    search_ms: number
    candidates: TraceChunk[]
  }
  rerank: { reranker_model: string; rerank_ms: number | null } | null
  answer_key: {
    question_id: number
    question_key: string
    answerable: boolean
    verified: boolean
    reference_answer: string
    evidence: { page_number: number; quote: string; relevant_chunk_ids: string[] }[]
    relevant_chunk_ids: string[]
    scores: Record<string, number | null>
  } | null
  prompt: {
    version: string
    sha256: string
    messages: { role: string; content: string }[]
    sources: { number: number; label: string; chunk_id: string; filename: string; page_number: number }[]
    context_truncated: boolean
  } | null
  answer: {
    llm_called: boolean
    text: string
    insufficient_context: boolean
    cited_numbers: number[]
    invalid_citation_numbers: number[]
    /** How the answer cites sources, e.g. "S{n}". */
    source_label: string
    model: string
    latency_ms: number | null
    cached: boolean
    prompt_tokens: number | null
    completion_tokens: number | null
  } | null
  grade: {
    faithfulness: number | null
    answer_relevance: number | null
    context_relevance: number | null
    answer_correctness: number | null
    claims: { claim: string; supported: boolean; sources: string[] }[]
    context_judgements: { source: string; relevant: boolean }[]
    reasoning: string
    error: string | null
    model: string
    cached: boolean
  } | null
  /** Requests actually sent to the LLM provider; saved answers that were reused are not counted. */
  llm_requests: number
  notes: string[]
  total_ms: number
}

/** POST /datasets/{id}/draft-questions: questions an LLM drafted from one page, saved unverified. */
export interface DraftResult {
  added: Question[]
  rejected: { question: string; reason: string }[]
  model: string
  /** Served from the LLM cache: no request was sent. */
  cached: boolean
  page_truncated: boolean
}
