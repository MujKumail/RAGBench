from pydantic import BaseModel, ConfigDict


class WorkflowStatusOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    documents: int
    pages: int
    datasets: int
    questions: int
    verified_questions: int
    experiments: int
    runs: int
    active_runs: int
    completed_runs: int
    latest_experiment_id: int | None
    compare_experiment_id: int | None
    compare_run_ids: list[int]
    llm_configured: bool
    sample_loaded: bool


class SampleOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    title: str
    document_id: int
    dataset_id: int
    document_created: bool
    dataset_created: bool
