from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator

EXPORT_FORMAT_VERSION = 1
_KEY_PATTERN = r"^[A-Za-z0-9_.\-]{1,50}$"
_SHA256 = r"^[0-9a-f]{64}$"


class EvidenceIn(BaseModel):
    """One evidence passage. Give document_id (API) or document_sha256 (import/export)."""

    document_id: int | None = None
    document_sha256: str | None = Field(None, pattern=_SHA256)
    page_number: int = Field(ge=1)
    quote: str = Field(min_length=1, max_length=5000)

    @model_validator(mode="after")
    def one_document_reference(self) -> "EvidenceIn":
        if (self.document_id is None) == (self.document_sha256 is None):
            raise ValueError("Give exactly one of document_id or document_sha256")
        return self


class QuestionIn(BaseModel):
    question_key: str = Field(pattern=_KEY_PATTERN)
    question: str = Field(min_length=1, max_length=2000)
    reference_answer: str = Field("", max_length=5000)
    answerable: bool = True
    category: str = Field("", max_length=50)
    verified: bool = False
    notes: str = Field("", max_length=2000)
    evidence: list[EvidenceIn] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def unanswerable_has_no_evidence(self) -> "QuestionIn":
        if not self.answerable and self.evidence:
            raise ValueError("An unanswerable question cannot have evidence passages")
        return self


class DatasetCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = Field("", max_length=5000)


class DatasetImport(DatasetCreate):
    format_version: int = EXPORT_FORMAT_VERSION
    questions: list[QuestionIn] = Field(max_length=1000)

    @model_validator(mode="after")
    def supported_format_and_unique_keys(self) -> "DatasetImport":
        if self.format_version != EXPORT_FORMAT_VERSION:
            raise ValueError(f"Unsupported format_version {self.format_version}")
        keys = [q.question_key for q in self.questions]
        if len(keys) != len(set(keys)):
            raise ValueError("question_key values must be unique")
        return self


class EvidenceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    document_id: int
    page_number: int
    quote: str
    start_char: int
    end_char: int


class QuestionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    question_key: str
    question: str
    reference_answer: str
    answerable: bool
    category: str
    verified: bool
    notes: str
    evidence: list[EvidenceOut]


class DatasetSummaryOut(BaseModel):
    id: int
    name: str
    version: int
    description: str
    locked: bool
    created_at: datetime
    question_count: int
    verified_count: int


class DatasetOut(DatasetSummaryOut):
    questions: list[QuestionOut]


class EvidenceExport(BaseModel):
    document_sha256: str
    filename: str
    page_number: int
    quote: str


class QuestionExport(BaseModel):
    question_key: str
    question: str
    reference_answer: str
    answerable: bool
    category: str
    verified: bool
    notes: str
    evidence: list[EvidenceExport]


class DatasetExport(BaseModel):
    format_version: int = EXPORT_FORMAT_VERSION
    name: str
    version: int
    description: str
    exported_at: datetime
    questions: list[QuestionExport]


class RelevantChunksOut(BaseModel):
    question_key: str
    answerable: bool
    relevant_chunk_ids: list[str]
    # Per evidence passage, in order; an empty list means no chunk covers that passage.
    relevant_chunk_ids_by_passage: list[list[str]]


class DraftRequest(BaseModel):
    """Ask the LLM to draft questions from one page (saved unverified)."""

    document_id: int
    page_number: int = Field(ge=1)
    count: int = Field(3, ge=1, le=5)


class DraftRejected(BaseModel):
    question: str
    reason: str


class DraftResponse(BaseModel):
    added: list[QuestionOut]
    rejected: list[DraftRejected]
    model: str
    cached: bool  # served from the LLM cache: no request was sent
    page_truncated: bool
