"""AI-drafted evaluation questions, for a person to check.

The LLM reads one page and proposes question / answer / quote triples. Nothing it says is
trusted: every quote must be found exactly once in the stored page text (the same check as
for hand-written evidence), duplicates of existing questions are dropped, and every saved
question is marked unverified with a note saying it was drafted by a model. One LLM request
per call; an identical request is served from the LLM cache.
"""

import json
import re
from dataclasses import dataclass, field

from pydantic import BaseModel, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import AppError, InvalidInputError, NotFoundError
from app.evaluation.ground_truth import locate_quote
from app.generation.llm_cache import CachingLLMClient
from app.generation.llm_client import LLMClient, LLMNotConfiguredError, LLMResponseError
from app.generation.prompts import get_prompt
from app.models import Document, DocumentPage, Question
from app.schemas.dataset import EvidenceIn, QuestionIn
from app.services import dataset_service

PROMPT_VERSION = "v1"
MAX_PAGE_CHARS = 8000  # one page is usually 2-5k characters; this bounds the request size
MAX_EXISTING_LISTED = 40
MAX_DRAFTS = 5
MAX_COMPLETION_TOKENS = 3000  # room for the reasoning tokens of reasoning models
CATEGORIES = {"single_fact", "definition", "number", "list", "comparison"}

DRAFT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["questions"],
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["question", "reference_answer", "quote", "category"],
                "properties": {
                    "question": {"type": "string"},
                    "reference_answer": {"type": "string"},
                    "quote": {"type": "string"},
                    "category": {"type": "string"},
                },
            },
        }
    },
}


class _Draft(BaseModel):
    question: str
    reference_answer: str
    quote: str
    category: str


class _DraftOutput(BaseModel):
    questions: list[_Draft]


@dataclass
class DraftOutcome:
    added: list[Question] = field(default_factory=list)
    rejected: list[dict[str, str]] = field(default_factory=list)  # question, reason
    model: str = ""
    cached: bool = False
    page_truncated: bool = False


def _normalise(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())


def _next_key(taken: set[str], page_number: int) -> str:
    n = 1
    while f"ai_p{page_number}_{n}" in taken:
        n += 1
    key = f"ai_p{page_number}_{n}"
    taken.add(key)
    return key


def draft_questions(
    db: Session,
    llm: LLMClient,
    settings: Settings,
    *,
    dataset_id: int,
    document_id: int,
    page_number: int,
    count: int,
) -> DraftOutcome:
    dataset = dataset_service.get_dataset(db, dataset_id)
    dataset_service.require_unlocked(dataset)
    document = db.get(Document, document_id)
    if document is None:
        raise NotFoundError(f"Document {document_id} not found")
    page_text = db.scalar(
        select(DocumentPage.text).where(
            DocumentPage.document_id == document_id, DocumentPage.page_number == page_number
        )
    )
    if page_text is None:
        raise InvalidInputError(f"{document.filename} has no page {page_number}")
    if len(page_text.strip()) < 200:
        raise InvalidInputError(f"Page {page_number} has almost no text to write questions about")
    if not settings.groq_model:
        raise LLMNotConfiguredError("GROQ_MODEL is not set in the backend environment")

    existing = [q.question for q in dataset.questions]
    listed = "\n".join(f"- {q}" for q in existing[:MAX_EXISTING_LISTED]) or "(none yet)"
    prompt = get_prompt(PROMPT_VERSION, name="question_draft")
    completion = CachingLLMClient(llm, db).complete(
        prompt.render(
            page_number=str(page_number),
            page_text=page_text[:MAX_PAGE_CHARS],
            count=str(count),
            existing_questions=listed,
        ),
        model=settings.groq_model,
        temperature=0.0,
        max_completion_tokens=MAX_COMPLETION_TOKENS,
        reasoning_effort=settings.groq_reasoning_effort or None,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "question_drafts", "strict": True, "schema": DRAFT_SCHEMA},
        },
    )
    try:
        drafts = _DraftOutput.model_validate(json.loads(completion.text)).questions
    except (json.JSONDecodeError, ValidationError) as exc:
        raise LLMResponseError("The model's reply could not be read as questions; try again") from exc

    outcome = DraftOutcome(
        model=completion.model or settings.groq_model,
        cached=completion.cached,
        page_truncated=len(page_text) > MAX_PAGE_CHARS,
    )
    seen = {_normalise(q) for q in existing}
    taken = {q.question_key for q in dataset.questions}
    note = (
        f"Drafted by {outcome.model} from page {page_number} of {document.filename}. "
        "Check the question, answer and evidence against the PDF, and add any other passages "
        "that also answer it, before marking it verified."
    )
    for draft in drafts[:count]:
        text = draft.question.strip()
        if not text:
            continue
        if _normalise(text) in seen:
            outcome.rejected.append({"question": text, "reason": "Already in the dataset"})
            continue
        try:
            locate_quote(page_text, draft.quote)
        except ValueError as exc:
            outcome.rejected.append({"question": text, "reason": f"Its evidence quote failed the check: {exc}"})
            continue
        category = draft.category.strip() if draft.category.strip() in CATEGORIES else ""
        try:
            question = dataset_service.add_question(db, dataset.id, QuestionIn(
                question_key=_next_key(taken, page_number),
                question=text,
                reference_answer=draft.reference_answer.strip(),
                answerable=True,
                category=category,
                verified=False,
                notes=note,
                evidence=[EvidenceIn(document_id=document_id, page_number=page_number, quote=draft.quote)],
            ))
        except (AppError, ValidationError) as exc:
            reason = exc.message if isinstance(exc, AppError) else "It did not pass validation"
            outcome.rejected.append({"question": text, "reason": reason})
            continue
        seen.add(_normalise(text))
        outcome.added.append(question)
    return outcome
