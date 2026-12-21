"""The sample project: one research paper plus its checked question set, loaded in one step.

New users get real material to explore without preparing their own. The paper is fetched
from a fixed arXiv URL and accepted only if its SHA-256 matches the copy the question set
was written against, because evidence passages are tied to that exact text. Nothing here
takes a URL or path from the client.

Loading is idempotent: an existing copy of the paper or of the question set is reused.
"""

import hashlib
import json
import logging
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import SampleUnavailableError
from app.models import Dataset, Document
from app.schemas.dataset import DatasetImport
from app.services import dataset_service, document_service
from app.services.storage import DocumentStorage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SampleProject:
    title: str
    pdf_url: str
    pdf_sha256: str
    pdf_filename: str
    dataset_file: str


SAMPLE = SampleProject(
    title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al. 2020)",
    pdf_url="https://arxiv.org/pdf/2005.11401v4",
    pdf_sha256="23e3249e9a1e75418d82efecab0ea8c4d033b89c93742f63208d47ce01f21233",
    pdf_filename="rag_paper.pdf",
    dataset_file="rag_paper_v2.json",
)

DOWNLOAD_TIMEOUT_SECONDS = 60

Fetcher = Callable[[str, int], bytes]


@dataclass(frozen=True)
class SampleResult:
    document_id: int
    dataset_id: int
    document_created: bool
    dataset_created: bool


def download(url: str, max_bytes: int) -> bytes:
    """Fetch url, refusing anything larger than max_bytes."""
    request = urllib.request.Request(url, headers={"User-Agent": "RAGBench sample loader"})
    try:
        with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            data = response.read(max_bytes + 1)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.warning("Sample download failed: %s", exc)
        raise SampleUnavailableError(
            "Could not download the sample paper from arXiv. Check the internet connection "
            "and try again, or upload the PDF yourself."
        ) from exc
    if len(data) > max_bytes:
        raise SampleUnavailableError("The sample paper is larger than the upload limit")
    return data


def is_sample_loaded(db: Session) -> bool:
    return db.scalar(select(Document.id).where(Document.file_hash == SAMPLE.pdf_sha256)) is not None


def _read_dataset_file(datasets_dir: Path) -> DatasetImport:
    path = datasets_dir / SAMPLE.dataset_file
    try:
        return DatasetImport.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, ValidationError) as exc:
        logger.error("Sample dataset file %s is missing or invalid: %s", path, exc)
        raise SampleUnavailableError("The sample question set is missing from this installation") from exc


def _content(questions: list) -> list[tuple]:
    """What makes two question sets the same, whatever their ids, versions or dates."""
    return [
        (
            q.question_key, q.question, q.reference_answer, q.answerable, q.category, q.verified,
            q.notes, [(e.document_sha256, e.page_number, e.quote) for e in q.evidence],
        )
        for q in questions
    ]


def _find_matching_dataset(db: Session, wanted: DatasetImport) -> int | None:
    """The newest dataset version whose questions are exactly the sample's, if any."""
    ids = db.scalars(
        select(Dataset.id).where(Dataset.name == wanted.name.strip()).order_by(Dataset.version.desc())
    ).all()
    target = _content(wanted.questions)
    for dataset_id in ids:
        if _content(dataset_service.export_dataset(db, dataset_id).questions) == target:
            return dataset_id
    return None


def load_sample(
    db: Session, storage: DocumentStorage, settings: Settings, fetch: Fetcher = download
) -> SampleResult:
    questions = _read_dataset_file(settings.datasets_dir)

    document = db.scalar(select(Document).where(Document.file_hash == SAMPLE.pdf_sha256))
    document_created = document is None
    if document is None:
        data = fetch(SAMPLE.pdf_url, settings.max_upload_bytes)
        if hashlib.sha256(data).hexdigest() != SAMPLE.pdf_sha256:
            raise SampleUnavailableError(
                "arXiv returned a different version of the sample paper, so the question set "
                "would not match it. Nothing was loaded."
            )
        config = document_service.make_chunking_config(
            settings.default_chunk_size, settings.default_chunk_overlap
        )
        document = document_service.upload_document(db, storage, SAMPLE.pdf_filename, data, config)

    dataset_id = _find_matching_dataset(db, questions)
    dataset_created = dataset_id is None
    if dataset_id is None:
        dataset_id = dataset_service.import_dataset(db, questions).id

    logger.info(
        "Sample project ready: document %s (%s), dataset %s (%s)",
        document.id, "new" if document_created else "existing",
        dataset_id, "new" if dataset_created else "existing",
    )
    return SampleResult(document.id, dataset_id, document_created, dataset_created)
