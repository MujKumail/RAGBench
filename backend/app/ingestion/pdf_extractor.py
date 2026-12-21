"""Page-level text extraction from PDF bytes, using PyMuPDF."""

from dataclasses import dataclass

import pymupdf


class PdfExtractionError(Exception):
    """The bytes could not be read as a usable PDF. The message is safe to show to users."""


@dataclass(frozen=True)
class PageText:
    page_number: int  # 1-based, as shown in PDF viewers
    text: str  # raw extracted text, not yet cleaned


def is_pdf(data: bytes) -> bool:
    """PDF files start with '%PDF-'; the spec allows it anywhere in the first 1024 bytes."""
    return b"%PDF-" in data[:1024]


def extract_pages(data: bytes) -> list[PageText]:
    """Return the raw text of every page, in order. Pages without text are kept (as '')."""
    if not is_pdf(data):
        raise PdfExtractionError("The file is not a PDF")

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # untrusted input: any parser failure means "unreadable"
        raise PdfExtractionError("The PDF is corrupted or unreadable") from exc

    with doc:
        if doc.needs_pass:
            raise PdfExtractionError("Password-protected PDFs are not supported")
        if doc.page_count == 0:
            raise PdfExtractionError("The PDF has no pages")
        try:
            return [
                PageText(page_number=index + 1, text=page.get_text("text"))
                for index, page in enumerate(doc)
            ]
        except Exception as exc:
            raise PdfExtractionError("The PDF is corrupted or unreadable") from exc
