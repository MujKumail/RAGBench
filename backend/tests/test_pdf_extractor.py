from collections.abc import Callable

import pytest

from app.ingestion.pdf_extractor import PdfExtractionError, extract_pages


def test_extracts_text_per_page_in_order(make_pdf: Callable[..., bytes]) -> None:
    pages = extract_pages(make_pdf("First page text.", "Second page text."))
    assert [p.page_number for p in pages] == [1, 2]
    assert "First page text." in pages[0].text
    assert "Second page text." in pages[1].text


def test_blank_pages_are_kept_with_empty_text(make_pdf: Callable[..., bytes]) -> None:
    pages = extract_pages(make_pdf("Has text.", ""))
    assert len(pages) == 2
    assert pages[1].text.strip() == ""


def test_rejects_non_pdf_bytes() -> None:
    with pytest.raises(PdfExtractionError, match="not a PDF"):
        extract_pages(b"just some text, not a pdf")


def test_rejects_corrupted_pdf() -> None:
    with pytest.raises(PdfExtractionError):
        extract_pages(b"%PDF-1.7\n" + b"\x00\xff garbage " * 50)


def test_rejects_password_protected_pdf(make_pdf: Callable[..., bytes]) -> None:
    import pymupdf

    doc = pymupdf.open(stream=make_pdf("Secret."), filetype="pdf")
    encrypted = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    doc.close()
    with pytest.raises(PdfExtractionError, match="Password"):
        extract_pages(encrypted)
