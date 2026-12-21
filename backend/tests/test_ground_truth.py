import pytest

from app.evaluation.ground_truth import Span, is_relevant, locate_quote, relevant_chunks

PAGE = "RAG uses DPR as its retriever.\n\nThe index is built with FAISS. It has 21M passages."


def test_locate_quote_exact_and_across_whitespace() -> None:
    start, end = locate_quote(PAGE, "DPR as its retriever")
    assert PAGE[start:end] == "DPR as its retriever"
    # A quote spanning the paragraph break, copied with a single space or a line break.
    start, end = locate_quote(PAGE, "retriever.\nThe index")
    assert PAGE[start:end] == "retriever.\n\nThe index"


def test_locate_quote_rejects_missing_ambiguous_and_empty() -> None:
    with pytest.raises(ValueError, match="not found"):
        locate_quote(PAGE, "BM25")
    with pytest.raises(ValueError, match="more than once"):
        locate_quote(PAGE, "as")  # in "as its", "has", "passages"
    with pytest.raises(ValueError, match="empty"):
        locate_quote(PAGE, "   ")


def test_chunk_containing_short_passage_is_relevant() -> None:
    assert is_relevant(Span(1, 100, 140), Span(1, 50, 450))


def test_small_chunks_inside_long_passage_are_each_relevant() -> None:
    passage = Span(1, 0, 1000)
    chunks = [(f"c{i}", Span(1, i * 200, i * 200 + 200)) for i in range(5)]
    assert relevant_chunks(passage, chunks) == {"c0", "c1", "c2", "c3", "c4"}


def test_boundary_touch_is_not_relevant() -> None:
    # Overlap of 10 chars with a 100-char passage and a 400-char chunk: below half of 100.
    assert not is_relevant(Span(1, 390, 490), Span(1, 0, 400))
    # Overlap of 60 out of 100: relevant.
    assert is_relevant(Span(1, 340, 440), Span(1, 0, 400))


def test_different_page_is_never_relevant() -> None:
    assert not is_relevant(Span(1, 0, 100), Span(2, 0, 100))
