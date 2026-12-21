import pytest

from app.ingestion.chunker import ChunkingConfig, chunk_pages, split_text

SENTENCE = "Retrieval augmented generation grounds answers in documents. "
TEXT = (SENTENCE * 40).strip()  # ~2,400 characters


@pytest.mark.parametrize("size,overlap", [(200, 40), (400, 80), (600, 120), (100, 0)])
def test_offsets_are_exact_and_sizes_respected(size: int, overlap: int) -> None:
    spans = split_text(TEXT, ChunkingConfig(size, overlap))
    assert len(spans) > 1
    for span in spans:
        assert TEXT[span.start:span.end] == span.text
        assert 0 < len(span.text) <= size
        assert span.text == span.text.strip()


def test_chunks_cover_the_whole_text_in_order() -> None:
    spans = split_text(TEXT, ChunkingConfig(200, 40))
    assert spans[0].start == 0
    assert spans[-1].end == len(TEXT)
    for prev, nxt in zip(spans, spans[1:]):
        assert nxt.start > prev.start
        assert nxt.end > prev.end
        # No gap: the next chunk starts at or before the previous one ends.
        assert nxt.start <= prev.end + 1


def test_consecutive_chunks_overlap_when_overlap_is_set() -> None:
    spans = split_text(TEXT, ChunkingConfig(200, 40))
    for prev, nxt in zip(spans, spans[1:]):
        assert nxt.start < prev.end


def test_no_overlap_when_overlap_is_zero() -> None:
    spans = split_text(TEXT, ChunkingConfig(200, 0))
    for prev, nxt in zip(spans, spans[1:]):
        assert nxt.start >= prev.end


def test_prefers_sentence_boundaries() -> None:
    spans = split_text(TEXT, ChunkingConfig(200, 40))
    for span in spans[:-1]:
        assert span.text.endswith(".")


def test_never_starts_a_chunk_mid_word() -> None:
    spans = split_text(TEXT, ChunkingConfig(200, 40))
    for span in spans[1:]:
        assert TEXT[span.start - 1].isspace()


def test_short_text_is_a_single_chunk() -> None:
    spans = split_text("Short text.", ChunkingConfig(200, 40))
    assert [s.text for s in spans] == ["Short text."]


def test_empty_or_whitespace_text_gives_no_chunks() -> None:
    assert split_text("", ChunkingConfig(200, 40)) == []
    assert split_text("   \n\n ", ChunkingConfig(200, 40)) == []


def test_text_without_any_separator_is_cut_hard_and_terminates() -> None:
    text = "x" * 1000
    spans = split_text(text, ChunkingConfig(100, 20))
    assert all(len(s.text) <= 100 for s in spans)
    assert spans[-1].end == 1000


def test_large_overlap_still_makes_progress() -> None:
    spans = split_text(TEXT, ChunkingConfig(100, 99))
    assert len(spans) < len(TEXT)  # no 1-character steps
    for prev, nxt in zip(spans, spans[1:]):
        assert nxt.end > prev.end


@pytest.mark.parametrize(
    "size,overlap",
    [(0, 0), (49, 0), (4001, 0), (200, 200), (200, 300), (200, -1)],
)
def test_invalid_config_is_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        ChunkingConfig(size, overlap)


def test_chunk_pages_keeps_page_numbers_and_numbers_chunks_across_pages() -> None:
    pages = [(1, TEXT[:500]), (2, ""), (3, TEXT[:300])]
    drafts = chunk_pages(pages, ChunkingConfig(200, 40))
    assert [d.chunk_index for d in drafts] == list(range(len(drafts)))
    assert {d.page_number for d in drafts} == {1, 3}  # blank page 2 has no chunks
    page_text = dict(pages)
    for d in drafts:
        assert page_text[d.page_number][d.start_char:d.end_char] == d.content
