"""Configurable character-based chunking with exact source offsets.

Design decisions (worth knowing for interviews):

* Sizes are in characters, not tokens. Character counts do not depend on any tokenizer, so
  the same chunking can be compared across embedding models. 600 characters is roughly
  130-150 tokens, which fits the 256-token input limit of all-MiniLM-L6-v2; token-based
  600-token chunks would be silently truncated by that model and bias the comparison.
* Chunks never cross a page boundary, so every chunk has exactly one page number.
* Every chunk records [start_char, end_char) into the cleaned page text, and
  page_text[start_char:end_char] == content. Ground-truth evidence passages use the same
  coordinates, so the relevant chunks can be found for any chunk size by overlap.
* A chunk ends at the best natural break inside the window (paragraph, then sentence,
  then clause, then word) as long as that keeps it at least half the configured size;
  otherwise it is cut hard at the size limit.
"""

from dataclasses import dataclass

STRATEGY_NAME = "recursive_character_v1"
MIN_CHUNK_SIZE = 50
MAX_CHUNK_SIZE = 4000

# Preferred break points, best first. The break is placed after the separator.
_SEPARATORS = ("\n\n", ". ", "? ", "! ", "; ", ": ", ", ", " ")


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_size: int
    chunk_overlap: int
    strategy: str = STRATEGY_NAME

    def __post_init__(self) -> None:
        if not MIN_CHUNK_SIZE <= self.chunk_size <= MAX_CHUNK_SIZE:
            raise ValueError(
                f"chunk_size must be between {MIN_CHUNK_SIZE} and {MAX_CHUNK_SIZE} characters"
            )
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be at least 0 and smaller than chunk_size")
        if self.strategy != STRATEGY_NAME:
            raise ValueError(f"Unknown chunking strategy: {self.strategy}")


@dataclass(frozen=True)
class TextSpan:
    start: int
    end: int  # exclusive
    text: str


@dataclass(frozen=True)
class ChunkDraft:
    """A chunk before it is saved: position in the document plus its text."""

    chunk_index: int  # 0-based, across the whole document
    page_number: int
    start_char: int
    end_char: int
    content: str


def _skip_whitespace(text: str, pos: int) -> int:
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def _find_break(text: str, start: int, end: int, min_end: int) -> int:
    """Best break position in (min_end, end], or `end` if there is no natural break."""
    for sep in _SEPARATORS:
        idx = text.rfind(sep, min_end, end)
        if idx != -1:
            return idx + len(sep)
    return end


def _snap_to_word_start(text: str, pos: int, limit: int) -> int:
    """Move pos forward to the start of the next word, so overlap never starts mid-word."""
    if pos == 0 or text[pos - 1].isspace():
        return pos
    for i in range(pos, limit):
        if text[i].isspace():
            return i + 1
    return pos  # one very long token: accept starting mid-token


def split_text(text: str, config: ChunkingConfig) -> list[TextSpan]:
    """Split one text into overlapping spans of at most chunk_size characters."""
    size, overlap = config.chunk_size, config.chunk_overlap
    spans: list[TextSpan] = []
    start = _skip_whitespace(text, 0)
    previous_end = 0

    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # The break must also lie past the previous chunk's end, so every chunk adds
            # new text instead of repeating a subset of the one before it.
            end = _find_break(text, start, end, min_end=max(start + size // 2, previous_end))
        previous_end = end

        content_end = end
        while content_end > start and text[content_end - 1].isspace():
            content_end -= 1
        spans.append(TextSpan(start, content_end, text[start:content_end]))

        if end >= len(text):
            break
        # Overlap is capped at half the chunk so short chunks still make real progress.
        step_back = min(overlap, (end - start) // 2)
        next_start = _snap_to_word_start(text, end - step_back, end)
        start = _skip_whitespace(text, next_start)

    return spans


def chunk_pages(pages: list[tuple[int, str]], config: ChunkingConfig) -> list[ChunkDraft]:
    """Chunk each (page_number, cleaned_text) separately and number chunks across the document."""
    drafts: list[ChunkDraft] = []
    for page_number, text in pages:
        for span in split_text(text, config):
            drafts.append(
                ChunkDraft(
                    chunk_index=len(drafts),
                    page_number=page_number,
                    start_char=span.start,
                    end_char=span.end,
                    content=span.text,
                )
            )
    return drafts
