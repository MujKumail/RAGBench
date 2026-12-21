"""Evidence passages -> relevant chunks, for any chunking.

Both evidence passages and chunks are character spans [start, end) in the same cleaned
page text, so relevance is a span-overlap question.

Rule: a chunk is relevant to a passage if they are on the same page and
    overlap >= MIN_OVERLAP_FRACTION * min(len(passage), len(chunk))
i.e. the overlap covers at least half of whichever is shorter. This works for both cases:
* a big chunk containing a short passage (overlap = whole passage), and
* a long passage split into several small chunks (overlap = whole chunk for each),
while ignoring chunks that only touch the passage with a few boundary characters.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass

MIN_OVERLAP_FRACTION = 0.5


@dataclass(frozen=True)
class Span:
    page_number: int
    start: int
    end: int


def overlap(a: Span, b: Span) -> int:
    if a.page_number != b.page_number:
        return 0
    return max(0, min(a.end, b.end) - max(a.start, b.start))


def is_relevant(passage: Span, chunk: Span) -> bool:
    shorter = min(passage.end - passage.start, chunk.end - chunk.start)
    return overlap(passage, chunk) >= MIN_OVERLAP_FRACTION * shorter > 0


def relevant_chunks(passage: Span, chunks: Iterable[tuple[str, Span]]) -> set[str]:
    return {chunk_id for chunk_id, span in chunks if is_relevant(passage, span)}


def locate_quote(page_text: str, quote: str) -> tuple[int, int]:
    """Exact position of quote in the page text. Raises ValueError unless found exactly once.

    Any run of whitespace in the quote matches any run of whitespace in the page, so quotes
    copied from a PDF viewer (with line breaks) or spanning a paragraph break still match.
    """
    words = quote.split()
    if not words:
        raise ValueError("Quote is empty")
    pattern = re.compile(r"\s+".join(re.escape(w) for w in words))
    matches = list(pattern.finditer(page_text))
    if not matches:
        raise ValueError("Quote not found on this page (it must match the extracted text)")
    if len(matches) > 1:
        raise ValueError("Quote occurs more than once on this page; quote a longer passage")
    return matches[0].start(), matches[0].end()
