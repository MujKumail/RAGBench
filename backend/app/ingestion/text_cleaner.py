"""Normalise raw PDF text so chunking and embedding see clean, consistent input.

Cleaning happens once per page, and the cleaned text is stored. Chunk offsets and
ground-truth evidence spans both refer to this cleaned text, so it must stay stable:
changing these rules later means re-ingesting documents.
"""

import re
import unicodedata

# Control characters except newline and tab (PDFs often contain stray NULs and form feeds).
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
# A word broken across lines with a hyphen: "retriev-\nal" -> "retrieval".
# Only joins when the next line starts lowercase, to keep "COVID-\n19" style tokens intact.
_HYPHEN_LINE_BREAK = re.compile(r"(\w)-\n([a-z])")
_SPACES = re.compile(r"[ \t\u00a0]+")


def clean_text(raw: str) -> str:
    """Return cleaned text: paragraphs separated by a blank line, lines inside a paragraph joined.

    Steps:
    1. Unicode NFKC normalisation (ligatures like 'ﬁ' -> 'fi', full-width characters).
    2. Normalise line endings and drop control characters.
    3. Re-join words hyphenated across a line break.
    4. Collapse runs of spaces/tabs and trim each line.
    5. Join the lines of a paragraph with single spaces; keep blank-line paragraph breaks.
    """
    text = unicodedata.normalize("NFKC", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = _HYPHEN_LINE_BREAK.sub(r"\1\2", text)

    paragraphs: list[str] = []
    current: list[str] = []
    for line in text.split("\n"):
        line = _SPACES.sub(" ", line).strip()
        if line:
            current.append(line)
        elif current:
            paragraphs.append(" ".join(current))
            current = []
    if current:
        paragraphs.append(" ".join(current))

    return "\n\n".join(paragraphs)
