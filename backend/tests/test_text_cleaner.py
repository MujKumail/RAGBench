from app.ingestion.text_cleaner import clean_text


def test_joins_lines_within_a_paragraph_and_keeps_paragraph_breaks() -> None:
    raw = "Retrieval augmented\ngeneration combines\nsearch.\n\nSecond paragraph\nhere."
    assert clean_text(raw) == (
        "Retrieval augmented generation combines search.\n\nSecond paragraph here."
    )


def test_rejoins_words_hyphenated_across_lines() -> None:
    assert clean_text("the retriev-\nal step") == "the retrieval step"


def test_keeps_hyphen_before_uppercase_or_digits() -> None:
    assert clean_text("COVID-\n19 data") == "COVID- 19 data"


def test_collapses_whitespace_and_strips_control_characters() -> None:
    assert clean_text("  a\t\t b \x00c\x0c  ") == "a b c"


def test_normalises_ligatures() -> None:
    assert clean_text("ef\ufb01cient") == "efficient"  # "ﬁ" ligature


def test_windows_line_endings_and_many_blank_lines() -> None:
    assert clean_text("one\r\n\r\n\r\n\r\ntwo") == "one\n\ntwo"


def test_empty_and_whitespace_only_text() -> None:
    assert clean_text("") == ""
    assert clean_text(" \n\n \t ") == ""
