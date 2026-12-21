"""Context assembly, citation parsing and answer generation (fake LLM)."""

import pytest

from app.core.exceptions import InvalidInputError
from app.generation.generator import (
    NO_CONTEXT_ANSWER,
    GenerationConfig,
    format_context,
    generate_answer,
    is_insufficient,
    parse_citations,
    select_sources,
)
from app.generation.llm_client import LLMResponseError
from app.generation.prompts import get_prompt, list_versions
from app.services.retrieval_service import RetrievedChunk
from tests.conftest import FakeLLMClient


def chunk(n: int, content: str = "Some text.", page: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        rank=n, chunk_db_id=n, chunk_id=f"document_1_s400_o80_chunk_{n}", document_id=1,
        filename="paper.pdf", page_number=page, chunk_index=n, start_char=0,
        end_char=len(content), content=content, similarity=0.5,
    )


CONFIG = GenerationConfig(model="test-model")


def test_prompt_v1_loads_and_renders_with_braces_in_values() -> None:
    prompt = get_prompt("v1")
    assert "v1" in list_versions()
    assert len(prompt.sha256) == 64
    messages = prompt.render(context="code {x} [1]", question="What is {y}?")
    assert messages[0]["role"] == "system" and "only the information" in messages[0]["content"]
    assert "code {x} [1]" in messages[1]["content"]
    assert "What is {y}?" in messages[1]["content"]


def test_unknown_or_malformed_prompt_version_is_rejected() -> None:
    with pytest.raises(InvalidInputError, match="Unknown prompt version"):
        get_prompt("v999")
    with pytest.raises(InvalidInputError):
        get_prompt("../secrets")


def test_context_numbers_sources_with_file_and_page() -> None:
    sources, truncated = select_sources([chunk(1, "Alpha.", 3), chunk(2, "Beta.", 4)], 1000)
    assert not truncated
    assert format_context(sources) == (
        "[1] Source: paper.pdf, page 3\nAlpha.\n\n[2] Source: paper.pdf, page 4\nBeta."
    )


def test_context_budget_keeps_rank_order_and_reports_truncation() -> None:
    chunks = [chunk(1, "a" * 60), chunk(2, "b" * 60), chunk(3, "c" * 60)]
    sources, truncated = select_sources(chunks, max_chars=130)
    assert [s.chunk.chunk_index for s in sources] == [1, 2]
    assert truncated


def test_first_chunk_is_always_included_even_if_over_budget() -> None:
    sources, truncated = select_sources([chunk(1, "x" * 500)], max_chars=100)
    assert len(sources) == 1 and not truncated


@pytest.mark.parametrize(
    "answer,valid,invalid",
    [
        ("DPR [1].", [1], []),
        ("A [2][3] and B [1, 2].", [2, 3, 1], []),
        ("Made up [7].", [], [7]),
        ("No citations.", [], []),
        ("Zero [0] and [3].", [3], [0]),
    ],
)
def test_parse_citations(answer: str, valid: list[int], invalid: list[int]) -> None:
    assert parse_citations(answer, num_sources=3) == (valid, invalid)


@pytest.mark.parametrize(
    "answer,valid,invalid",
    [
        ("DPR [S1].", [1], []),
        ("A [S2][S3] and B [S1, S2].", [2, 3, 1], []),
        ("Made up [S7].", [], [7]),
        # Regression: the paper's own reference numbers must not count as citations.
        ("Natural Questions (NQ) [29], WebQuestions [3] [S2].", [2], []),
        ("Spacing [ S1 ] and [S1,S3].", [1, 3], []),
        # Regression: gpt-oss cites with full-width brackets.
        ("NQ and TQA【S1】【S4】, MSMARCO【S2】.", [1, 2], [4]),
    ],
)
def test_parse_prefixed_citations(answer: str, valid: list[int], invalid: list[int]) -> None:
    assert parse_citations(answer, num_sources=3, source_label="S{n}") == (valid, invalid)


def test_v2_is_default_and_labels_sources_with_s_prefix() -> None:
    llm = FakeLLMClient()
    llm.answer = "NQ [29] and TriviaQA [24] were used [S1]."
    result = generate_answer(llm, "Which datasets?", [chunk(1), chunk(2)], CONFIG)

    assert result.prompt_version == "v2"
    assert result.cited_numbers == [1]
    assert result.invalid_citation_numbers == []  # [29], [24] are paper references
    sent = llm.calls[0]["messages"][1]["content"]
    assert "[S1] Source: paper.pdf, page 1" in sent and "[S2] Source:" in sent


def test_v1_prompt_still_works_with_numeric_labels() -> None:
    llm = FakeLLMClient()
    llm.answer = "Answer [2]."
    config = GenerationConfig(model="test-model", prompt_version="v1")
    result = generate_answer(llm, "Q?", [chunk(1), chunk(2)], config)
    assert result.prompt_version == "v1" and result.cited_numbers == [2]
    assert "[2] Source: paper.pdf" in llm.calls[0]["messages"][1]["content"]


def test_insufficient_marker_detection() -> None:
    assert is_insufficient("INSUFFICIENT_CONTEXT: the year is not mentioned.")
    assert is_insufficient("  insufficient_context: nothing")
    assert not is_insufficient("The context is insufficient for some details, but [1] says...")


def test_generate_answer_maps_citations_to_chunks() -> None:
    llm = FakeLLMClient()
    llm.answer = "RAG uses DPR [S2]. Also [S9]."
    result = generate_answer(llm, "Which retriever?", [chunk(1), chunk(2)], CONFIG)

    assert result.answer == "RAG uses DPR [S2]. Also [S9]."
    assert result.cited_numbers == [2]
    assert result.invalid_citation_numbers == [9]
    assert result.llm_called and not result.insufficient_context
    assert result.model == "test-model"
    sent = llm.calls[0]
    assert sent["temperature"] == 0.0 and sent["model"] == "test-model"


def test_insufficient_answer_is_flagged() -> None:
    llm = FakeLLMClient()
    llm.answer = "INSUFFICIENT_CONTEXT: the context does not mention the training cost."
    result = generate_answer(llm, "How much did training cost?", [chunk(1)], CONFIG)
    assert result.insufficient_context


def test_no_retrieved_chunks_skips_the_llm() -> None:
    llm = FakeLLMClient()
    result = generate_answer(llm, "Anything?", [], CONFIG)
    assert result.answer == NO_CONTEXT_ANSWER
    assert result.insufficient_context and not result.llm_called
    assert llm.calls == []


def test_empty_llm_answer_is_an_invalid_response() -> None:
    llm = FakeLLMClient()
    llm.answer = "   "
    with pytest.raises(LLMResponseError, match="empty answer"):
        generate_answer(llm, "Q?", [chunk(1)], CONFIG)
