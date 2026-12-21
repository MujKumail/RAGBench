"""LLM judge: score computation and handling of invalid judge output (fake LLM)."""

import json

import pytest

from app.evaluation.judge import (
    JudgeConfig,
    JudgeOutput,
    JudgeSource,
    judge_answer,
    scores_from_output,
)
from tests.conftest import FakeLLMClient

SOURCES = [JudgeSource("S1", "RAG uses DPR."), JudgeSource("S2", "Unrelated text.")]
CONFIG = JudgeConfig(model="judge-model")


def judge_json(**overrides) -> str:
    data = {
        "claims": [
            {"claim": "RAG uses DPR", "supported": True, "sources": ["S1"]},
            {"claim": "RAG was released in 2019", "supported": False, "sources": []},
        ],
        "answer_relevance": 5,
        "context": [{"source": "S1", "relevant": True}, {"source": "S2", "relevant": False}],
        "correctness": 4,
        "reasoning": "One claim unsupported.",
    }
    data.update(overrides)
    return json.dumps(data)


def run(llm: FakeLLMClient, reference: str = "RAG uses a DPR retriever."):
    return judge_answer(llm, question="Which retriever?", answer="RAG uses DPR [S1]. Released 2019.",
                        sources=SOURCES, reference_answer=reference, config=CONFIG)


def test_scores_are_computed_from_structured_judgements() -> None:
    llm = FakeLLMClient()
    llm.answer = judge_json()
    result = run(llm)

    assert result.error is None
    assert result.faithfulness == pytest.approx(0.5)  # 1 of 2 claims supported
    assert result.answer_relevance == 1.0  # rating 5
    assert result.context_relevance == pytest.approx(0.5)  # S1 yes, S2 no
    assert result.answer_correctness == pytest.approx(0.75)  # rating 4
    assert result.model == "judge-model" and result.prompt_version == "v1"
    assert len(result.claims) == 2 and result.reasoning


def test_judge_request_uses_strict_json_schema_and_includes_inputs() -> None:
    llm = FakeLLMClient()
    llm.answer = judge_json()
    run(llm)
    call = llm.calls[0]
    assert call["response_format"]["type"] == "json_schema"
    assert call["response_format"]["json_schema"]["strict"] is True
    prompt = call["messages"][1]["content"]
    assert "[S1] RAG uses DPR." in prompt and "RAG uses a DPR retriever." in prompt


def test_no_reference_means_no_correctness_and_none_placeholder() -> None:
    llm = FakeLLMClient()
    llm.answer = judge_json(correctness=None)
    result = run(llm, reference="")
    assert result.answer_correctness is None
    assert "(none)" in llm.calls[0]["messages"][1]["content"]


def test_answer_without_claims_has_no_faithfulness_score() -> None:
    output = JudgeOutput.model_validate_json(judge_json(claims=[]))
    assert scores_from_output(output, ["S1", "S2"], True)["faithfulness"] is None


def test_context_relevance_ignores_unknown_and_duplicate_labels() -> None:
    output = JudgeOutput.model_validate_json(judge_json(context=[
        {"source": "[S1]", "relevant": True},
        {"source": "S9", "relevant": True},  # not a source we gave it
    ]))
    # S1 relevant, S2 not judged -> counted as not relevant out of 2 given sources.
    assert scores_from_output(output, ["S1", "S2"], True)["context_relevance"] == 0.5


@pytest.mark.parametrize(
    "bad",
    ["not json at all", judge_json(answer_relevance=9), json.dumps({"claims": []})],
)
def test_invalid_judge_response_is_recorded_not_raised(bad: str) -> None:
    llm = FakeLLMClient()
    llm.answer = bad
    result = run(llm)
    assert result.error is not None and result.error.startswith("Invalid judge response")
    assert result.faithfulness is None and result.answer_relevance is None
