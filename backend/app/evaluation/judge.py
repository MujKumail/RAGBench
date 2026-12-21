"""LLM-as-a-judge answer evaluation (custom evaluator, one LLM call per answer).

Why custom instead of RAGAS: RAGAS computes each metric with separate LLM calls (e.g.
context precision makes one call per retrieved chunk, faithfulness two), roughly 10 calls
per question at top-K 5. On a free Groq tier (100 requests/day per model) that is not
feasible, so all four metrics are judged in one structured call.

Metrics (all 0-1, None when not applicable):
* faithfulness       = supported claims / all claims in the answer        (grounding)
* answer_relevance   = (rating 1-5 - 1) / 4: does the answer address the question?
* context_relevance  = sources judged useful / sources given              (LLM-judged)
  NOT the same as retrieval Precision@K, which uses human ground-truth labels.
* answer_correctness = (rating 1-5 - 1) / 4 against the human reference answer

Scores are computed in code from the judge's structured output, so the LLM never does
arithmetic. The judge should be a different model from the generator to reduce
self-preference bias.

Limitations (also in the README): LLM judges are not ground truth. They can be lenient
or inconsistent, prefer longer answers, and vary between model versions; ratings are
ordinal, so differences of a few hundredths are not meaningful. Use them to compare
configurations evaluated by the same judge, and spot-check the reasoning.
"""

import json
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.generation.llm_client import LLMClient
from app.generation.prompts import get_prompt

NO_REFERENCE = "(none)"


class _Claim(BaseModel):
    claim: str
    supported: bool
    sources: list[str]


class _SourceJudgement(BaseModel):
    source: str
    relevant: bool


class JudgeOutput(BaseModel):
    """What the judge must return. Validated even when the provider enforces the schema."""

    claims: list[_Claim]
    answer_relevance: int = Field(ge=1, le=5)
    context: list[_SourceJudgement]
    correctness: int | None = Field(ge=1, le=5)
    reasoning: str


# JSON Schema sent to the provider for strict structured output.
JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["claims", "answer_relevance", "context", "correctness", "reasoning"],
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["claim", "supported", "sources"],
                "properties": {
                    "claim": {"type": "string"},
                    "supported": {"type": "boolean"},
                    "sources": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "answer_relevance": {"type": "integer"},
        "context": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["source", "relevant"],
                "properties": {"source": {"type": "string"}, "relevant": {"type": "boolean"}},
            },
        },
        "correctness": {"type": ["integer", "null"]},
        "reasoning": {"type": "string"},
    },
}


@dataclass(frozen=True)
class JudgeConfig:
    model: str
    prompt_version: str = "v1"
    temperature: float = 0.0
    max_completion_tokens: int = 2048
    reasoning_effort: str | None = None


@dataclass(frozen=True)
class JudgeSource:
    label: str  # "S1"
    text: str


@dataclass
class JudgeResult:
    faithfulness: float | None = None
    answer_relevance: float | None = None
    context_relevance: float | None = None
    answer_correctness: float | None = None
    claims: list[dict[str, Any]] = field(default_factory=list)
    context_judgements: list[dict[str, Any]] = field(default_factory=list)
    reasoning: str = ""
    error: str | None = None  # set when the judge output was unusable; scores stay None
    model: str = ""
    prompt_version: str = ""
    prompt_sha256: str = ""
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached: bool = False


def _rating_to_unit(rating: int | None) -> float | None:
    return None if rating is None else (rating - 1) / 4


def scores_from_output(
    output: JudgeOutput, source_labels: list[str], has_reference: bool
) -> dict[str, float | None]:
    """Turn the judge's structured judgements into 0-1 scores."""
    faithfulness = (
        sum(c.supported for c in output.claims) / len(output.claims) if output.claims else None
    )
    # Only count judgements for sources that were actually given, once each.
    judged = {j.source.strip("[] "): j.relevant for j in output.context}
    known = [judged[label] for label in source_labels if label in judged]
    context_relevance = sum(known) / len(source_labels) if known else None
    return {
        "faithfulness": faithfulness,
        "answer_relevance": _rating_to_unit(output.answer_relevance),
        "context_relevance": context_relevance,
        "answer_correctness": _rating_to_unit(output.correctness) if has_reference else None,
    }


def judge_answer(
    llm: LLMClient,
    *,
    question: str,
    answer: str,
    sources: list[JudgeSource],
    reference_answer: str,
    config: JudgeConfig,
) -> JudgeResult:
    """Judge one answer. LLM transport errors (rate limit, auth) propagate; an unusable
    judge response does not: it is returned as JudgeResult.error with scores None."""
    prompt = get_prompt(config.prompt_version, name="judge")
    context = "\n\n".join(f"[{s.label}] {s.text}" for s in sources) or "(no context)"
    has_reference = bool(reference_answer.strip())

    completion = llm.complete(
        prompt.render(
            question=question,
            reference_answer=reference_answer.strip() or NO_REFERENCE,
            context=context,
            answer=answer,
        ),
        model=config.model,
        temperature=config.temperature,
        max_completion_tokens=config.max_completion_tokens,
        reasoning_effort=config.reasoning_effort,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "rag_judgement", "strict": True, "schema": JUDGE_SCHEMA},
        },
    )
    result = JudgeResult(
        model=completion.model or config.model,
        prompt_version=prompt.version,
        prompt_sha256=prompt.sha256,
        latency_ms=completion.latency_ms,
        prompt_tokens=completion.prompt_tokens,
        completion_tokens=completion.completion_tokens,
        cached=completion.cached,
    )
    try:
        output = JudgeOutput.model_validate(json.loads(completion.text))
    except (json.JSONDecodeError, ValidationError) as exc:
        result.error = f"Invalid judge response: {type(exc).__name__}"
        return result

    for key, value in scores_from_output(output, [s.label for s in sources], has_reference).items():
        setattr(result, key, value)
    result.claims = [c.model_dump() for c in output.claims]
    result.context_judgements = [j.model_dump() for j in output.context]
    result.reasoning = output.reasoning
    return result
