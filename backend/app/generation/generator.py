"""Answer generation: retrieved chunks -> labelled context -> LLM -> answer with citations.

Context format (one block per chunk, best-ranked first; the label comes from the prompt
template: "[S1]" for v2, "[1]" for v1):

    [S1] Source: rag_paper.pdf, page 5
    <chunk text>

The model cites sources as [S1], [S2][S3] or [S1, S2]. Citations are mapped back to chunks;
a label that does not exist in the context is reported as invalid (a hallucination signal).
Prefixed labels matter: papers contain their own "[29]"-style references, which plain
numeric labels (v1) cannot tell apart from source citations.
"""

import re
from dataclasses import dataclass

from app.generation.llm_client import LLMClient, LLMResponseError
from app.generation.prompts import get_prompt
from app.services.retrieval_service import RetrievedChunk

INSUFFICIENT_MARKER = "INSUFFICIENT_CONTEXT"
NO_CONTEXT_ANSWER = (
    f"{INSUFFICIENT_MARKER}: no relevant passages were retrieved for this question."
)


@dataclass(frozen=True)
class GenerationConfig:
    model: str
    prompt_version: str = "v2"
    temperature: float = 0.0
    max_completion_tokens: int = 1024
    seed: int | None = None
    reasoning_effort: str | None = None
    max_context_chars: int = 12_000


@dataclass(frozen=True)
class ContextSource:
    number: int  # the [n] the model sees
    chunk: RetrievedChunk


@dataclass(frozen=True)
class GenerationResult:
    answer: str
    insufficient_context: bool
    sources: list[ContextSource]  # chunks actually given to the model
    cited_numbers: list[int]  # valid citation numbers, in order of first use
    invalid_citation_numbers: list[int]  # cited numbers that were not in the context
    context_truncated: bool  # some retrieved chunks did not fit the context budget
    prompt_version: str
    prompt_sha256: str
    model: str  # requested model
    llm_called: bool
    # Filled when the LLM was called:
    model_returned: str | None = None
    system_fingerprint: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: float | None = None
    attempts: int = 0
    cached: bool = False


def select_sources(
    chunks: list[RetrievedChunk], max_chars: int
) -> tuple[list[ContextSource], bool]:
    """Take chunks in rank order until the character budget is used (always at least one)."""
    sources: list[ContextSource] = []
    used = 0
    for chunk in chunks:
        if sources and used + len(chunk.content) > max_chars:
            return sources, True
        sources.append(ContextSource(number=len(sources) + 1, chunk=chunk))
        used += len(chunk.content)
    return sources, False


def format_context(sources: list[ContextSource], source_label: str = "{n}") -> str:
    return "\n\n".join(
        f"[{source_label.format(n=s.number)}] Source: {s.chunk.filename}, "
        f"page {s.chunk.page_number}\n{s.chunk.content}"
        for s in sources
    )


def _citation_pattern(source_label: str) -> re.Pattern[str]:
    """Regex for "[S1]" / "[S1, S2]" (or "[1]" / "[1, 2]" when the label has no prefix).

    Also accepts full-width brackets "【S1】": OpenAI-family models such as gpt-oss are
    trained to cite that way and often do so even when the prompt shows "[S1]".
    """
    one = re.escape(source_label).replace(re.escape("{n}"), r"(?:\d+)")
    return re.compile(rf"[\[【]\s*({one}(?:\s*,\s*{one})*)\s*[\]】]")


def parse_citations(
    answer: str, num_sources: int, source_label: str = "{n}"
) -> tuple[list[int], list[int]]:
    """Return (valid, invalid) source numbers, each de-duplicated in order of first use."""
    prefix = source_label.split("{n}")[0]
    valid: list[int] = []
    invalid: list[int] = []
    for group in _citation_pattern(source_label).findall(answer):
        for item in group.split(","):
            number = int(item.strip().removeprefix(prefix))
            target = valid if 1 <= number <= num_sources else invalid
            if number not in target:
                target.append(number)
    return valid, invalid


def is_insufficient(answer: str) -> bool:
    return answer.lstrip().upper().startswith(INSUFFICIENT_MARKER)


def generate_answer(
    llm: LLMClient, question: str, chunks: list[RetrievedChunk], config: GenerationConfig
) -> GenerationResult:
    prompt = get_prompt(config.prompt_version)
    common = dict(
        prompt_version=prompt.version, prompt_sha256=prompt.sha256, model=config.model
    )

    if not chunks:
        # Nothing to ground an answer in: do not spend an LLM call (or invite a guess).
        return GenerationResult(
            answer=NO_CONTEXT_ANSWER, insufficient_context=True, sources=[], cited_numbers=[],
            invalid_citation_numbers=[], context_truncated=False, llm_called=False, **common,
        )

    sources, truncated = select_sources(chunks, config.max_context_chars)
    completion = llm.complete(
        prompt.render(context=format_context(sources, prompt.source_label), question=question),
        model=config.model,
        temperature=config.temperature,
        max_completion_tokens=config.max_completion_tokens,
        seed=config.seed,
        reasoning_effort=config.reasoning_effort,
    )

    answer = completion.text.strip()
    if not answer:
        hint = (
            " (the token limit was reached, probably spent on reasoning)"
            if completion.finish_reason == "length" else ""
        )
        raise LLMResponseError(f"The model returned an empty answer{hint}")

    valid, invalid = parse_citations(answer, len(sources), prompt.source_label)
    return GenerationResult(
        answer=answer,
        insufficient_context=is_insufficient(answer),
        sources=sources,
        cited_numbers=valid,
        invalid_citation_numbers=invalid,
        context_truncated=truncated,
        llm_called=True,
        model_returned=completion.model,
        system_fingerprint=completion.system_fingerprint,
        finish_reason=completion.finish_reason,
        prompt_tokens=completion.prompt_tokens,
        completion_tokens=completion.completion_tokens,
        reasoning_tokens=completion.reasoning_tokens,
        total_tokens=completion.total_tokens,
        latency_ms=completion.latency_ms,
        attempts=completion.attempts,
        cached=completion.cached,
        **common,
    )
