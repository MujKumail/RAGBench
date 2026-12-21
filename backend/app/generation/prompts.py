"""Versioned prompt templates, stored as TOML files in prompt_templates/.

Templates live outside the code so they can be changed and versioned independently.
Every template gets a SHA-256 of its file, recorded with each LLM call, so an accidental
in-place edit of a released version is visible in the results.

File name: <name>_<version>.toml, e.g. rag_answer_v2.toml, judge_v1.toml.
"""

import hashlib
import re
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.core.exceptions import InvalidInputError

PROMPTS_DIR = Path(__file__).parent / "prompt_templates"
_VERSION = re.compile(r"^v\d+$")

# The placeholders each kind of template must contain in its user message.
REQUIRED_PLACEHOLDERS: dict[str, tuple[str, ...]] = {
    "rag_answer": ("context", "question"),
    "judge": ("question", "reference_answer", "context", "answer"),
    "question_draft": ("page_number", "page_text", "count", "existing_questions"),
}


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    version: str
    description: str
    system: str
    user: str
    sha256: str
    # How a context block is labelled and cited; "{n}" -> "[1]", "S{n}" -> "[S1]".
    source_label: str = "{n}"

    def label(self, number: int) -> str:
        return self.source_label.format(n=number)

    def render(self, **values: str) -> list[dict[str, str]]:
        """Chat messages for the LLM. Values are inserted as-is (braces in them are safe)."""
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user.format(**values)},
        ]


def _load(path: Path, name: str) -> PromptTemplate:
    # Normalise line endings so the hash is identical on Windows and Linux checkouts.
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    data = tomllib.loads(raw.decode("utf-8"))
    template = PromptTemplate(
        name=name,
        version=data["version"],
        description=data.get("description", ""),
        system=data["system"],
        user=data["user"],
        sha256=hashlib.sha256(raw).hexdigest(),
        source_label=data.get("source_label", "{n}"),
    )
    if f"{name}_{template.version}.toml" != path.name:
        raise ValueError(f"{path.name}: version field does not match the file name")
    if not re.fullmatch(r"[A-Za-z]*\{n\}", template.source_label):
        raise ValueError(f"{path.name}: source_label must look like '{{n}}' or 'S{{n}}'")
    # Fails on unknown placeholders (KeyError) and checks every required one is used.
    required = REQUIRED_PLACEHOLDERS[name]
    rendered = template.user.format(**{p: f"<{p}>" for p in required})
    missing = [p for p in required if f"<{p}>" not in rendered]
    if missing:
        raise ValueError(f"{path.name}: user template is missing placeholders {missing}")
    return template


@lru_cache
def get_prompt(version: str, name: str = "rag_answer") -> PromptTemplate:
    if name not in REQUIRED_PLACEHOLDERS:
        raise InvalidInputError(f"Unknown prompt type '{name}'")
    if not _VERSION.match(version):
        raise InvalidInputError(f"Invalid prompt version '{version}'")
    path = PROMPTS_DIR / f"{name}_{version}.toml"
    if not path.exists():
        raise InvalidInputError(
            f"Unknown prompt version '{version}' for {name}. "
            f"Available: {', '.join(list_versions(name))}"
        )
    return _load(path, name)


def list_versions(name: str = "rag_answer") -> list[str]:
    return sorted(
        (p.stem.removeprefix(f"{name}_") for p in PROMPTS_DIR.glob(f"{name}_v*.toml")),
        key=lambda v: int(v[1:]),
    )
