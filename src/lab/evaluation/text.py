"""Text helpers shared by the evaluators. Ported from the pilot (Local-LLM-Analysis@51fbae0,
app/checks.py): normalization, word/sentence/paragraph splitting, lenient JSON parsing."""

from __future__ import annotations

import json
import re
import string
from typing import Any

_MARKDOWN_CHARS = re.compile(r"[*_`#>]")


def normalize(text: str) -> str:
    """Lowercase, markdown symbols removed, whitespace collapsed."""

    return re.sub(r"\s+", " ", _MARKDOWN_CHARS.sub("", text)).strip().lower()


def words(text: str) -> list[str]:
    """Words as a human would count them (punctuation stripped)."""

    return re.findall(r"[A-Za-z0-9][A-Za-z0-9'’.\-/:]*", _MARKDOWN_CHARS.sub("", text))


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", normalize(text))     # ignores decimals like 3.2
    return [p for p in parts if re.search(r"[a-z0-9]", p)]


def paragraphs(text: str) -> list[str]:
    return [b for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]


# --- SQuAD-style answer normalization (used by EM, F1, containment) -------------------------------

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation) | {"‘", "’", "“", "”", "–", "—"}


def normalize_answer(text: str) -> str:
    """The official SQuAD normalization: lowercase, drop punctuation and articles, collapse spaces."""

    text = "".join(ch for ch in text.lower() if ch not in _PUNCT)
    return " ".join(_ARTICLES.sub(" ", text).split())


# --- JSON ----------------------------------------------------------------------------------------

_FENCE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n?(.*?)```", re.DOTALL)


def parse_json_strict(text: str) -> Any:
    """The whole response must be JSON (surrounding whitespace allowed)."""

    return json.loads(text.strip())


def parse_json_lenient(text: str) -> Any:
    """JSON allowing markdown fences or surrounding prose. Raises ValueError on failure.

    The pilot showed why both are needed: Llama-3B emitted correct JSON inside a ```json fence,
    which strict parsing scored as a failure."""

    body = text.strip()
    for candidate in [body, *_FENCE.findall(body)]:
        try:
            return json.loads(candidate.strip())
        except json.JSONDecodeError:
            continue
    start, end = body.find("{"), body.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(body[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"no parseable JSON object: {exc}") from exc
    raise ValueError("no JSON object found")
