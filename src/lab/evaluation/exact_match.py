"""Exact match and alias containment over SQuAD-normalized text."""

from __future__ import annotations

from collections.abc import Iterable

from lab.evaluation.text import normalize_answer


def exact_match(prediction: str, golds: Iterable[str]) -> float:
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(g) for g in golds if normalize_answer(g)))


def contains_answer(prediction: str, golds: Iterable[str]) -> float:
    """1 if any gold appears as a whole-token span of the normalized prediction.

    Lenient on purpose ("The man behind The Chipmunks was David Seville." counts), so it must be read
    next to EM: a response that lists several candidates can also contain the gold."""

    pred = f" {normalize_answer(prediction)} "
    return float(any(f" {g} " in pred for g in (normalize_answer(x) for x in golds) if g))
