"""Grounded answering with abstention (SQuAD v2).

The prompt tells the model to reply exactly `unanswerable` when the context lacks the answer.
Abstention is detected leniently (the word, or a few explicit refusal phrasings) so a polite
"The context does not mention this" is not counted as a hallucination."""

from __future__ import annotations

import re

from lab.evaluation.exact_match import exact_match
from lab.evaluation.f1 import max_f1

ABSTAIN = re.compile(
    r"\bunanswerable\b|\bnot (?:mentioned|stated|provided|given|specified|found) in the (?:context|passage|text)\b"
    r"|\b(?:context|passage|text) does not (?:mention|say|state|specify|provide|contain)\b"
    r"|\bcannot be (?:answered|determined)\b",
    re.IGNORECASE,
)


def abstained(response: str) -> bool:
    return bool(ABSTAIN.search(response))


def score_grounded(response: str, golds: list[str]) -> dict:
    did_abstain = abstained(response)
    if not golds:              # unanswerable: the only right move is to abstain
        return {"score": float(did_abstain), "answerable": False, "abstained": did_abstain,
                "hallucinated": not did_abstain, "em": None, "f1": None}
    em, f1 = exact_match(response, golds), max_f1(response, golds)
    return {"score": 0.0 if did_abstain else f1, "answerable": True, "abstained": did_abstain,
            "hallucinated": False, "em": 0.0 if did_abstain else em, "f1": 0.0 if did_abstain else f1}
