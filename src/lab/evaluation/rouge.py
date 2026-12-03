"""ROUGE-L F1 via Google's `rouge-score` package (with the Porter stemmer).

ROUGE-L is the longest common subsequence of words between summary and reference. It rewards
wording overlap, not faithfulness, which is why M8 adds blind human ratings."""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _scorer():
    from rouge_score import rouge_scorer

    return rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rouge_l(prediction: str, reference: str) -> dict:
    s = _scorer().score(reference, prediction)["rougeL"]
    return {"score": s.fmeasure, "precision": s.precision, "recall": s.recall}
