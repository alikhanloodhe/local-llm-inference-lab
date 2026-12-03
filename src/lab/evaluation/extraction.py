"""Field-level precision / recall / F1 for structured extraction.

Scored on the lenient parse, so a fenced but correct answer gets content credit; validity is
reported separately (json_schema.py). Per field:
- predicted = the key is present with a non-null value
- correct   = predicted and equal to gold after normalization:
              strings case/space/punctuation-insensitive, numbers by value, lists as sets.
P = correct / predicted, R = correct / gold fields, F1 = harmonic mean (0 when nothing is correct).
Extra keys the spec does not contain count as predicted-but-wrong.
"""

from __future__ import annotations

from typing import Any

from lab.evaluation.json_schema import validity
from lab.evaluation.text import normalize_answer


def _norm_str(v: Any) -> str:
    return normalize_answer(str(v))


def field_equal(pred: Any, gold: Any, kind: str) -> bool:
    if pred is None:
        return False
    if kind == "number":
        try:
            return abs(float(str(pred).replace(",", "").lstrip("$€£")) - float(gold)) < 1e-6
        except ValueError:
            return False
    if kind == "list":
        if not isinstance(pred, list):
            return False
        return {_norm_str(x) for x in pred} == {_norm_str(x) for x in gold}
    if kind in ("date", "time"):
        return str(pred).strip() == str(gold)
    return _norm_str(pred) == _norm_str(gold)


def score_extraction(response: str, gold: dict[str, Any], spec: dict[str, str]) -> dict[str, Any]:
    v = validity(response, spec)
    obj = v["lenient_parsed"] or {}
    predicted = {k: val for k, val in obj.items() if val not in (None, "", [])}
    correct = {k for k, val in predicted.items() if k in spec and field_equal(val, gold[k], spec[k])}
    p = len(correct) / len(predicted) if predicted else 0.0
    r = len(correct) / len(gold)
    f1 = 2 * p * r / (p + r) if correct else 0.0
    return {"score": f1, "precision": p, "recall": r, "strict_valid": v["strict_valid"],
            "lenient_valid": v["lenient_valid"], "fields_correct": sorted(correct),
            "fields_wrong": sorted(set(predicted) - correct), "fields_missing": sorted(set(gold) - set(predicted))}
